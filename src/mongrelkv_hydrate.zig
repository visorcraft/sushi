//! Sushi Metal/Cooler engine adapter for two-phase atomic MongrelKV page hydration
//! (`MKKV` v1/v2 sparse global-only and `MHSP` v1/v2 Qwen4 hybrid) into per-slot
//! `KVCache` and `SSMCacheEntry` tensors, with model `actDtype()` support, bounded
//! LRU GPU hydrated cache, pure-GQA partial-overlap slice-injection, transactional
//! rollback on mid-loop `cache.update` failure, and startup Metal/MLX op warmup.

const std = @import("std");
const mlx = @import("tensor.zig");
const arch_handle = @import("arch/handle.zig");
const kv_cache = @import("kv_cache.zig");
const mongrelkv = @import("mongrelkv/root.zig");
const mongrelkv_shared = @import("mongrelkv_shared.zig");
const shared_cell = @import("shared_cell.zig");
const ssm_cache = @import("ssm_cache.zig");
const trunk_mod = @import("trunk.zig");
const log = @import("log.zig");

const KVCache = trunk_mod.KVCache;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;

pub const DEFAULT_GPU_CACHE_MAX_BYTES: usize = mongrelkv.DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES;
pub const DEFAULT_GPU_CACHE_MAX_ENTRIES: usize = mongrelkv.DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES;

fn dtypeByteWidth(dt: mlx.mlx_dtype) usize {
    return switch (dt) {
        .bfloat16, .float16, .uint16, .int16 => 2,
        .float32, .uint32, .int32 => 4,
        .float64, .uint64, .int64, .complex64 => 8,
        else => 1,
    };
}

fn retainArray(src: mlx.mlx_array) !mlx.mlx_array {
    if (src.ctx == null) return .{ .ctx = null };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, src));
    return out;
}

/// Upload a pre-validated finite host BF16 (`u16`) slice as a deferred Cooler tensor of `target_dtype`.
/// When `target_dtype == .bfloat16` this performs zero FP32 staging copy and zero GPU `astype`;
/// `.float16` validates finite F16 range before deferred cast; all staged handles evaluate in one `mlx_eval`.
fn hostBf16ToTensorDeferred(
    data: []const u16,
    shape: []const c_int,
    target_dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (target_dtype == .float16) {
        for (data) |bits| {
            const v = mongrelkv.page.bf16ToF32(bits);
            if (!std.math.isFinite(v) or @abs(v) > 65504.0) return error.MongrelKvNonFinite;
        }
    }
    const bf16_arr = try mlx.newData(data.ptr, shape, .bfloat16);
    if (target_dtype == .bfloat16) return bf16_arr;
    defer _ = mlx.mlx_array_free(bf16_arr);
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, bf16_arr, target_dtype, s));
    return cast;
}

/// Upload a pre-validated finite host FP32 slice as a Cooler tensor of `target_dtype`
/// without per-tensor blocking `mlx_array_eval` (evaluated together in one batched `mlx_eval`).
fn hostF32ToTensorDeferred(
    allocator: std.mem.Allocator,
    data: []const f32,
    shape: []const c_int,
    target_dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (target_dtype == .float32) {
        return try mlx.newData(data.ptr, shape, .float32);
    }
    if (target_dtype == .bfloat16) {
        const bf16_buf = try allocator.alloc(u16, data.len);
        defer allocator.free(bf16_buf);
        mongrelkv.page.f32SliceToBf16Checked(data, bf16_buf) catch return error.MongrelKvNonFinite;
        return try mlx.newData(bf16_buf.ptr, shape, .bfloat16);
    }
    if (target_dtype == .float16) {
        for (data) |v| {
            if (!std.math.isFinite(v) or @abs(v) > 65504.0) return error.MongrelKvNonFinite;
        }
    }
    const f32_arr = try mlx.newData(data.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, f32_arr, target_dtype, s));
    return cast;
}

fn appendEvalHandle(eval_vec: mlx.mlx_vector_array, arr: mlx.mlx_array) !void {
    if (arr.ctx != null) {
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, arr));
    }
}

fn freeQsaFields(dst: *SSMCacheEntry) void {
    if (dst.aux_state.ctx != null) _ = mlx.mlx_array_free(dst.aux_state);
    if (dst.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(dst.qsa_pooled);
    dst.aux_ext.freeState();
    dst.aux_state = .{ .ctx = null };
    dst.qsa_pooled = .{ .ctx = null };
    dst.qsa_hist_rows = 0;
}

const StagedGpuKv = struct {
    layer_id: u32,
    k: mlx.mlx_array = .{ .ctx = null },
    v: mlx.mlx_array = .{ .ctx = null },
};

const StagedGpuRec = struct {
    layer_id: u32,
    conv: mlx.mlx_array = .{ .ctx = null },
    state: mlx.mlx_array = .{ .ctx = null },
};

const StagedGpuQsa = struct {
    layer_id: u32,
    ring: mlx.mlx_array = .{ .ctx = null },
    pooled: mlx.mlx_array = .{ .ctx = null },
    pool_stride: c_int = 4,
    n_pool: c_int = 0,
};

const GpuCacheKey = struct {
    model_ptr: usize,
    isolation_salt: [mongrelkv.security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    page_sha256: [64]u8,
    page_crc32: u32,
    pos_offset: u32,
    captured_token_origin: u32,
    kv_dtype: mlx.mlx_dtype,
    ssm_dtype: mlx.mlx_dtype,

    fn toResidencyKey(self: *const GpuCacheKey) mongrelkv.HydratedResidencyKey {
        return .{
            .model_ptr = self.model_ptr,
            .isolation_salt = self.isolation_salt,
            .page_sha256 = self.page_sha256,
            .page_crc32 = self.page_crc32,
            .pos_offset = self.pos_offset,
            .captured_token_origin = self.captured_token_origin,
            .kv_dtype_id = @intCast(@intFromEnum(self.kv_dtype)),
            .ssm_dtype_id = @intCast(@intFromEnum(self.ssm_dtype)),
        };
    }

    fn eql(a: *const GpuCacheKey, b: *const GpuCacheKey) bool {
        return a.model_ptr == b.model_ptr and
            a.page_crc32 == b.page_crc32 and
            a.pos_offset == b.pos_offset and
            a.captured_token_origin == b.captured_token_origin and
            a.kv_dtype == b.kv_dtype and
            a.ssm_dtype == b.ssm_dtype and
            std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
            std.mem.eql(u8, &a.isolation_salt, &b.isolation_salt);
    }
};

const GpuCacheEntry = struct {
    key: GpuCacheKey,
    kv: []StagedGpuKv,
    rec: []StagedGpuRec,
    qsa: []StagedGpuQsa,
    ple: mlx.mlx_array = .{ .ctx = null },
    bytes: usize,
    last_used: u64,

    fn deinit(self: *GpuCacheEntry, allocator: std.mem.Allocator) void {
        for (self.kv) |g| {
            if (g.k.ctx != null) _ = mlx.mlx_array_free(g.k);
            if (g.v.ctx != null) _ = mlx.mlx_array_free(g.v);
        }
        allocator.free(self.kv);
        for (self.rec) |g| {
            if (g.conv.ctx != null) _ = mlx.mlx_array_free(g.conv);
            if (g.state.ctx != null) _ = mlx.mlx_array_free(g.state);
        }
        allocator.free(self.rec);
        for (self.qsa) |g| {
            if (g.ring.ctx != null) _ = mlx.mlx_array_free(g.ring);
            if (g.pooled.ctx != null) _ = mlx.mlx_array_free(g.pooled);
        }
        allocator.free(self.qsa);
        if (self.ple.ctx != null) _ = mlx.mlx_array_free(self.ple);
    }
};

const HydratedGpuCache = struct {
    mu: std.atomic.Mutex = .unlocked,
    entries: std.ArrayList(GpuCacheEntry) = .empty,
    total_bytes: usize = 0,
    max_bytes: usize = DEFAULT_GPU_CACHE_MAX_BYTES,
    max_entries: usize = DEFAULT_GPU_CACHE_MAX_ENTRIES,
    clock: u64 = 0,

    fn lock(self: *HydratedGpuCache) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }

    fn lookupRetained(
        self: *HydratedGpuCache,
        key: *const GpuCacheKey,
        out_kv: []StagedGpuKv,
        out_rec: []StagedGpuRec,
        out_qsa: []StagedGpuQsa,
        out_ple: *mlx.mlx_array,
    ) !bool {
        self.lock();
        defer self.mu.unlock();
        for (self.entries.items) |*e| {
            if (!e.key.eql(key)) continue;
            if (e.kv.len != out_kv.len or e.rec.len != out_rec.len or e.qsa.len != out_qsa.len) return false;
            for (e.kv, 0..) |g, i| {
                out_kv[i].layer_id = g.layer_id;
                out_kv[i].k = try retainArray(g.k);
                out_kv[i].v = try retainArray(g.v);
            }
            for (e.rec, 0..) |g, i| {
                out_rec[i].layer_id = g.layer_id;
                out_rec[i].conv = try retainArray(g.conv);
                out_rec[i].state = try retainArray(g.state);
            }
            for (e.qsa, 0..) |g, i| {
                out_qsa[i].layer_id = g.layer_id;
                out_qsa[i].pool_stride = g.pool_stride;
                out_qsa[i].n_pool = g.n_pool;
                out_qsa[i].ring = try retainArray(g.ring);
                out_qsa[i].pooled = try retainArray(g.pooled);
            }
            out_ple.* = try retainArray(e.ple);
            self.clock += 1;
            e.last_used = self.clock;
            return true;
        }
        return false;
    }

    fn insertRetained(
        self: *HydratedGpuCache,
        key: GpuCacheKey,
        src_kv: []const StagedGpuKv,
        src_rec: []const StagedGpuRec,
        src_qsa: []const StagedGpuQsa,
        src_ple: mlx.mlx_array,
        bytes: usize,
    ) void {
        if (bytes == 0 or bytes > self.max_bytes or self.max_entries == 0) return;
        const a = std.heap.c_allocator;

        const kv_copy = a.alloc(StagedGpuKv, src_kv.len) catch return;
        for (kv_copy) |*g| g.* = .{ .layer_id = 0 };
        const rec_copy = a.alloc(StagedGpuRec, src_rec.len) catch {
            a.free(kv_copy);
            return;
        };
        for (rec_copy) |*g| g.* = .{ .layer_id = 0 };
        const qsa_copy = a.alloc(StagedGpuQsa, src_qsa.len) catch {
            a.free(kv_copy);
            a.free(rec_copy);
            return;
        };
        for (qsa_copy) |*g| g.* = .{ .layer_id = 0 };

        var entry: GpuCacheEntry = .{
            .key = key,
            .kv = kv_copy,
            .rec = rec_copy,
            .qsa = qsa_copy,
            .ple = .{ .ctx = null },
            .bytes = bytes,
            .last_used = 0,
        };
        var ok = false;
        defer if (!ok) entry.deinit(a);

        for (src_kv, 0..) |g, i| {
            entry.kv[i].layer_id = g.layer_id;
            entry.kv[i].k = retainArray(g.k) catch return;
            entry.kv[i].v = retainArray(g.v) catch return;
        }
        for (src_rec, 0..) |g, i| {
            entry.rec[i].layer_id = g.layer_id;
            entry.rec[i].conv = retainArray(g.conv) catch return;
            entry.rec[i].state = retainArray(g.state) catch return;
        }
        for (src_qsa, 0..) |g, i| {
            entry.qsa[i].layer_id = g.layer_id;
            entry.qsa[i].pool_stride = g.pool_stride;
            entry.qsa[i].n_pool = g.n_pool;
            entry.qsa[i].ring = retainArray(g.ring) catch return;
            entry.qsa[i].pooled = retainArray(g.pooled) catch return;
        }
        entry.ple = retainArray(src_ple) catch return;

        self.lock();
        defer self.mu.unlock();
        const registry = mongrelkv_shared.hydratedRegistry();
        // Replace an existing matching key in-place so replacement cannot fail with OOM
        // and never drops an active residency lease on that key.
        for (self.entries.items) |*e| {
            if (e.key.eql(&key)) {
                self.clock += 1;
                entry.last_used = self.clock;
                var old = e.*;
                self.total_bytes -|= old.bytes;
                e.* = entry;
                self.total_bytes += bytes;
                old.deinit(a);
                registry.record(key.toResidencyKey());
                ok = true;
                return;
            }
        }
        while (self.entries.items.len > 0 and (self.total_bytes + bytes > self.max_bytes or self.entries.items.len >= self.max_entries)) {
            // Select the least-recently-used unpinned entry without transiently removing any
            // other entry from the residency registry.
            var tried: [64]bool = @splat(false);
            var victim_idx: ?usize = null;
            while (true) {
                var best_idx: ?usize = null;
                var best_ts: u64 = std.math.maxInt(u64);
                for (self.entries.items, 0..) |e, idx| {
                    if (idx < tried.len and tried[idx]) continue;
                    if (e.last_used < best_ts) {
                        best_ts = e.last_used;
                        best_idx = idx;
                    }
                }
                const cand = best_idx orelse break;
                const rkey = self.entries.items[cand].key.toResidencyKey();
                if (registry.tryRemoveIfUnpinned(&rkey)) {
                    victim_idx = cand;
                    break;
                }
                if (cand < tried.len) tried[cand] = true else break;
            }
            if (victim_idx) |idx| {
                var victim = self.entries.orderedRemove(idx);
                self.total_bytes -|= victim.bytes;
                victim.deinit(a);
            } else {
                // Every resident entry is currently pinned by an in-flight request; keep them resident
                // and skip caching this new entry rather than breaking an active residency lease.
                return;
            }
        }
        self.clock += 1;
        entry.last_used = self.clock;
        self.entries.append(a, entry) catch return;
        self.total_bytes += bytes;
        registry.record(key.toResidencyKey());
        ok = true;
    }

    fn invalidateModel(self: *HydratedGpuCache, model_ptr: usize) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        var i: usize = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (self.entries.items[i].key.model_ptr == model_ptr) {
                var victim = self.entries.orderedRemove(i);
                self.total_bytes -|= victim.bytes;
                victim.deinit(a);
            }
        }
        mongrelkv_shared.hydratedRegistry().invalidateModel(model_ptr);
        mongrelkv_shared.admissionCache().invalidatePathMeta();
    }

    fn clearAll(self: *HydratedGpuCache) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        for (self.entries.items) |*e| e.deinit(a);
        self.entries.clearAndFree(a);
        self.total_bytes = 0;
        mongrelkv_shared.hydratedRegistry().clearAll();
        mongrelkv_shared.admissionCache().invalidatePathMeta();
    }
};

pub const gpu_cache_cell = shared_cell.SharedOwned(.scheduler, HydratedGpuCache, "mongrelkv_gpu_cache", .{});

inline fn gpuCache() *HydratedGpuCache {
    return gpu_cache_cell.get();
}

pub fn invalidateModelCache(xfm: *const trunk_mod.Trunk) void {
    gpuCache().invalidateModel(@intFromPtr(xfm));
}

pub fn invalidateAllHydratedCaches() void {
    gpuCache().clearAll();
}

/// Transactional rollback helper: restores `cache` to `rollback_step` (or fully scrubs
/// mutated KV entries when `rollback_step == 0` or truncation fails) so a mid-loop
/// `cache.update` failure never leaves half-hydrated state visible.
fn rollbackBuffers(
    cache: *KVCache,
    moe_seq_offset: *usize,
    s: mlx.mlx_stream,
    rollback_step: usize,
    prefilled_prefix: bool,
    written_kv: []const StagedGpuKv,
) void {
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    if (rollback_step == 0) {
        if (prefilled_prefix) {
            for (cache.entries) |*e| kv_cache.resetKVEntry(e);
        } else {
            for (written_kv) |g| {
                if (g.layer_id < cache.entries.len) {
                    kv_cache.resetKVEntry(&cache.entries[g.layer_id]);
                }
            }
        }
        cache.step = 0;
        moe_seq_offset.* = 0;
        return;
    }
    cache.truncate(rollback_step, s) catch {
        for (cache.entries) |*e| kv_cache.resetKVEntry(e);
        cache.step = 0;
        moe_seq_offset.* = 0;
        return;
    };
    if (mlx.errorPending() and !had_error) {
        mlx.dropLatchedErrorUnless(had_error);
        for (cache.entries) |*e| kv_cache.resetKVEntry(e);
        cache.step = 0;
        moe_seq_offset.* = 0;
        return;
    }
    moe_seq_offset.* = rollback_step;
}

/// Slice `[slice_start .. slice_start + slice_len)` along the sequence axis (dim 2) of each
/// materialized `[1, H, T, D]` KV tensor in `gpu_kv`, evaluating all slices in one batched `mlx_eval`.
fn sliceGpuKvInPlace(
    gpu_kv: []StagedGpuKv,
    staged: *const mongrelkv.StagedHydration,
    slice_start: u32,
    slice_len: u32,
    s: mlx.mlx_stream,
) !void {
    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    const st_t: c_int = @intCast(slice_start);
    const sp_t: c_int = @intCast(slice_start + slice_len);
    const strides = [_]c_int{ 1, 1, 1, 1 };

    for (gpu_kv, 0..) |*g, i| {
        const l = staged.kv_layers[i];
        const start = [_]c_int{ 0, 0, st_t, 0 };
        const stop = [_]c_int{ 1, @intCast(l.n_kv_heads), sp_t, @intCast(l.head_dim) };

        var k_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_sl);
        try mlx.check(mlx.mlx_slice(&k_sl, g.k, &start, 4, &stop, 4, &strides, 4, s));

        var v_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_sl);
        try mlx.check(mlx.mlx_slice(&v_sl, g.v, &start, 4, &stop, 4, &strides, 4, s));

        try appendEvalHandle(eval_vec, k_sl);
        try appendEvalHandle(eval_vec, v_sl);

        _ = mlx.mlx_array_free(g.k);
        _ = mlx.mlx_array_free(g.v);
        g.k = k_sl;
        g.v = v_sl;
    }
    if (mlx.mlx_vector_array_size(eval_vec) > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
}

/// Two-phase atomic GPU hydration starting from an empty slot cache.
pub fn hydrateBuffers(
    allocator: std.mem.Allocator,
    handle: arch_handle.Handle,
    cache: *KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]SSMCacheEntry,
    ctx: *trunk_mod.ForwardCtx,
    full_prompt: []const u32,
    has_vision: bool,
    prep: *const mongrelkv.PreparedRequest,
) !u32 {
    const covered = try hydrateBuffersWithPrefix(
        allocator,
        handle,
        cache,
        moe_seq_offset,
        ssm_entries,
        ctx,
        full_prompt,
        has_vision,
        prep,
        0,
    );
    return @intCast(covered);
}

/// Two-phase atomic GPU hydration for a Sushi `Slot`'s `KVCache` + `SSMCacheEntry` slice,
/// supporting cold miss, salted HotPrefixCache reuse, pure-GQA partial-overlap slice-injection
/// (`pos_offset < existing_prefix < pos_offset + n_tokens`), and full-coverage skip
/// (`existing_prefix >= pos_offset + n_tokens`). Returns the number of `full_prompt` tokens
/// already covered so the caller prefills `full_prompt[covered..]`.
pub fn hydrateBuffersWithPrefix(
    allocator: std.mem.Allocator,
    handle: arch_handle.Handle,
    cache: *KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]SSMCacheEntry,
    ctx: *trunk_mod.ForwardCtx,
    full_prompt: []const u32,
    has_vision: bool,
    prep: *const mongrelkv.PreparedRequest,
    existing_prefix: usize,
) !usize {
    const staged = &prep.staged;
    staged.verifyStagedIntegrity(&prep.pinned_sha256, prep.pinned_crc32) catch return error.MongrelKvToctouMismatch;
    if (cache.config.scheme != .off) return error.MongrelKvUnsupportedKvQuant;

    if (existing_prefix > std.math.maxInt(u32)) return error.MongrelKvInvalidOffset;
    const plan = staged.slicePlan(@intCast(existing_prefix)) catch return error.MongrelKvInvalidOffset;

    if (plan.kind == .already_covered) {
        if (cache.step != existing_prefix) return error.MongrelKvGeometryMismatch;
        const prompt_covered = existing_prefix - @as(usize, staged.n_tokens);
        if (prompt_covered >= full_prompt.len) return error.MongrelKvInvalidOffset;
        log.info(
            "[mongrelkv] hot-prefix covered {s}_v{d} tokens={d} existing_prefix={d} (0 KV writes)\n",
            .{ @tagName(staged.format), staged.version, staged.n_tokens, existing_prefix },
        );
        return prompt_covered;
    }

    if (staged.pos_offset > 0) {
        if (staged.format != .mkkv) return error.MongrelKvInvalidOffset;
        if (full_prompt.len <= staged.pos_offset) return error.MongrelKvInvalidOffset;
        if (has_vision) return error.MongrelKvInvalidOffset;
        if (staged.sparse_swa_compacted and cache.swa_ring_window > 0) {
            const total_end: u64 = @as(u64, staged.pos_offset) + @as(u64, staged.n_tokens);
            if (staged.n_tokens < cache.swa_ring_window and total_end > cache.swa_ring_window) {
                return error.MongrelKvInvalidOffset;
            }
        }
    }

    const xfm = arch_handle.trunk(handle);
    const s = xfm.s;
    const kv_dtype: mlx.mlx_dtype = xfm.actDtype();
    const ssm_dtype: mlx.mlx_dtype = if (staged.format == .mhsp) xfm.config.gdnStateDtype() else .float32;
    const is_partial = plan.kind == .partial_slice;
    const expected_layer_offset: usize = if (is_partial) existing_prefix else staged.pos_offset;

    // Phase 1B: Validate static slot cache/SSM bounds BEFORE prefix prefill or GPU allocation.
    for (staged.kv_layers) |l| {
        if (l.layer_id >= cache.entries.len) return error.MongrelKvGeometryMismatch;
        if (is_partial and cache.entries[l.layer_id].offset != expected_layer_offset) {
            return error.MongrelKvGeometryMismatch;
        }
    }
    if (!is_partial and (staged.recurrent_layers.len > 0 or staged.qsa_indexers.len > 0 or staged.has_ple_conv or staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0)) {
        const ssm = ssm_entries orelse return error.MongrelKvUnsupportedArchitecture;
        for (staged.recurrent_layers) |r| {
            if (r.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        for (staged.qsa_indexers) |q| {
            if (q.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        if ((staged.has_ple_conv or staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) and staged.ple_layer_id >= ssm.len) {
            return error.MongrelKvGeometryMismatch;
        }
    }

    const gpu_kv = try allocator.alloc(StagedGpuKv, staged.kv_layers.len);
    defer {
        for (gpu_kv) |g| {
            if (g.k.ctx != null) _ = mlx.mlx_array_free(g.k);
            if (g.v.ctx != null) _ = mlx.mlx_array_free(g.v);
        }
        allocator.free(gpu_kv);
    }
    for (gpu_kv) |*g| g.* = .{ .layer_id = 0 };

    const rec_count: usize = if (is_partial) 0 else staged.recurrent_layers.len;
    const gpu_rec = try allocator.alloc(StagedGpuRec, rec_count);
    defer {
        for (gpu_rec) |g| {
            if (g.conv.ctx != null) _ = mlx.mlx_array_free(g.conv);
            if (g.state.ctx != null) _ = mlx.mlx_array_free(g.state);
        }
        allocator.free(gpu_rec);
    }
    for (gpu_rec) |*g| g.* = .{ .layer_id = 0 };

    const qsa_count: usize = if (is_partial) 0 else staged.qsa_indexers.len;
    const gpu_qsa = try allocator.alloc(StagedGpuQsa, qsa_count);
    defer {
        for (gpu_qsa) |g| {
            if (g.ring.ctx != null) _ = mlx.mlx_array_free(g.ring);
            if (g.pooled.ctx != null) _ = mlx.mlx_array_free(g.pooled);
        }
        allocator.free(gpu_qsa);
    }
    for (gpu_qsa) |*g| g.* = .{ .layer_id = 0 };

    var gpu_ple: mlx.mlx_array = .{ .ctx = null };
    defer if (gpu_ple.ctx != null) {
        _ = mlx.mlx_array_free(gpu_ple);
    };

    const cache_key: GpuCacheKey = .{
        .model_ptr = @intFromPtr(xfm),
        .isolation_salt = staged.isolation_salt,
        .page_sha256 = staged.page_sha256,
        .page_crc32 = staged.page_crc32,
        .pos_offset = staged.pos_offset,
        .captured_token_origin = staged.captured_token_origin,
        .kv_dtype = kv_dtype,
        .ssm_dtype = ssm_dtype,
    };

    const gpu_cache_hit = try gpuCache().lookupRetained(&cache_key, gpu_kv, gpu_rec, gpu_qsa, &gpu_ple);
    if (!gpu_cache_hit) {
        if (staged.metadata_only) {
            const miss_rkey = cache_key.toResidencyKey();
            mongrelkv_shared.hydratedRegistry().remove(&miss_rkey);
            mongrelkv_shared.admissionCache().invalidatePathMeta();
            return error.MongrelKvHydratedCacheEvicted;
        }
        const eval_vec = mlx.mlx_vector_array_new();
        if (eval_vec.ctx == null) return error.OutOfMemory;
        defer _ = mlx.mlx_vector_array_free(eval_vec);

        var total_gpu_bytes: usize = 0;
        const kv_elem_bytes = dtypeByteWidth(kv_dtype);
        const ssm_elem_bytes = dtypeByteWidth(ssm_dtype);

        for (staged.kv_layers, 0..) |l, i| {
            const sh = [_]c_int{ 1, @intCast(l.n_kv_heads), @intCast(l.n_tokens), @intCast(l.head_dim) };
            gpu_kv[i].layer_id = l.layer_id;
            gpu_kv[i].k = try hostBf16ToTensorDeferred(l.k_bhtd_bf16, &sh, kv_dtype, s);
            gpu_kv[i].v = try hostBf16ToTensorDeferred(l.v_bhtd_bf16, &sh, kv_dtype, s);
            try appendEvalHandle(eval_vec, gpu_kv[i].k);
            try appendEvalHandle(eval_vec, gpu_kv[i].v);
            total_gpu_bytes +|= 2 * l.k_bhtd_bf16.len * kv_elem_bytes;
        }
        for (0..rec_count) |i| {
            const r = staged.recurrent_layers[i];
            gpu_rec[i].layer_id = r.layer_id;
            if (r.conv_f32.len > 0) {
                const csh = [_]c_int{ 1, @intCast(r.conv_rows), @intCast(r.conv_dim) };
                gpu_rec[i].conv = try hostF32ToTensorDeferred(allocator, r.conv_f32, &csh, kv_dtype, s);
                try appendEvalHandle(eval_vec, gpu_rec[i].conv);
                total_gpu_bytes +|= r.conv_f32.len * kv_elem_bytes;
            }
            if (r.state_f32.len > 0) {
                const ssh = [_]c_int{ 1, @intCast(r.state_d0), @intCast(r.state_d1), @intCast(r.state_d2) };
                gpu_rec[i].state = try hostF32ToTensorDeferred(allocator, r.state_f32, &ssh, ssm_dtype, s);
                try appendEvalHandle(eval_vec, gpu_rec[i].state);
                total_gpu_bytes +|= r.state_f32.len * ssm_elem_bytes;
            }
        }
        for (0..qsa_count) |i| {
            const q = staged.qsa_indexers[i];
            gpu_qsa[i].layer_id = q.layer_id;
            gpu_qsa[i].pool_stride = @intCast(q.pool_stride);
            gpu_qsa[i].n_pool = @intCast(q.n_pool);
            if (q.ring_f32.len > 0 and q.idx_hd > 0 and staged.n_tokens > 0) {
                const lin = mongrelkv.page.linearizeCircularQsaRing(allocator, q.ring_f32, q.idx_hd, staged.n_tokens, 32) catch return error.MongrelKvGeometryMismatch;
                defer if (lin.data.len > 0) allocator.free(lin.data);
                if (lin.rows > 0) {
                    const rsh = [_]c_int{ 1, @intCast(lin.rows), @intCast(q.idx_hd) };
                    gpu_qsa[i].ring = try hostF32ToTensorDeferred(allocator, lin.data, &rsh, kv_dtype, s);
                    try appendEvalHandle(eval_vec, gpu_qsa[i].ring);
                    total_gpu_bytes +|= lin.data.len * kv_elem_bytes;
                }
            }
            if (q.pooled_f32.len > 0 and q.idx_hd > 0) {
                const psh = [_]c_int{ 1, @intCast(q.n_pool), @intCast(q.idx_hd) };
                gpu_qsa[i].pooled = try hostF32ToTensorDeferred(allocator, q.pooled_f32, &psh, kv_dtype, s);
                try appendEvalHandle(eval_vec, gpu_qsa[i].pooled);
                total_gpu_bytes +|= q.pooled_f32.len * kv_elem_bytes;
            }
        }
        if (!is_partial and staged.ple_conv_f32.len > 0 and staged.ple_conv_rows > 0 and staged.ple_conv_dim > 0) {
            const psh = [_]c_int{ 1, @intCast(staged.ple_conv_rows), @intCast(staged.ple_conv_dim) };
            gpu_ple = try hostF32ToTensorDeferred(allocator, staged.ple_conv_f32, &psh, kv_dtype, s);
            try appendEvalHandle(eval_vec, gpu_ple);
            total_gpu_bytes +|= staged.ple_conv_f32.len * kv_elem_bytes;
        }

        // Single batched eval across all staged tensors before atomic Phase-2 commit.
        if (mlx.mlx_vector_array_size(eval_vec) > 0) {
            try mlx.check(mlx.mlx_eval(eval_vec));
        }
        gpuCache().insertRetained(cache_key, gpu_kv, gpu_rec, gpu_qsa, gpu_ple, total_gpu_bytes);
    }

    if (is_partial) {
        try sliceGpuKvInPlace(gpu_kv, staged, plan.kv_slice_start, plan.kv_slice_len, s);
    }

    // Phase 2: Transactional commit into live slot KVCache + SSMCacheEntry.
    // Any mid-loop failure rolls back or scrubs mutated KV layers before returning.
    var prefilled_prefix = false;
    var written_kv: usize = 0;
    var committed = false;
    errdefer if (!committed) {
        rollbackBuffers(cache, moe_seq_offset, s, existing_prefix, prefilled_prefix, gpu_kv[0..written_kv]);
    };

    if (plan.prefix_prefill_end > plan.prefix_prefill_start) {
        prefilled_prefix = true;
        try prefillPrefixBeforeHydration(allocator, handle, ctx, full_prompt[plan.prefix_prefill_start..plan.prefix_prefill_end]);
    }

    for (staged.kv_layers) |l| {
        if (cache.entries[l.layer_id].offset != expected_layer_offset) {
            return error.MongrelKvGeometryMismatch;
        }
    }

    for (gpu_kv, 0..) |g, wi| {
        var view = try cache.update(g.layer_id, g.k, g.v, s, 0);
        view.deinit();
        written_kv = wi + 1;
    }

    if (!is_partial and staged.sparse_swa_compacted and staged.pos_offset > 0 and cache.swa_ring_window > 0 and staged.n_tokens >= cache.swa_ring_window) {
        for (0..cache.entries.len) |li| {
            if (!xfm.config.isGlobalLayer(@intCast(li))) {
                kv_cache.resetKVEntry(&cache.entries[li]);
            }
        }
    }
    if (!is_partial) if (ssm_entries) |ssm| {
        for (gpu_rec) |*g| {
            const dst: *SSMCacheEntry = &ssm[g.layer_id];
            if (g.conv.ctx != null) {
                if (dst.conv_state.ctx != null) _ = mlx.mlx_array_free(dst.conv_state);
                dst.conv_state = g.conv;
                g.conv = .{ .ctx = null };
            }
            if (g.state.ctx != null) {
                if (dst.ssm_state.ctx != null) _ = mlx.mlx_array_free(dst.ssm_state);
                dst.ssm_state = g.state;
                g.state = .{ .ctx = null };
            }
            dst.initialized = true;
        }
        for (gpu_qsa) |*g| {
            const dst: *SSMCacheEntry = &ssm[g.layer_id];
            freeQsaFields(dst);
            if (g.ring.ctx != null) {
                dst.aux_state = g.ring;
                g.ring = .{ .ctx = null };
            }
            if (g.pooled.ctx != null) {
                dst.qsa_pooled = g.pooled;
                g.pooled = .{ .ctx = null };
            }
            dst.qsa_ratio = g.pool_stride;
            dst.qsa_hist_rows = @intCast(staged.n_tokens);
            dst.initialized = true;
        }
        if (gpu_ple.ctx != null or staged.tok_hist.len > 0) {
            const dst: *SSMCacheEntry = &ssm[staged.ple_layer_id];
            if (gpu_ple.ctx != null) {
                if (dst.aux_state.ctx != null) _ = mlx.mlx_array_free(dst.aux_state);
                dst.aux_state = gpu_ple;
                gpu_ple = .{ .ctx = null };
            }
            if (staged.tok_hist.len > 0) {
                dst.ple_prev = mongrelkv.page.extractPlePrevTail(staged.tok_hist, xfm.config.ngram_size, xfm.config.ngram_eos);
                dst.ple_prev_valid = true;
            }
            dst.initialized = true;
        }
    };

    const hydrated_end: usize = plan.final_hydrated_end;
    cache.step = hydrated_end;
    moe_seq_offset.* = hydrated_end;
    committed = true;

    log.info(
        "[mongrelkv] hydrated {s}_v{d} tokens={d} slice={d}+{d} pos_offset={d} kv_layers={d} rec_layers={d} sparse_swa={} gpu_hit={}\n",
        .{
            @tagName(staged.format),
            staged.version,
            staged.n_tokens,
            plan.kv_slice_start,
            plan.kv_slice_len,
            staged.pos_offset,
            staged.kv_layers.len,
            rec_count,
            staged.sparse_swa_compacted,
            gpu_cache_hit,
        },
    );

    return staged.pos_offset;
}

/// Startup warmup of Cooler/Metal MongrelKV hydration ops (BF16/FP32 upload, dtype cast to
/// `xfm.actDtype()` and `xfm.config.gdnStateDtype()`, 4D slice, and batched `mlx_eval`) so
/// the first live MongrelKV request avoids cold Metal shader compilation latency.
pub fn warmupOps(xfm: *trunk_mod.Trunk) void {
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    warmupOpsInner(xfm) catch |err| {
        log.warn("[mongrelkv] op warmup skipped ({s}); first hydration will compile ops inline\n", .{@errorName(err)});
    };
}

fn warmupOpsInner(xfm: *trunk_mod.Trunk) !void {
    const s = xfm.s;
    const kv_dtype = xfm.actDtype();
    const ssm_dtype = xfm.config.gdnStateDtype();
    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    const bf16_zeros: [32]u16 = @splat(0);
    const f32_zeros: [32]f32 = @splat(0.0);
    const sh = [_]c_int{ 1, 1, 1, 32 };

    const kv_arr = try hostBf16ToTensorDeferred(&bf16_zeros, &sh, kv_dtype, s);
    defer _ = mlx.mlx_array_free(kv_arr);
    try appendEvalHandle(eval_vec, kv_arr);

    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, kv_arr, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, 1, 32 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    try appendEvalHandle(eval_vec, sliced);

    var stack_buf: [256]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const ssm_arr = try hostF32ToTensorDeferred(fba.allocator(), &f32_zeros, &sh, ssm_dtype, s);
    defer _ = mlx.mlx_array_free(ssm_arr);
    try appendEvalHandle(eval_vec, ssm_arr);

    try mlx.check(mlx.mlx_eval(eval_vec));
}

fn prefillPrefixBeforeHydration(
    allocator: std.mem.Allocator,
    handle: arch_handle.Handle,
    ctx: *trunk_mod.ForwardCtx,
    prefix_ids: []const u32,
) !void {
    if (prefix_ids.len == 0) return;
    const chunk_cap: usize = 2048;
    const ids_i32 = try allocator.alloc(i32, prefix_ids.len);
    defer allocator.free(ids_i32);
    for (prefix_ids, 0..) |id, idx| ids_i32[idx] = @intCast(id);

    const prev_skip_lm_head = ctx.skip_lm_head;
    ctx.skip_lm_head = true;
    defer ctx.skip_lm_head = prev_skip_lm_head;

    var pos: usize = 0;
    while (pos < ids_i32.len) {
        const end = @min(pos + chunk_cap, ids_i32.len);
        const span = ids_i32[pos..end];
        const inp_shape = [_]c_int{ 1, @intCast(span.len) };
        const inp = try mlx.newData(span.ptr, &inp_shape, .int32);
        defer _ = mlx.mlx_array_free(inp);
        const out = try arch_handle.forward(handle, ctx, inp);
        _ = mlx.mlx_array_free(out);
        try mlx.checkError();
        pos = end;
    }
}
