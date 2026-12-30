//! Sushi Metal/Cooler engine adapter for two-phase atomic MongrelKV page hydration
//! (`MKKV` v1/v2 sparse global-only and `MHSP` v1/v2 Qwen4 hybrid) into per-slot
//! `KVCache` and `SSMCacheEntry` tensors.

const std = @import("std");
const mlx = @import("tensor.zig");
const arch_handle = @import("arch/handle.zig");
const kv_cache = @import("kv_cache.zig");
const mongrelkv = @import("mongrelkv/root.zig");
const ssm_cache = @import("ssm_cache.zig");
const trunk_mod = @import("trunk.zig");
const log = @import("log.zig");

const KVCache = trunk_mod.KVCache;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;

/// Upload a pre-validated finite host BF16 (`u16`) slice directly as a Cooler `.bfloat16` tensor
/// (zero FP32 staging copy, zero redundant finiteness scan, zero GPU `astype`, evaluated in batch).
fn hostBf16ToTensorDeferred(
    data: []const u16,
    shape: []const c_int,
) !mlx.mlx_array {
    return try mlx.newData(data.ptr, shape, .bfloat16);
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
            if (@abs(v) > 65504.0) return error.MongrelKvNonFinite;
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

/// Two-phase atomic GPU hydration for a Sushi `Slot`'s `KVCache` + `SSMCacheEntry` slice.
/// Re-verifies scheduler-pinned SHA-256 + CRC32 (TOCTOU guard), stages ALL GPU buffers before
/// mutating live cache state, linearizes circular QSA 64-entry indexer rings, and populates
/// the exact trailing `ngram_size - 1` EOS-padded `ple_prev` window.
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
    const staged = &prep.staged;
    staged.verifyStagedIntegrity(&prep.pinned_sha256, prep.pinned_crc32) catch return error.MongrelKvToctouMismatch;
    if (cache.config.scheme != .off) return error.MongrelKvUnsupportedKvQuant;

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
        try prefillPrefixBeforeHydration(allocator, handle, ctx, full_prompt[0..staged.pos_offset]);
    }

    const xfm = arch_handle.trunk(handle);
    const s = xfm.s;
    const kv_dtype: mlx.mlx_dtype = .bfloat16;
    const ssm_dtype: mlx.mlx_dtype = if (staged.format == .mhsp) xfm.config.gdnStateDtype() else .float32;

    // Phase 1B: Validate slot cache/SSM bounds before allocating GPU arrays.
    for (staged.kv_layers) |l| {
        if (l.layer_id >= cache.entries.len) return error.MongrelKvGeometryMismatch;
        if (cache.entries[l.layer_id].offset != staged.pos_offset) return error.MongrelKvGeometryMismatch;
    }
    if (staged.recurrent_layers.len > 0 or staged.qsa_indexers.len > 0 or staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) {
        const ssm = ssm_entries orelse return error.MongrelKvUnsupportedArchitecture;
        for (staged.recurrent_layers) |r| {
            if (r.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        for (staged.qsa_indexers) |q| {
            if (q.layer_id >= ssm.len) return error.MongrelKvGeometryMismatch;
        }
        if ((staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) and staged.ple_layer_id >= ssm.len) {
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

    const gpu_rec = try allocator.alloc(StagedGpuRec, staged.recurrent_layers.len);
    defer {
        for (gpu_rec) |g| {
            if (g.conv.ctx != null) _ = mlx.mlx_array_free(g.conv);
            if (g.state.ctx != null) _ = mlx.mlx_array_free(g.state);
        }
        allocator.free(gpu_rec);
    }
    for (gpu_rec) |*g| g.* = .{ .layer_id = 0 };

    const gpu_qsa = try allocator.alloc(StagedGpuQsa, staged.qsa_indexers.len);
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

    const eval_vec = mlx.mlx_vector_array_new();
    if (eval_vec.ctx == null) return error.OutOfMemory;
    defer _ = mlx.mlx_vector_array_free(eval_vec);

    for (staged.kv_layers, 0..) |l, i| {
        const sh = [_]c_int{ 1, @intCast(l.n_kv_heads), @intCast(l.n_tokens), @intCast(l.head_dim) };
        gpu_kv[i].layer_id = l.layer_id;
        gpu_kv[i].k = try hostBf16ToTensorDeferred(l.k_bhtd_bf16, &sh);
        gpu_kv[i].v = try hostBf16ToTensorDeferred(l.v_bhtd_bf16, &sh);
        try appendEvalHandle(eval_vec, gpu_kv[i].k);
        try appendEvalHandle(eval_vec, gpu_kv[i].v);
    }
    for (staged.recurrent_layers, 0..) |r, i| {
        gpu_rec[i].layer_id = r.layer_id;
        if (r.conv_f32.len > 0) {
            const csh = [_]c_int{ 1, @intCast(r.conv_rows), @intCast(r.conv_dim) };
            gpu_rec[i].conv = try hostF32ToTensorDeferred(allocator, r.conv_f32, &csh, kv_dtype, s);
            try appendEvalHandle(eval_vec, gpu_rec[i].conv);
        }
        if (r.state_f32.len > 0) {
            const ssh = [_]c_int{ 1, @intCast(r.state_d0), @intCast(r.state_d1), @intCast(r.state_d2) };
            gpu_rec[i].state = try hostF32ToTensorDeferred(allocator, r.state_f32, &ssh, ssm_dtype, s);
            try appendEvalHandle(eval_vec, gpu_rec[i].state);
        }
    }
    for (staged.qsa_indexers, 0..) |q, i| {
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
            }
        }
        if (q.pooled_f32.len > 0 and q.idx_hd > 0) {
            const psh = [_]c_int{ 1, @intCast(q.n_pool), @intCast(q.idx_hd) };
            gpu_qsa[i].pooled = try hostF32ToTensorDeferred(allocator, q.pooled_f32, &psh, kv_dtype, s);
            try appendEvalHandle(eval_vec, gpu_qsa[i].pooled);
        }
    }
    if (staged.ple_conv_f32.len > 0 and staged.ple_conv_rows > 0 and staged.ple_conv_dim > 0) {
        const psh = [_]c_int{ 1, @intCast(staged.ple_conv_rows), @intCast(staged.ple_conv_dim) };
        gpu_ple = try hostF32ToTensorDeferred(allocator, staged.ple_conv_f32, &psh, kv_dtype, s);
        try appendEvalHandle(eval_vec, gpu_ple);
    }

    // Single batched eval across all staged tensors before atomic Phase-2 commit.
    if (mlx.mlx_vector_array_size(eval_vec) > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
    }

    // Phase 2: Atomic commit into live slot KVCache + SSMCacheEntry.
    // Unpopulated SWA layers remain strictly empty (or cleared if `[0, pos_offset)` has aged out of the window).
    for (gpu_kv) |g| {
        var view = try cache.update(g.layer_id, g.k, g.v, s, 0);
        view.deinit();
    }
    if (staged.sparse_swa_compacted and staged.pos_offset > 0 and cache.swa_ring_window > 0 and staged.n_tokens >= cache.swa_ring_window) {
        for (0..cache.entries.len) |li| {
            if (!xfm.config.isGlobalLayer(@intCast(li))) {
                kv_cache.resetKVEntry(&cache.entries[li]);
            }
        }
    }
    if (ssm_entries) |ssm| {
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
    }

    const hydrated_end: usize = @as(usize, staged.pos_offset) + @as(usize, staged.n_tokens);
    cache.step = hydrated_end;
    moe_seq_offset.* = hydrated_end;

    log.info(
        "[mongrelkv] hydrated {s}_v{d} tokens={d} pos_offset={d} kv_layers={d} rec_layers={d} sparse_swa={}\n",
        .{ @tagName(staged.format), staged.version, staged.n_tokens, staged.pos_offset, staged.kv_layers.len, staged.recurrent_layers.len, staged.sparse_swa_compacted },
    );

    return staged.pos_offset;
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
