//! MongrelKV page decoding, FP64 RoPE rebasing, architecture compatibility checks,
//! and two-phase atomic staging for `MKKV` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2.
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated wire codec).

const std = @import("std");
const builtin = @import("builtin");
const mk = @import("mongrelkv_c");
const security = @import("security.zig");

extern fn mk_mkkv_parse_with_limits(
    data: [*]const u8,
    len: usize,
    strict_bolt_geometry: c_int,
    max_blob_bytes: usize,
    max_decoded_bytes: usize,
    out: *mk.mk_mkkv_page_t,
) mk.mk_status_t;

extern fn mk_mhsp_inspect_decoded_bytes(
    data: [*]const u8,
    len: usize,
    out_required_decoded: *u64,
) mk.mk_status_t;

extern fn mk_mhsp_decode_with_limits(
    data: [*]const u8,
    len: usize,
    max_blob_bytes: usize,
    max_decoded_bytes: usize,
    out: *mk.mk_mhsp_page_t,
    out_required_decoded: ?*u64,
) mk.mk_status_t;

extern fn mk_chsp_inspect_decoded_bytes(
    data: [*]const u8,
    len: usize,
    out_required_decoded: *u64,
) mk.mk_status_t;

extern fn mk_chsp_decode_with_limits(
    data: [*]const u8,
    len: usize,
    max_blob_bytes: usize,
    max_decoded_bytes: usize,
    out: *mk.mk_chsp_page_t,
    out_required_decoded: ?*u64,
) mk.mk_status_t;

/// Key mirroring GPU hydrated cache identity without importing MLX/Cooler tensor types.
pub const HydratedResidencyKey = struct {
    model_ptr: usize = 0,
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8 = @splat(0),
    page_sha256: [64]u8 = @splat(0),
    page_crc32: u32 = 0,
    pos_offset: u32 = 0,
    captured_token_origin: u32 = 0,
    kv_dtype_id: u32 = 0,
    ssm_dtype_id: u32 = 0,

    pub fn eql(a: *const HydratedResidencyKey, b: *const HydratedResidencyKey) bool {
        return a.model_ptr == b.model_ptr and
            a.page_crc32 == b.page_crc32 and
            a.pos_offset == b.pos_offset and
            a.captured_token_origin == b.captured_token_origin and
            a.kv_dtype_id == b.kv_dtype_id and
            a.ssm_dtype_id == b.ssm_dtype_id and
            std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
            std.mem.eql(u8, &a.isolation_salt, &b.isolation_salt);
    }
};

/// Active pin lease held by a metadata-only `StagedHydration` while in flight so
/// LRU eviction in `HydratedGpuCache` cannot drop the entry between HTTP probe and use.
pub const HydratedResidencyLease = struct {
    ctx: ?*anyopaque = null,
    release_fn: ?*const fn (ctx: *anyopaque, key: *const HydratedResidencyKey, generation: u64) void = null,
    key: HydratedResidencyKey = .{},
    generation: u64 = 0,

    pub fn release(self: *HydratedResidencyLease) void {
        if (self.release_fn) |rf| {
            if (self.ctx) |c| {
                rf(c, &self.key, self.generation);
            }
        }
        self.release_fn = null;
        self.ctx = null;
        self.generation = 0;
    }
};

/// Inspect the exact full-page expanded FP32 + tok_hist decoded byte count of an MHSP header without allocating tensors.
pub fn inspectMhspFullDecodedBytes(raw_bytes: []const u8) ?u64 {
    if (raw_bytes.len == 0) return null;
    var req: u64 = 0;
    if (mk_mhsp_inspect_decoded_bytes(raw_bytes.ptr, raw_bytes.len, &req) != mk.MK_OK) return null;
    return req;
}

/// Inspect the exact full-page expanded FP32 decoded byte count of a CHSP header without allocating tensors.
pub fn inspectChspFullDecodedBytes(raw_bytes: []const u8) ?u64 {
    if (raw_bytes.len == 0) return null;
    var req: u64 = 0;
    if (mk_chsp_inspect_decoded_bytes(raw_bytes.ptr, raw_bytes.len, &req) != mk.MK_OK) return null;
    return req;
}

/// Returns true iff raw IEEE-754 BF16 bits represent a finite value (not NaN or Inf).
pub inline fn bf16IsFinite(bits: u16) bool {
    return (bits & 0x7F80) != 0x7F80;
}

/// Exact widening conversion from IEEE-754 BF16 bits to FP32.
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// IEEE-754 round-to-nearest-even FP32 -> BF16 conversion, failing closed on non-finite input or BF16 overflow.
pub inline fn f32ToBf16RneFinite(v: f32) HydrateError!u16 {
    if (!std.math.isFinite(v)) return error.NonFiniteValue;
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    const bf: u16 = @intCast(rounded >> 16);
    if (!bf16IsFinite(bf)) return error.NonFiniteValue;
    return bf;
}

/// Exact IEEE-754 FP16 bits -> FP32 conversion, failing closed on NaN or Inf.
pub inline fn f16ToF32Finite(bits: u16) HydrateError!f32 {
    if ((bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// Convert a validated finite FP32 slice to BF16 (RNE) into caller-owned `dst`, rejecting overflow to Inf.
pub fn f32SliceToBf16Checked(src: []const f32, dst: []u16) HydrateError!void {
    if (src.len != dst.len) return error.GeometryMismatch;
    for (src, dst) |v, *out| {
        out.* = try f32ToBf16RneFinite(v);
    }
}

pub const PageFormat = enum {
    mkkv,
    mhsp,
    chsp,
};

pub const RopeStyle = enum {
    proportional,
    neox,
    norm,
    none,

    pub fn toC(self: RopeStyle) mk.mk_rope_style_t {
        return switch (self) {
            .proportional => mk.MK_ROPE_PROPORTIONAL,
            .neox => mk.MK_ROPE_NEOX,
            .norm => mk.MK_ROPE_NORM,
            .none => mk.MK_ROPE_NONE,
        };
    }
};

pub const LayerSpec = struct {
    kind: enum { full, sliding, gdn, mamba2, other } = .full,
    head_dim: u32 = 0,
    n_kv_heads: u32 = 0,
    rope_dim: u32 = 0,
    rope_base: f64 = 10000.0,
    rope_style: RopeStyle = .neox,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: bool = false,
    yarn_ext_factor: f64 = 0.0,
};

pub const ArchFamily = enum {
    standard_or_gemma,
    hybrid_mhsp,
    nemotron_h_cascade,
    other,
};

/// Architecture-neutral target model geometry used for fail-closed validation and RoPE rebasing.
pub const ModelGeometry = struct {
    arch: ArchFamily = .standard_or_gemma,
    model_type: []const u8 = "",
    num_hidden_layers: u32 = 0,
    hidden_size: u32 = 0,
    vocab_size: u32 = 0,
    max_context: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    global_head_dim: u32 = 0,
    has_sliding_window: bool = false,
    sliding_window: u32 = 0,
    sliding_window_pattern: u32 = 0,
    rope_proportional: bool = false,
    rope_theta: f64 = 10000.0,
    rope_local_base: f64 = 10000.0,
    partial_rotary_factor_global: f64 = 1.0,
    freq_scale: f64 = 1.0,
    has_k_norm_after_rope: bool = false,
    yarn_ext_factor: f64 = 0.0,
    layers: []const LayerSpec = &.{},

    // Qwen4 (`MHSP`) fields
    gdn_nk: u32 = 0,
    gdn_nv: u32 = 0,
    gdn_dk: u32 = 0,
    gdn_dv: u32 = 0,
    gdn_dconv: u32 = 0,
    ple_index: u32 = 0,
    ple_conv_k: u32 = 0,
    ple_ngram: u32 = 0,
    hc: u32 = 0,
    idx_hd: u32 = 0,
    idx_kpool: u32 = 0,

    // Nemotron-H / Cascade 3 (`CHSP`) fields (fails closed as UnsupportedArchitecture on Sushi's non-NemotronH models)
    ssm_conv_kernel: u32 = 0,
    ssm_inner_size: u32 = 0,
    ssm_n_groups: u32 = 0,
    ssm_state_size: u32 = 0,
    ssm_n_heads: u32 = 0,
    ssm_head_dim: u32 = 0,

    pub fn layerSpec(self: *const ModelGeometry, layer_id: u32) LayerSpec {
        if (layer_id < self.layers.len) return self.layers[layer_id];
        const is_global = !self.has_sliding_window or self.sliding_window_pattern == 0 or
            ((layer_id % self.sliding_window_pattern) == self.sliding_window_pattern - 1);
        const hd = if (is_global and self.global_head_dim > 0) self.global_head_dim else self.head_dim;
        const rdim: u32 = if (is_global)
            @intFromFloat(@round(@as(f64, @floatFromInt(hd)) * self.partial_rotary_factor_global))
        else
            hd;
        return .{
            .kind = if (is_global) .full else .sliding,
            .head_dim = hd,
            .n_kv_heads = self.n_kv_heads,
            .rope_dim = rdim,
            .rope_base = if (is_global) self.rope_theta else self.rope_local_base,
            .rope_style = if (is_global and self.rope_proportional) .proportional else .neox,
            .freq_scale = self.freq_scale,
            .has_k_norm_after_rope = self.has_k_norm_after_rope,
            .yarn_ext_factor = self.yarn_ext_factor,
        };
    }
};

pub const DEFAULT_MAX_DECODED_BYTES: usize = security.MAX_DECODED_BYTES;

pub const HydrateError = error{
    UnknownMagic,
    DecodeFailed,
    BlobSizeLimitExceeded,
    DecodedSizeLimitExceeded,
    InvalidByteLimitEnv,
    NonFiniteValue,
    UnsupportedArchitecture,
    UnsupportedPosOffset,
    UnsupportedRopeRebase,
    GeometryMismatch,
    HybridFingerprintMismatch,
    ContextOverflow,
    ToctouMismatch,
    OutOfMemory,
};

/// Staged K/V layer in engine `[1, n_kv_heads, n_tokens, head_dim]` contiguous BF16 (`u16`) order.
/// Directly matches Cooler's `.bfloat16` KVCache storage (2x smaller than FP32, zero host FP32 cast).
pub const StagedKvLayer = struct {
    layer_id: u32,
    is_global: bool,
    n_kv_heads: u32,
    n_tokens: u32,
    head_dim: u32,
    k_bhtd_bf16: []u16 = &.{},
    v_bhtd_bf16: []u16 = &.{},

    pub fn deinit(self: *StagedKvLayer, allocator: std.mem.Allocator) void {
        if (self.k_bhtd_bf16.len > 0) allocator.free(self.k_bhtd_bf16);
        if (self.v_bhtd_bf16.len > 0) allocator.free(self.v_bhtd_bf16);
    }
};

/// Result of planning pure-GQA hydration against an existing salted prefix cache restore of `existing_prefix` tokens.
pub const SlicePlan = struct {
    pub const Kind = enum {
        full,
        partial_slice,
        already_covered,
    };

    kind: Kind,
    prefix_prefill_start: u32,
    prefix_prefill_end: u32,
    kv_slice_start: u32,
    kv_slice_len: u32,
    final_hydrated_end: u32,
};

pub const StagedQsaIndexer = struct {
    layer_id: u32,
    idx_hd: u32,
    pool_stride: u32,
    n_pool: u32,
    ring_f32: []f32,
    pooled_f32: []f32,

    pub fn deinit(self: *StagedQsaIndexer, allocator: std.mem.Allocator) void {
        if (self.ring_f32.len > 0) allocator.free(self.ring_f32);
        if (self.pooled_f32.len > 0) allocator.free(self.pooled_f32);
    }
};

pub const StagedRecurrentLayer = struct {
    layer_id: u32,
    conv_rows: u32,
    conv_dim: u32,
    conv_f32: []f32,
    state_d0: u32, // GDN: nv; Mamba2: ssm_n_heads
    state_d1: u32, // GDN: dv; Mamba2: ssm_head_dim
    state_d2: u32, // GDN: dk; Mamba2: ssm_state_size
    state_f32: []f32,

    pub fn deinit(self: *StagedRecurrentLayer, allocator: std.mem.Allocator) void {
        if (self.conv_f32.len > 0) allocator.free(self.conv_f32);
        if (self.state_f32.len > 0) allocator.free(self.state_f32);
    }
};

/// Fully decoded, validated, RoPE-rebased, finite CPU-side hydration plan (Phase 1 of two-phase atomic injection).
/// Holds scheduler-pinned wire `page_sha256` + `page_crc32` digests for O(1) worker-side TOCTOU checks.
pub const StagedHydration = struct {
    allocator: std.mem.Allocator,
    format: PageFormat,
    version: u16,
    n_tokens: u32,
    pos_offset: u32,
    captured_token_origin: u32,
    sparse_swa_compacted: bool,
    is_complete_pure_attention_mkkv: bool = false,
    page_crc32: u32,
    page_sha256: [64]u8,
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    cache_variant: u64,

    /// True when produced by the stat-verified hydrated-first fast path: host tensor slices are
    /// intentionally empty because tensors are already resident in the GPU hydrated cache.
    metadata_only: bool = false,
    /// Optional pin lease keeping the matched GPU hydrated cache entry pinned until this staged hydration is freed.
    residency_lease: ?HydratedResidencyLease = null,
    kv_layers: []StagedKvLayer = &.{},
    qsa_indexers: []StagedQsaIndexer = &.{},
    recurrent_layers: []StagedRecurrentLayer = &.{},

    // MHSP PLE + token history + nextn hidden
    ple_layer_id: u32 = 0,
    ple_conv_rows: u32 = 0,
    ple_conv_dim: u32 = 0,
    has_ple_conv: bool = false,
    ple_conv_f32: []f32 = &.{},
    tok_hist: []i32 = &.{},
    last_h_nextn_f32: []f32 = &.{},
    has_mtp_layer: bool = false,

    // CHSP metadata
    chsp_rope_dim: u32 = 0,
    last_hidden_f32: []f32 = &.{},

    pub fn deinit(self: *StagedHydration) void {
        if (self.residency_lease) |*lease| {
            lease.release();
        }
        const a = self.allocator;
        for (self.kv_layers) |*l| l.deinit(a);
        if (self.kv_layers.len > 0) a.free(self.kv_layers);
        for (self.qsa_indexers) |*q| q.deinit(a);
        if (self.qsa_indexers.len > 0) a.free(self.qsa_indexers);
        for (self.recurrent_layers) |*r| r.deinit(a);
        if (self.recurrent_layers.len > 0) a.free(self.recurrent_layers);
        if (self.ple_conv_f32.len > 0) a.free(self.ple_conv_f32);
        if (self.tok_hist.len > 0) a.free(self.tok_hist);
        if (self.last_h_nextn_f32.len > 0) a.free(self.last_h_nextn_f32);
        if (self.last_hidden_f32.len > 0) a.free(self.last_hidden_f32);
        self.* = undefined;
    }

    /// Worker-side TOCTOU verification against scheduler-pinned wire page SHA-256 and CRC32.
    pub fn verifyStagedIntegrity(self: *const StagedHydration, expected_sha256: []const u8, expected_crc32: u32) HydrateError!void {
        if (self.page_crc32 != expected_crc32) return error.ToctouMismatch;
        const ok = security.ctEqHex32(&self.page_sha256, expected_sha256) catch return error.ToctouMismatch;
        if (!ok) return error.ToctouMismatch;
    }

    /// True iff this staged page is a complete pure-attention (non-SWA, non-hybrid) MKKV page
    /// eligible for salted HotPrefixCache reuse and partial-overlap slice-injection.
    pub fn isCompletePureAttentionMkkv(self: *const StagedHydration) bool {
        return self.format == .mkkv and self.is_complete_pure_attention_mkkv and !self.sparse_swa_compacted and self.kv_layers.len > 0;
    }

    /// Plan hydration against `existing_prefix` tokens already resident in the slot cache:
    /// - `existing_prefix <= pos_offset`: prefill `[existing_prefix .. pos_offset)` then inject full page.
    /// - `pos_offset < existing_prefix < pos_offset + n_tokens`: pure-GQA partial-overlap slice-injection
    ///   of `[existing_prefix - pos_offset .. n_tokens)` (keys already RoPE-rebased by `pos_offset - origin`,
    ///   zero double shift). Fails closed on sparse-SWA or hybrid pages.
    /// - `existing_prefix >= pos_offset + n_tokens`: page already covered (0 KV writes) on pure-GQA.
    pub fn slicePlan(self: *const StagedHydration, existing_prefix: u32) HydrateError!SlicePlan {
        const end_pos = std.math.add(u32, self.pos_offset, self.n_tokens) catch return error.ContextOverflow;
        if (existing_prefix <= self.pos_offset) {
            if (existing_prefix > 0 and !self.isCompletePureAttentionMkkv()) {
                return error.UnsupportedPosOffset;
            }
            return .{
                .kind = .full,
                .prefix_prefill_start = existing_prefix,
                .prefix_prefill_end = self.pos_offset,
                .kv_slice_start = 0,
                .kv_slice_len = self.n_tokens,
                .final_hydrated_end = end_pos,
            };
        }
        if (!self.isCompletePureAttentionMkkv()) return error.UnsupportedPosOffset;
        if (existing_prefix >= end_pos) {
            return .{
                .kind = .already_covered,
                .prefix_prefill_start = existing_prefix,
                .prefix_prefill_end = existing_prefix,
                .kv_slice_start = self.n_tokens,
                .kv_slice_len = 0,
                .final_hydrated_end = existing_prefix,
            };
        }
        const slice_start = existing_prefix - self.pos_offset;
        return .{
            .kind = .partial_slice,
            .prefix_prefill_start = existing_prefix,
            .prefix_prefill_end = existing_prefix,
            .kv_slice_start = slice_start,
            .kv_slice_len = self.n_tokens - slice_start,
            .final_hydrated_end = end_pos,
        };
    }

    /// Estimate resident CPU heap bytes owned by this staged hydration (for bounded admission cache accounting).
    pub fn estimateMemoryBytes(self: *const StagedHydration) usize {
        var total: usize = @sizeOf(StagedHydration);
        for (self.kv_layers) |l| {
            total +|= l.k_bhtd_bf16.len * @sizeOf(u16) +| l.v_bhtd_bf16.len * @sizeOf(u16);
        }
        for (self.qsa_indexers) |q| {
            total +|= q.ring_f32.len * @sizeOf(f32) +| q.pooled_f32.len * @sizeOf(f32);
        }
        for (self.recurrent_layers) |r| {
            total +|= r.conv_f32.len * @sizeOf(f32) +| r.state_f32.len * @sizeOf(f32);
        }
        total +|= self.ple_conv_f32.len * @sizeOf(f32);
        total +|= self.tok_hist.len * @sizeOf(i32);
        total +|= self.last_h_nextn_f32.len * @sizeOf(f32);
        total +|= self.last_hidden_f32.len * @sizeOf(f32);
        return total;
    }

    /// Deep-clone this staged hydration into `allocator` (used by TOCTOU-safe digest & immutable caches
    /// to avoid repeating wire decode, INT4/INT8 dequantization, and FP64 RoPE rebasing).
    pub fn clone(self: *const StagedHydration, allocator: std.mem.Allocator) HydrateError!StagedHydration {
        const kv: []StagedKvLayer = if (self.kv_layers.len > 0) (allocator.alloc(StagedKvLayer, self.kv_layers.len) catch return error.OutOfMemory) else &.{};
        var kv_done: usize = 0;
        errdefer {
            for (0..kv_done) |i| kv[i].deinit(allocator);
            if (kv.len > 0) allocator.free(kv);
        }
        for (self.kv_layers, 0..) |l, i| {
            const k: []u16 = if (l.k_bhtd_bf16.len > 0) (allocator.dupe(u16, l.k_bhtd_bf16) catch return error.OutOfMemory) else &.{};
            errdefer if (k.len > 0) allocator.free(k);
            const v: []u16 = if (l.v_bhtd_bf16.len > 0) (allocator.dupe(u16, l.v_bhtd_bf16) catch return error.OutOfMemory) else &.{};
            kv[i] = .{
                .layer_id = l.layer_id,
                .is_global = l.is_global,
                .n_kv_heads = l.n_kv_heads,
                .n_tokens = l.n_tokens,
                .head_dim = l.head_dim,
                .k_bhtd_bf16 = k,
                .v_bhtd_bf16 = v,
            };
            kv_done = i + 1;
        }

        const qsa: []StagedQsaIndexer = if (self.qsa_indexers.len > 0) (allocator.alloc(StagedQsaIndexer, self.qsa_indexers.len) catch return error.OutOfMemory) else &.{};
        var qsa_done: usize = 0;
        errdefer {
            for (0..qsa_done) |i| qsa[i].deinit(allocator);
            if (qsa.len > 0) allocator.free(qsa);
        }
        for (self.qsa_indexers, 0..) |q, i| {
            const ring: []f32 = if (q.ring_f32.len > 0) (allocator.dupe(f32, q.ring_f32) catch return error.OutOfMemory) else &.{};
            errdefer if (ring.len > 0) allocator.free(ring);
            const pool: []f32 = if (q.pooled_f32.len > 0) (allocator.dupe(f32, q.pooled_f32) catch return error.OutOfMemory) else &.{};
            qsa[i] = .{
                .layer_id = q.layer_id,
                .idx_hd = q.idx_hd,
                .pool_stride = q.pool_stride,
                .n_pool = q.n_pool,
                .ring_f32 = ring,
                .pooled_f32 = pool,
            };
            qsa_done = i + 1;
        }

        const rec: []StagedRecurrentLayer = if (self.recurrent_layers.len > 0) (allocator.alloc(StagedRecurrentLayer, self.recurrent_layers.len) catch return error.OutOfMemory) else &.{};
        var rec_done: usize = 0;
        errdefer {
            for (0..rec_done) |i| rec[i].deinit(allocator);
            if (rec.len > 0) allocator.free(rec);
        }
        for (self.recurrent_layers, 0..) |r, i| {
            const conv: []f32 = if (r.conv_f32.len > 0) (allocator.dupe(f32, r.conv_f32) catch return error.OutOfMemory) else &.{};
            errdefer if (conv.len > 0) allocator.free(conv);
            const st: []f32 = if (r.state_f32.len > 0) (allocator.dupe(f32, r.state_f32) catch return error.OutOfMemory) else &.{};
            rec[i] = .{
                .layer_id = r.layer_id,
                .conv_rows = r.conv_rows,
                .conv_dim = r.conv_dim,
                .conv_f32 = conv,
                .state_d0 = r.state_d0,
                .state_d1 = r.state_d1,
                .state_d2 = r.state_d2,
                .state_f32 = st,
            };
            rec_done = i + 1;
        }

        const ple: []f32 = if (self.ple_conv_f32.len > 0) (allocator.dupe(f32, self.ple_conv_f32) catch return error.OutOfMemory) else &.{};
        errdefer if (ple.len > 0) allocator.free(ple);
        const th: []i32 = if (self.tok_hist.len > 0) (allocator.dupe(i32, self.tok_hist) catch return error.OutOfMemory) else &.{};
        errdefer if (th.len > 0) allocator.free(th);
        const nextn: []f32 = if (self.last_h_nextn_f32.len > 0) (allocator.dupe(f32, self.last_h_nextn_f32) catch return error.OutOfMemory) else &.{};
        errdefer if (nextn.len > 0) allocator.free(nextn);
        const lh: []f32 = if (self.last_hidden_f32.len > 0) (allocator.dupe(f32, self.last_hidden_f32) catch return error.OutOfMemory) else &.{};
        errdefer if (lh.len > 0) allocator.free(lh);

        return .{
            .allocator = allocator,
            .format = self.format,
            .version = self.version,
            .n_tokens = self.n_tokens,
            .pos_offset = self.pos_offset,
            .captured_token_origin = self.captured_token_origin,
            .sparse_swa_compacted = self.sparse_swa_compacted,
            .is_complete_pure_attention_mkkv = self.is_complete_pure_attention_mkkv,
            .page_crc32 = self.page_crc32,
            .page_sha256 = self.page_sha256,
            .isolation_salt = self.isolation_salt,
            .cache_variant = self.cache_variant,
            .metadata_only = self.metadata_only,
            .kv_layers = kv,
            .qsa_indexers = qsa,
            .recurrent_layers = rec,
            .ple_layer_id = self.ple_layer_id,
            .ple_conv_rows = self.ple_conv_rows,
            .ple_conv_dim = self.ple_conv_dim,
            .has_ple_conv = self.has_ple_conv,
            .ple_conv_f32 = ple,
            .tok_hist = th,
            .last_h_nextn_f32 = nextn,
            .has_mtp_layer = self.has_mtp_layer,
            .chsp_rope_dim = self.chsp_rope_dim,
            .last_hidden_f32 = lh,
        };
    }
};

pub fn detectFormat(bytes: []const u8) ?PageFormat {
    const fmt = mk.mk_detect_format(if (bytes.len == 0) null else bytes.ptr, bytes.len);
    return switch (fmt) {
        mk.MK_FORMAT_MKKV => .mkkv,
        mk.MK_FORMAT_MHSP => .mhsp,
        mk.MK_FORMAT_CHSP => .chsp,
        else => null,
    };
}

/// Linearize the chronological trailing `tail_rows = @min(n_pos, @min(max_rows, ring_rows))`
/// rows ending at logical position `n_pos` from an `MHSP` circular `indexer_ring` indexed by `pos % ring_rows`
/// (typically 64 entries, `pos & 63`).
pub fn linearizeCircularQsaRing(
    allocator: std.mem.Allocator,
    ring_f32: []const f32,
    idx_hd: u32,
    n_pos: u32,
    max_rows: u32,
) HydrateError!struct { rows: u32, data: []f32 } {
    if (idx_hd == 0 or n_pos == 0 or max_rows == 0 or ring_f32.len == 0) {
        return .{ .rows = 0, .data = &.{} };
    }
    const hd: usize = idx_hd;
    if (ring_f32.len % hd != 0) return error.GeometryMismatch;
    const ring_rows: usize = ring_f32.len / hd;
    if (ring_rows == 0) return error.GeometryMismatch;
    const tail_rows: usize = @min(@as(usize, n_pos), @min(@as(usize, max_rows), ring_rows));
    const start_pos: usize = @as(usize, n_pos) - tail_rows;
    const out = allocator.alloc(f32, tail_rows * hd) catch return error.OutOfMemory;
    for (0..tail_rows) |m| {
        const slot = (start_pos + m) % ring_rows;
        @memcpy(out[m * hd .. (m + 1) * hd], ring_f32[slot * hd .. (slot + 1) * hd]);
    }
    return .{ .rows = @intCast(tail_rows), .data = out };
}

/// Extract the exact trailing `ctx_len = @min(8, ngram_size -| 1)` PLE token history,
/// left-padding with `eos_token_id` when `tok_hist.len < ctx_len` (matching `qwen4_ple`).
pub fn extractPlePrevTail(tok_hist: []const i32, ngram_size: u32, eos_token_id: u32) [8]u32 {
    var out: [8]u32 = @splat(eos_token_id);
    const ctx_len: usize = @min(out.len, @as(usize, ngram_size -| 1));
    if (ctx_len == 0 or tok_hist.len == 0) return out;
    const take: usize = @min(ctx_len, tok_hist.len);
    const src_start: usize = tok_hist.len - take;
    const dst_start: usize = ctx_len - take;
    for (0..take) |i| {
        const raw = tok_hist[src_start + i];
        out[dst_start + i] = if (raw >= 0) @intCast(raw) else eos_token_id;
    }
    return out;
}

/// Transpose `[T, H, D]` (MongrelKV wire layout) to `[1, H, T, D]` (engine KVCache layout)
/// while verifying every element is finite.
pub fn transposeThdToBhtdChecked(
    src_thd: []const f32,
    dst_bhtd: []f32,
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) HydrateError!void {
    const expected = n_tokens * n_kv_heads * head_dim;
    if (src_thd.len != expected or dst_bhtd.len != expected) return error.GeometryMismatch;
    for (0..n_tokens) |t| {
        for (0..n_kv_heads) |h| {
            const src_off = (t * n_kv_heads + h) * head_dim;
            const dst_off = (h * n_tokens + t) * head_dim;
            for (0..head_dim) |d| {
                const v = src_thd[src_off + d];
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                dst_bhtd[dst_off + d] = v;
            }
        }
    }
}

/// Apply canonical FP64-accumulated RoPE rebasing to `[n_vecs, head_dim]` keys via `mk_rope_rebase_keys_f32`.
pub fn rebaseRopeKeysF32(
    keys: []f32,
    n_vecs: usize,
    delta_pos: i64,
    style: RopeStyle,
    head_dim: usize,
    rope_dim: usize,
    rope_base: f64,
    freq_scale: f64,
    has_k_norm_after_rope: bool,
    yarn_ext_factor: f64,
) HydrateError!void {
    if (delta_pos != 0 and yarn_ext_factor != 0.0) return error.UnsupportedRopeRebase;
    var params: mk.mk_rope_params_t = .{
        .style = style.toC(),
        .head_dim = head_dim,
        .rope_dim = rope_dim,
        .rope_base = rope_base,
        .freq_scale = freq_scale,
        .has_k_norm_after_rope = if (has_k_norm_after_rope) 1 else 0,
        .ext_factor = yarn_ext_factor,
    };
    const st = mk.mk_rope_rebase_keys_f32_checked(
        if (keys.len == 0) null else keys.ptr,
        keys.len,
        n_vecs,
        delta_pos,
        &params,
    );
    if (st == mk.MK_OK) return;
    if (st == mk.MK_ERR_UNSUPPORTED) return error.UnsupportedRopeRebase;
    if (st == mk.MK_ERR_NON_FINITE) return error.NonFiniteValue;
    return error.DecodeFailed;
}

pub const StageOptions = struct {
    pos_offset: u32 = 0,
    tenant_id: []const u8 = "",
    strict_bolt_geometry: bool = false,
    /// Optional explicit upper bound on serialized wire blob bytes.
    /// When null, resolves `MONGRELKV_MAX_BLOB_BYTES` > `security.MAX_PAGE_BYTES` (1 GiB).
    max_blob_bytes: ?usize = null,
    /// Optional explicit upper bound on worst-case FP32 expanded KV bytes for MKKV admission.
    /// When null, resolves `MONGRELKV_MAX_DECODED_BYTES` > `DEFAULT_MAX_DECODED_BYTES` (4 GiB on 64-bit).
    max_decoded_bytes: ?usize = null,
    /// Optional diagnostic output populated with exact full-page required byte minimums when
    /// a blob or decoded byte ceiling is exceeded.
    ceiling_error: ?*security.ByteCeilingExceeded = null,
    expected_model_fp: ?[32]u8 = null,
    expected_tokenizer_fp: ?[32]u8 = null,
    expected_adapter_fp: ?[32]u8 = null,
    expected_prefix_token_sha256: ?[32]u8 = null,
};

fn mapSecurityLimitError(err: security.SecurityError, is_decoded: bool) HydrateError {
    return switch (err) {
        error.InvalidByteLimitEnv => error.InvalidByteLimitEnv,
        error.SizeLimitExceeded => if (is_decoded) error.DecodedSizeLimitExceeded else error.BlobSizeLimitExceeded,
        else => error.DecodeFailed,
    };
}

/// Zero-allocation full-page expanded FP32 byte calculation across all MKKV v1/v2 layer descriptors.
/// Returns `null` on any structural/truncation/trailing-byte defect so malformed blobs still fail
/// via `mk_mkkv_parse` with `error.DecodeFailed` rather than reporting bogus byte ceilings.
pub fn inspectMkkvFullDecodedBytes(data: []const u8) ?u64 {
    if (data.len < mk.MK_MKKV_HEADER_BYTES) return null;
    if (!std.mem.eql(u8, data[0..4], "MKKV")) return null;
    const version = std.mem.readInt(u16, data[4..6], .little);
    if (version != mk.MK_MKKV_VERSION_V1 and version != mk.MK_MKKV_VERSION_V2) return null;
    const scope_byte = data[6];
    if (scope_byte > mk.MK_SCOPE_GENERIC_MLA) return null;
    const n_kv_heads = std.mem.readInt(u16, data[10..12], .little);
    const n_tokens = std.mem.readInt(u32, data[12..16], .little);
    const n_layers = std.mem.readInt(u16, data[16..18], .little);
    const flags = std.mem.readInt(u16, data[18..20], .little);
    if (flags != 0 or n_tokens == 0 or n_kv_heads == 0 or n_layers == 0 or n_layers > mk.MK_MKKV_MAX_GENERIC_LAYERS) {
        return null;
    }

    const plane_bytes: u64 = if (scope_byte == mk.MK_SCOPE_GENERIC_MLA) 4 else 8;
    const desc_bytes: usize = if (version == mk.MK_MKKV_VERSION_V1)
        mk.MK_MKKV_V1_LAYER_DESC_BYTES
    else
        mk.MK_MKKV_V2_LAYER_DESC_BYTES;

    var pos: usize = mk.MK_MKKV_HEADER_BYTES;
    var total_decoded: u64 = 0;
    for (0..n_layers) |_| {
        const desc_end = std.math.add(usize, pos, desc_bytes) catch return null;
        if (desc_end > data.len) return null;
        const d = data[pos..desc_end];
        pos = desc_end;

        const head_dim = std.mem.readInt(u16, d[2..4], .little);
        if (head_dim == 0) return null;
        const len_off: usize = if (version == mk.MK_MKKV_VERSION_V1) 6 else 8;
        const k_len: usize = std.mem.readInt(u32, d[len_off..][0..4], .little);
        const v_len: usize = std.mem.readInt(u32, d[len_off + 4 ..][0..4], .little);
        const ks_len: usize = std.mem.readInt(u32, d[len_off + 8 ..][0..4], .little);
        const vs_len: usize = std.mem.readInt(u32, d[len_off + 12 ..][0..4], .little);

        pos = std.math.add(usize, pos, k_len) catch return null;
        pos = std.math.add(usize, pos, v_len) catch return null;
        pos = std.math.add(usize, pos, ks_len) catch return null;
        pos = std.math.add(usize, pos, vs_len) catch return null;
        if (pos > data.len) return null;

        const th = std.math.mul(u64, n_tokens, n_kv_heads) catch return null;
        const n_el = std.math.mul(u64, th, head_dim) catch return null;
        const layer_fp32 = std.math.mul(u64, n_el, plane_bytes) catch return null;
        total_decoded = std.math.add(u64, total_decoded, layer_fp32) catch return null;
    }
    if (pos != data.len) return null;
    return total_decoded;
}

/// Phase 1: Decode, validate geometry/architecture/RoPE/finiteness, and build a complete
/// CPU-side `StagedHydration` without mutating any live GPU/cache state.
pub fn stageVerifiedPage(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
) HydrateError!StagedHydration {
    const fmt = detectFormat(verified.bytes) orelse return error.UnknownMagic;
    const sha_slice = [_][]const u8{&verified.sha256_hex};
    const salt = security.computePrefixCacheIsolationSalt(
        opts.tenant_id,
        &sha_slice,
        if (verified.system_prompt_sha256) |*s| s else null,
        if (verified.vo_basis_sha256) |*b| b else null,
        opts.pos_offset,
    ) catch return error.DecodeFailed;
    return switch (fmt) {
        .mkkv => try stageMkkv(allocator, verified, geo, opts, salt),
        .mhsp => try stageMhsp(allocator, verified, geo, opts, salt),
        .chsp => try stageChsp(allocator, verified, geo, opts, salt),
    };
}

const MAX_PARALLEL_STAGE_WORKERS: usize = 8;
const PARALLEL_STAGE_ELEM_THRESHOLD: usize = 4096;
const ROPE_CHUNK_MAX_FLOATS: usize = 64 * 1024; // 256 KiB L2-resident scratch per worker

inline fn readU16Le(ptr: [*]const u8) u16 {
    return std.mem.readInt(u16, ptr[0..2], .little);
}

/// SIMD-accelerated BF16 finite scan + direct copy of `n_u16` little-endian BF16 words.
fn copyBf16WireRowChecked(src_bytes: [*]const u8, dst_bf16: []u16) HydrateError!void {
    const n = dst_bf16.len;
    const VecU16 = @Vector(16, u16);
    const exp_mask: VecU16 = @splat(0x7F80);
    var i: usize = 0;

    if (comptime builtin.cpu.arch.endian() == .little) {
        while (i + 16 <= n) : (i += 16) {
            var lane_arr: [16]u16 = undefined;
            @memcpy(std.mem.asBytes(&lane_arr), src_bytes[i * 2 .. (i + 16) * 2]);
            const v: VecU16 = lane_arr;
            if (@reduce(.Or, (v & exp_mask) == exp_mask)) return error.NonFiniteValue;
            dst_bf16[i..][0..16].* = lane_arr;
        }
    }
    while (i < n) : (i += 1) {
        const bits = readU16Le(src_bytes + i * 2);
        if (!bf16IsFinite(bits)) return error.NonFiniteValue;
        dst_bf16[i] = bits;
    }
}

/// Fused single-pass MKKV wire `[T, H, D]` -> transposed `[1, H, T, D]` BF16 (`[]u16`) with
/// canonical validation and finiteness checks (zero intermediate FP32 buffer).
fn stageMkkvTensorToBhtdBf16(
    data: [*c]const u8,
    data_len: usize,
    scales_f16: [*c]const u8,
    scales_len: usize,
    quant: mk.mk_mkkv_quant_t,
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
    dst_bhtd: []u16,
) HydrateError!void {
    const elems = n_tokens * n_kv_heads * head_dim;
    if (dst_bhtd.len != elems) return error.GeometryMismatch;
    if (elems == 0) return;
    if (data == null and data_len > 0) return error.DecodeFailed;
    if (scales_f16 == null and scales_len > 0) return error.DecodeFailed;

    if (quant == mk.MK_MKKV_QUANT_BF16) {
        const exp_bytes = std.math.mul(usize, elems, 2) catch return error.GeometryMismatch;
        if (data_len != exp_bytes or scales_len != 0) return error.GeometryMismatch;
        if (n_kv_heads == 1) {
            try copyBf16WireRowChecked(data, dst_bhtd);
            return;
        }
        for (0..n_tokens) |t| {
            for (0..n_kv_heads) |h| {
                const src_off = (t * n_kv_heads + h) * head_dim * 2;
                const dst_off = (h * n_tokens + t) * head_dim;
                try copyBf16WireRowChecked(data + src_off, dst_bhtd[dst_off .. dst_off + head_dim]);
            }
        }
        return;
    }

    if ((head_dim % 32) != 0) return error.GeometryMismatch;
    const groups_per_vec = head_dim / 32;
    const n_groups = (n_tokens * n_kv_heads) * groups_per_vec;
    const exp_scales = std.math.mul(usize, n_groups, 2) catch return error.GeometryMismatch;

    if (quant == mk.MK_MKKV_QUANT_INT8_G32) {
        if (data_len != elems or scales_len != exp_scales) return error.GeometryMismatch;
        for (0..n_tokens) |t| {
            for (0..n_kv_heads) |h| {
                const vec_idx = t * n_kv_heads + h;
                const dst_base = (h * n_tokens + t) * head_dim;
                for (0..groups_per_vec) |g| {
                    const grp_idx = vec_idx * groups_per_vec + g;
                    const s_bits = readU16Le(scales_f16 + grp_idx * 2);
                    if ((s_bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
                    if ((s_bits & 0x8000) != 0) return error.DecodeFailed;
                    const scale = try f16ToF32Finite(s_bits);
                    const q_base = grp_idx * 32;
                    const out_base = dst_base + g * 32;
                    for (0..32) |j| {
                        const q: i8 = @bitCast(data[q_base + j]);
                        if (q == std.math.minInt(i8)) return error.DecodeFailed;
                        if (s_bits == 0 and q != 0) return error.DecodeFailed;
                        const v: f32 = @as(f32, @floatFromInt(q)) * scale;
                        dst_bhtd[out_base + j] = try f32ToBf16RneFinite(v);
                    }
                }
            }
        }
        return;
    }

    if (quant == mk.MK_MKKV_QUANT_INT4_G32) {
        if (data_len != elems / 2 or scales_len != exp_scales) return error.GeometryMismatch;
        for (0..n_tokens) |t| {
            for (0..n_kv_heads) |h| {
                const vec_idx = t * n_kv_heads + h;
                const dst_base = (h * n_tokens + t) * head_dim;
                for (0..groups_per_vec) |g| {
                    const grp_idx = vec_idx * groups_per_vec + g;
                    const s_bits = readU16Le(scales_f16 + grp_idx * 2);
                    const scale = try f16ToF32Finite(s_bits);
                    const p_base = grp_idx * 16;
                    const out_base = dst_base + g * 32;
                    for (0..16) |b| {
                        const u = data[p_base + b] ^ 0x88;
                        const lo: i32 = @as(i32, u & 0x0F) - 8;
                        const hi: i32 = @as(i32, u >> 4) - 8;
                        const v0: f32 = @as(f32, @floatFromInt(lo)) * scale;
                        const v1: f32 = @as(f32, @floatFromInt(hi)) * scale;
                        dst_bhtd[out_base + b * 2] = try f32ToBf16RneFinite(v0);
                        dst_bhtd[out_base + b * 2 + 1] = try f32ToBf16RneFinite(v1);
                    }
                }
            }
        }
        return;
    }

    return error.DecodeFailed;
}

/// Dequantize a contiguous slice of `count_vecs` vectors starting at vector `vec_start` from an MKKV tensor into `out_f32`.
fn dequantMkkvVecChunkToF32(
    data: [*c]const u8,
    data_len: usize,
    scales_f16: [*c]const u8,
    scales_len: usize,
    quant: mk.mk_mkkv_quant_t,
    head_dim: usize,
    vec_start: usize,
    count_vecs: usize,
    out_f32: []f32,
) HydrateError!void {
    const chunk_elems = count_vecs * head_dim;
    if (out_f32.len < chunk_elems) return error.GeometryMismatch;
    if (quant == mk.MK_MKKV_QUANT_BF16) {
        const byte_off = vec_start * head_dim * 2;
        const byte_len = chunk_elems * 2;
        if (byte_off + byte_len > data_len or scales_len != 0) return error.GeometryMismatch;
        for (0..chunk_elems) |i| {
            const bits = readU16Le(data + byte_off + i * 2);
            if (!bf16IsFinite(bits)) return error.NonFiniteValue;
            out_f32[i] = bf16ToF32(bits);
        }
        return;
    }
    if ((head_dim % 32) != 0) return error.GeometryMismatch;
    const groups_per_vec = head_dim / 32;
    const grp_start = vec_start * groups_per_vec;
    const grp_count = count_vecs * groups_per_vec;
    if ((grp_start + grp_count) * 2 > scales_len) return error.GeometryMismatch;

    if (quant == mk.MK_MKKV_QUANT_INT8_G32) {
        if ((grp_start + grp_count) * 32 > data_len) return error.GeometryMismatch;
        for (0..grp_count) |g| {
            const grp_idx = grp_start + g;
            const s_bits = readU16Le(scales_f16 + grp_idx * 2);
            if ((s_bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
            if ((s_bits & 0x8000) != 0) return error.DecodeFailed;
            const scale = try f16ToF32Finite(s_bits);
            const q_base = grp_idx * 32;
            const o_base = g * 32;
            for (0..32) |j| {
                const q: i8 = @bitCast(data[q_base + j]);
                if (q == std.math.minInt(i8)) return error.DecodeFailed;
                if (s_bits == 0 and q != 0) return error.DecodeFailed;
                const v: f32 = @as(f32, @floatFromInt(q)) * scale;
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                out_f32[o_base + j] = v;
            }
        }
        return;
    }

    if (quant == mk.MK_MKKV_QUANT_INT4_G32) {
        if ((grp_start + grp_count) * 16 > data_len) return error.GeometryMismatch;
        for (0..grp_count) |g| {
            const grp_idx = grp_start + g;
            const s_bits = readU16Le(scales_f16 + grp_idx * 2);
            const scale = try f16ToF32Finite(s_bits);
            const p_base = grp_idx * 16;
            const o_base = g * 32;
            for (0..16) |b| {
                const u = data[p_base + b] ^ 0x88;
                const lo: i32 = @as(i32, u & 0x0F) - 8;
                const hi: i32 = @as(i32, u >> 4) - 8;
                const v0: f32 = @as(f32, @floatFromInt(lo)) * scale;
                const v1: f32 = @as(f32, @floatFromInt(hi)) * scale;
                if (!std.math.isFinite(v0) or !std.math.isFinite(v1)) return error.NonFiniteValue;
                out_f32[o_base + b * 2] = v0;
                out_f32[o_base + b * 2 + 1] = v1;
            }
        }
        return;
    }
    return error.DecodeFailed;
}

fn mkkvKStorageQuant(q: mk.mk_mkkv_quant_t) HydrateError!mk.mk_mkkv_quant_t {
    return switch (q) {
        mk.MK_MKKV_QUANT_BF16 => mk.MK_MKKV_QUANT_BF16,
        mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT => mk.MK_MKKV_QUANT_INT8_G32,
        mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT => mk.MK_MKKV_QUANT_INT4_G32,
        mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT, mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512 => error.UnsupportedArchitecture,
        else => error.DecodeFailed,
    };
}

fn mkkvVStorageQuant(q: mk.mk_mkkv_quant_t) HydrateError!mk.mk_mkkv_quant_t {
    return switch (q) {
        mk.MK_MKKV_QUANT_BF16 => mk.MK_MKKV_QUANT_BF16,
        mk.MK_MKKV_QUANT_INT8_G32 => mk.MK_MKKV_QUANT_INT8_G32,
        mk.MK_MKKV_QUANT_INT4_G32,
        mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
        mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT,
        => mk.MK_MKKV_QUANT_INT4_G32,
        mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT, mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512 => error.UnsupportedArchitecture,
        else => error.DecodeFailed,
    };
}

fn mkkvVNeedsFwht(q: mk.mk_mkkv_quant_t) bool {
    return q == mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT or q == mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT;
}

/// Chunked wire -> L2 scratch FP32 -> canonical FP64 RoPE rebase -> transposed `[1, H, T, D]` BF16 (`[]u16`).
/// Only invoked when `delta_pos != 0`. Uses caller-provided scratch buffer so worker threads never allocate.
fn stageMkkvKeyWithChunkedRopeToBhtdBf16(
    lv: mk.mk_mkkv_layer_view_t,
    n_tokens: usize,
    n_kv_heads: usize,
    lspec: LayerSpec,
    delta_pos: i64,
    scratch_f32: []f32,
    dst_bhtd: []u16,
) HydrateError!void {
    const k_quant = try mkkvKStorageQuant(lv.quant);
    const head_dim: usize = lv.head_dim;
    const total_vecs = n_tokens * n_kv_heads;
    const elems = total_vecs * head_dim;
    if (dst_bhtd.len != elems) return error.GeometryMismatch;
    if (head_dim == 0 or scratch_f32.len < head_dim) return error.GeometryMismatch;
    const chunk_vecs_cap = scratch_f32.len / head_dim;

    var vec_start: usize = 0;
    while (vec_start < total_vecs) {
        const count = @min(chunk_vecs_cap, total_vecs - vec_start);
        const chunk_slice = scratch_f32[0 .. count * head_dim];
        try dequantMkkvVecChunkToF32(
            lv.k_data,
            lv.k_data_len,
            lv.k_scales_f16,
            lv.k_scales_len,
            k_quant,
            head_dim,
            vec_start,
            count,
            chunk_slice,
        );
        try rebaseRopeKeysF32(
            chunk_slice,
            count,
            delta_pos,
            lspec.rope_style,
            head_dim,
            lspec.rope_dim,
            lspec.rope_base,
            lspec.freq_scale,
            lspec.has_k_norm_after_rope,
            lspec.yarn_ext_factor,
        );
        for (0..count) |vi| {
            const global_v = vec_start + vi;
            const t = global_v / n_kv_heads;
            const h = global_v % n_kv_heads;
            const src_off = vi * head_dim;
            const dst_off = (h * n_tokens + t) * head_dim;
            for (0..head_dim) |d| {
                dst_bhtd[dst_off + d] = try f32ToBf16RneFinite(chunk_slice[src_off + d]);
            }
        }
        vec_start += count;
    }
}

/// Chunked wire INT4 -> L2 scratch FP32 -> canonical orthonormal FP64 FWHT -> transposed `[1, H, T, D]` BF16 (`[]u16`).
fn stageMkkvValueWithChunkedFwhtToBhtdBf16(
    lv: mk.mk_mkkv_layer_view_t,
    n_tokens: usize,
    n_kv_heads: usize,
    scratch_f32: []f32,
    dst_bhtd: []u16,
) HydrateError!void {
    const v_quant = try mkkvVStorageQuant(lv.quant);
    const head_dim: usize = lv.head_dim;
    const total_vecs = n_tokens * n_kv_heads;
    const elems = total_vecs * head_dim;
    if (dst_bhtd.len != elems) return error.GeometryMismatch;
    if (head_dim == 0 or scratch_f32.len < head_dim) return error.GeometryMismatch;
    const chunk_vecs_cap = scratch_f32.len / head_dim;

    var vec_start: usize = 0;
    while (vec_start < total_vecs) {
        const count = @min(chunk_vecs_cap, total_vecs - vec_start);
        const chunk_slice = scratch_f32[0 .. count * head_dim];
        try dequantMkkvVecChunkToF32(
            lv.v_data,
            lv.v_data_len,
            lv.v_scales_f16,
            lv.v_scales_len,
            v_quant,
            head_dim,
            vec_start,
            count,
            chunk_slice,
        );
        const st = mk.mk_fwht_f32_rows(
            chunk_slice.ptr,
            chunk_slice.len,
            count,
            head_dim,
            chunk_slice.ptr,
            chunk_slice.len,
        );
        if (st != mk.MK_OK) return mapCStatus(st);
        for (0..count) |vi| {
            const global_v = vec_start + vi;
            const t = global_v / n_kv_heads;
            const h = global_v % n_kv_heads;
            const src_off = vi * head_dim;
            const dst_off = (h * n_tokens + t) * head_dim;
            for (0..head_dim) |d| {
                dst_bhtd[dst_off + d] = try f32ToBf16RneFinite(chunk_slice[src_off + d]);
            }
        }
        vec_start += count;
    }
}

/// Fused single-pass hybrid (`MHSP`/`CHSP`) wire `[T, H, D]` (`F16` or `Q8_0`) -> transposed `[1, H, T, D]` BF16 (`[]u16`).
fn stageHybridKvTensorToBhtdBf16(
    data: [*c]const u8,
    data_len: usize,
    kv_type: u8,
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
    dst_bhtd: []u16,
) HydrateError!void {
    const elems = n_tokens * n_kv_heads * head_dim;
    if (dst_bhtd.len != elems) return error.GeometryMismatch;
    if (elems == 0) return;
    if (data == null and data_len > 0) return error.DecodeFailed;

    if (kv_type == mk.MK_HYBRID_KV_F16) {
        const exp_bytes = std.math.mul(usize, elems, 2) catch return error.GeometryMismatch;
        if (data_len != exp_bytes) return error.GeometryMismatch;
        for (0..n_tokens) |t| {
            for (0..n_kv_heads) |h| {
                const src_base = (t * n_kv_heads + h) * head_dim * 2;
                const dst_base = (h * n_tokens + t) * head_dim;
                for (0..head_dim) |d| {
                    const v = try f16ToF32Finite(readU16Le(data + src_base + d * 2));
                    dst_bhtd[dst_base + d] = try f32ToBf16RneFinite(v);
                }
            }
        }
        return;
    }

    if (kv_type == mk.MK_HYBRID_KV_Q8_0) {
        if ((elems % 32) != 0) return error.GeometryMismatch;
        const n_blocks = elems / 32;
        const exp_bytes = std.math.mul(usize, n_blocks, 34) catch return error.GeometryMismatch;
        if (data_len != exp_bytes) return error.GeometryMismatch;

        if ((head_dim % 32) == 0) {
            const blocks_per_vec = head_dim / 32;
            for (0..n_tokens) |t| {
                for (0..n_kv_heads) |h| {
                    const vec_idx = t * n_kv_heads + h;
                    const dst_base = (h * n_tokens + t) * head_dim;
                    for (0..blocks_per_vec) |b| {
                        const blk_idx = vec_idx * blocks_per_vec + b;
                        const blk_off = blk_idx * 34;
                        const scale = try f16ToF32Finite(readU16Le(data + blk_off));
                        const out_base = dst_base + b * 32;
                        for (0..32) |j| {
                            const q: i8 = @bitCast(data[blk_off + 2 + j]);
                            const v: f32 = @as(f32, @floatFromInt(q)) * scale;
                            dst_bhtd[out_base + j] = try f32ToBf16RneFinite(v);
                        }
                    }
                }
            }
        } else {
            const token_stride = n_kv_heads * head_dim;
            for (0..n_blocks) |blk_idx| {
                const blk_off = blk_idx * 34;
                const scale = try f16ToF32Finite(readU16Le(data + blk_off));
                const elem_base = blk_idx * 32;
                for (0..32) |j| {
                    const q: i8 = @bitCast(data[blk_off + 2 + j]);
                    const v: f32 = @as(f32, @floatFromInt(q)) * scale;
                    const linear = elem_base + j;
                    const t = linear / token_stride;
                    const rem = linear % token_stride;
                    const h = rem / head_dim;
                    const d = rem % head_dim;
                    dst_bhtd[(h * n_tokens + t) * head_dim + d] = try f32ToBf16RneFinite(v);
                }
            }
        }
        return;
    }

    return error.DecodeFailed;
}

/// Run `n_items` independent layer jobs across up to `MAX_PARALLEL_STAGE_WORKERS` threads
/// with work-stealing, guaranteed join-all, and automatic inline fallback when spawning fails
/// or total work is below `PARALLEL_STAGE_ELEM_THRESHOLD`.
fn runParallelLayerJobs(
    n_items: usize,
    total_elems: usize,
    worker_count_cap: usize,
    ctx: anytype,
    comptime worker_fn: fn (@TypeOf(ctx), usize) void,
) void {
    if (n_items == 0) return;
    if (n_items <= 1 or total_elems < PARALLEL_STAGE_ELEM_THRESHOLD or worker_count_cap <= 1) {
        worker_fn(ctx, 0);
        return;
    }
    const cpu_count = std.Thread.getCpuCount() catch 1;
    const desired = @min(n_items, @min(worker_count_cap, @min(cpu_count, MAX_PARALLEL_STAGE_WORKERS)));
    if (desired <= 1) {
        worker_fn(ctx, 0);
        return;
    }

    var threads: [MAX_PARALLEL_STAGE_WORKERS - 1]?std.Thread = @splat(null);
    const spawn_n = desired - 1;
    for (0..spawn_n) |wi| {
        threads[wi] = std.Thread.spawn(.{}, worker_fn, .{ ctx, wi + 1 }) catch null;
    }
    // Always participate on the calling thread (inline fallback even if every spawn failed).
    worker_fn(ctx, 0);
    for (0..spawn_n) |wi| {
        if (threads[wi]) |t| t.join();
    }
}

fn stageMkkv(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    const eff_max_blob = security.resolveMaxBlobBytes(opts.max_blob_bytes) catch |err| return mapSecurityLimitError(err, false);
    const eff_max_decoded = security.resolveMaxDecodedBytes(opts.max_decoded_bytes) catch |err| return mapSecurityLimitError(err, true);
    if (verified.bytes.len > eff_max_blob) {
        if (opts.ceiling_error) |ce| {
            ce.* = .{
                .kind = .blob,
                .required_bytes = verified.bytes.len,
                .limit_bytes = eff_max_blob,
                .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
            };
        }
        return error.BlobSizeLimitExceeded;
    }
    const pre_full_decoded = inspectMkkvFullDecodedBytes(verified.bytes);
    if (pre_full_decoded) |full_decoded| {
        if (full_decoded > eff_max_decoded) {
            if (opts.ceiling_error) |ce| {
                ce.* = .{
                    .kind = .decoded,
                    .required_bytes = full_decoded,
                    .limit_bytes = eff_max_decoded,
                    .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
                };
            }
            return error.DecodedSizeLimitExceeded;
        }
    }

    var page: mk.mk_mkkv_page_t = undefined;
    const st = mk_mkkv_parse_with_limits(
        verified.bytes.ptr,
        verified.bytes.len,
        if (opts.strict_bolt_geometry) 1 else 0,
        eff_max_blob,
        eff_max_decoded,
        &page,
    );
    if (st != mk.MK_OK) {
        if (st == mk.MK_ERR_SIZE_LIMIT) {
            if (pre_full_decoded) |full_decoded| {
                if (full_decoded > eff_max_decoded) {
                    if (opts.ceiling_error) |ce| {
                        ce.* = .{
                            .kind = .decoded,
                            .required_bytes = full_decoded,
                            .limit_bytes = eff_max_decoded,
                            .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
                        };
                    }
                    return error.DecodedSizeLimitExceeded;
                }
            }
            if (verified.bytes.len > eff_max_blob) {
                if (opts.ceiling_error) |ce| {
                    ce.* = .{
                        .kind = .blob,
                        .required_bytes = verified.bytes.len,
                        .limit_bytes = eff_max_blob,
                        .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
                    };
                }
                return error.BlobSizeLimitExceeded;
            }
        }
        return mapCStatus(st);
    }
    defer mk.mk_mkkv_page_free(&page);

    if (page.scope == mk.MK_SCOPE_GENERIC_MLA) return error.UnsupportedArchitecture;
    if (geo.arch != .standard_or_gemma) return error.UnsupportedArchitecture;
    if (geo.num_hidden_layers == 0 or page.n_kv_heads == 0) return error.GeometryMismatch;
    if (geo.layers.len == 0 and (geo.n_kv_heads == 0 or page.n_kv_heads != geo.n_kv_heads)) return error.GeometryMismatch;
    const end_pos = std.math.add(u64, opts.pos_offset, page.n_tokens) catch return error.ContextOverflow;
    if (geo.max_context > 0 and end_pos >= geo.max_context) return error.ContextOverflow;

    const delta_pos: i64 = @as(i64, opts.pos_offset) - @as(i64, verified.captured_token_origin);
    const n_layers: usize = page.n_layers;
    var expected_global: usize = 0;
    var expected_swa: usize = 0;
    for (0..geo.num_hidden_layers) |li| {
        switch (geo.layerSpec(@intCast(li)).kind) {
            .full => expected_global += 1,
            .sliding => expected_swa += 1,
            .gdn, .mamba2, .other => return error.UnsupportedArchitecture,
        }
    }
    const seen_layer_ids = allocator.alloc(bool, geo.num_hidden_layers) catch return error.OutOfMemory;
    defer allocator.free(seen_layer_ids);
    @memset(seen_layer_ids, false);
    var seen_global: usize = 0;
    var seen_swa: usize = 0;
    var has_local = false;
    var any_v_fwht = false;
    var expanded_fp32_bytes: u64 = 0;
    for (0..n_layers) |i| {
        const lv = page.layers[i];
        _ = try mkkvKStorageQuant(lv.quant);
        _ = try mkkvVStorageQuant(lv.quant);
        if (mkkvVNeedsFwht(lv.quant)) any_v_fwht = true;
        const th = std.math.mul(u64, page.n_tokens, page.n_kv_heads) catch return error.DecodeFailed;
        const n_el = std.math.mul(u64, th, lv.head_dim) catch return error.DecodeFailed;
        const layer_fp32 = std.math.mul(u64, n_el, 8) catch return error.DecodeFailed;
        expanded_fp32_bytes = std.math.add(u64, expanded_fp32_bytes, layer_fp32) catch return error.DecodeFailed;
        if (lv.layer_id >= geo.num_hidden_layers) return error.GeometryMismatch;
        if (seen_layer_ids[lv.layer_id]) return error.GeometryMismatch;
        seen_layer_ids[lv.layer_id] = true;
        const lspec = geo.layerSpec(lv.layer_id);
        if (lspec.kind == .gdn or lspec.kind == .mamba2 or lspec.kind == .other) return error.UnsupportedArchitecture;
        if (lv.is_global == 0) {
            has_local = true;
            seen_swa += 1;
        } else {
            seen_global += 1;
        }
        if ((lv.is_global != 0) != (lspec.kind == .full)) return error.GeometryMismatch;
        if (lspec.head_dim > 0 and lv.head_dim != lspec.head_dim) return error.GeometryMismatch;
        const exp_kv_heads = if (lspec.n_kv_heads > 0) lspec.n_kv_heads else geo.n_kv_heads;
        if (exp_kv_heads == 0 or page.n_kv_heads != exp_kv_heads) return error.GeometryMismatch;
    }
    if (expanded_fp32_bytes > eff_max_decoded) {
        if (opts.ceiling_error) |ce| {
            ce.* = .{
                .kind = .decoded,
                .required_bytes = expanded_fp32_bytes,
                .limit_bytes = eff_max_decoded,
                .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
            };
        }
        return error.DecodedSizeLimitExceeded;
    }
    // Every global layer in `geo` MUST be hydrated, and SWA layers MUST be either all covered or all omitted (empty-SWA).
    if (seen_global != expected_global) return error.GeometryMismatch;
    if (seen_swa != 0 and seen_swa != expected_swa) return error.GeometryMismatch;
    // `spec/MKKV-v2.md` §6: non-zero delta_pos MUST fail closed on pages containing local SWA layers.
    if (delta_pos != 0 and has_local) return error.UnsupportedRopeRebase;
    if (opts.pos_offset > 0 and has_local) return error.UnsupportedPosOffset;

    var kv_layers = allocator.alloc(StagedKvLayer, n_layers) catch return error.OutOfMemory;
    var built: usize = 0;
    errdefer {
        for (kv_layers[0..built]) |*l| l.deinit(allocator);
        allocator.free(kv_layers);
    }

    var max_head_dim: usize = 0;
    var total_elems: usize = 0;
    for (0..n_layers) |i| {
        const lv = page.layers[i];
        const elems = std.math.mul(usize, @as(usize, page.n_tokens), std.math.mul(usize, @as(usize, page.n_kv_heads), @as(usize, lv.head_dim)) catch return error.GeometryMismatch) catch return error.GeometryMismatch;
        const k_bhtd_bf16 = allocator.alloc(u16, elems) catch return error.OutOfMemory;
        errdefer allocator.free(k_bhtd_bf16);
        const v_bhtd_bf16 = allocator.alloc(u16, elems) catch return error.OutOfMemory;
        errdefer allocator.free(v_bhtd_bf16);
        kv_layers[i] = .{
            .layer_id = lv.layer_id,
            .is_global = lv.is_global != 0,
            .n_kv_heads = page.n_kv_heads,
            .n_tokens = page.n_tokens,
            .head_dim = lv.head_dim,
            .k_bhtd_bf16 = k_bhtd_bf16,
            .v_bhtd_bf16 = v_bhtd_bf16,
        };
        built = i + 1;
        max_head_dim = @max(max_head_dim, lv.head_dim);
        total_elems +|= elems;
    }

    // Pre-allocate per-worker L2-hot FP32 chunk scratch on main thread when `delta_pos != 0`
    // or any layer uses FWHT so worker threads never call `allocator`.
    const cpu_count = std.Thread.getCpuCount() catch 1;
    const worker_cap = if (n_layers > 1 and total_elems >= PARALLEL_STAGE_ELEM_THRESHOLD)
        @min(n_layers, @min(cpu_count, MAX_PARALLEL_STAGE_WORKERS))
    else
        1;
    const scratch_floats_per_worker: usize = if ((delta_pos != 0 or any_v_fwht) and max_head_dim > 0)
        @max(max_head_dim, (ROPE_CHUNK_MAX_FLOATS / max_head_dim) * max_head_dim)
    else
        0;
    const rope_scratch: []f32 = if (scratch_floats_per_worker > 0)
        allocator.alloc(f32, worker_cap * scratch_floats_per_worker) catch return error.OutOfMemory
    else
        &.{};
    defer if (rope_scratch.len > 0) allocator.free(rope_scratch);

    const layer_errs = allocator.alloc(?HydrateError, n_layers) catch return error.OutOfMemory;
    defer allocator.free(layer_errs);
    @memset(layer_errs, null);

    var next_idx = std.atomic.Value(usize).init(0);
    const MkkvWorkCtx = struct {
        page: *const mk.mk_mkkv_page_t,
        geo: *const ModelGeometry,
        delta_pos: i64,
        kv_layers: []StagedKvLayer,
        layer_errs: []?HydrateError,
        rope_scratch: []f32,
        scratch_stride: usize,
        next_idx: *std.atomic.Value(usize),
    };
    const mkkvWorker = struct {
        fn run(ctx: *const MkkvWorkCtx, worker_id: usize) void {
            const n_l: usize = ctx.page.n_layers;
            const n_tok: usize = ctx.page.n_tokens;
            const n_kv: usize = ctx.page.n_kv_heads;
            const my_scratch: []f32 = if (ctx.scratch_stride > 0)
                ctx.rope_scratch[worker_id * ctx.scratch_stride .. (worker_id + 1) * ctx.scratch_stride]
            else
                &.{};
            while (true) {
                const i = ctx.next_idx.fetchAdd(1, .monotonic);
                if (i >= n_l) break;
                const lv = ctx.page.layers[i];
                const dst = &ctx.kv_layers[i];
                const k_res = if (ctx.delta_pos != 0)
                    stageMkkvKeyWithChunkedRopeToBhtdBf16(
                        lv,
                        n_tok,
                        n_kv,
                        ctx.geo.layerSpec(lv.layer_id),
                        ctx.delta_pos,
                        my_scratch,
                        dst.k_bhtd_bf16,
                    )
                else if (mkkvKStorageQuant(lv.quant)) |k_q|
                    stageMkkvTensorToBhtdBf16(
                        lv.k_data,
                        lv.k_data_len,
                        lv.k_scales_f16,
                        lv.k_scales_len,
                        k_q,
                        n_tok,
                        n_kv,
                        lv.head_dim,
                        dst.k_bhtd_bf16,
                    )
                else |err|
                    @as(HydrateError!void, err);
                if (k_res) |_| {} else |err| {
                    ctx.layer_errs[i] = err;
                    continue;
                }
                const v_res = if (mkkvVNeedsFwht(lv.quant))
                    stageMkkvValueWithChunkedFwhtToBhtdBf16(
                        lv,
                        n_tok,
                        n_kv,
                        my_scratch,
                        dst.v_bhtd_bf16,
                    )
                else if (mkkvVStorageQuant(lv.quant)) |v_q|
                    stageMkkvTensorToBhtdBf16(
                        lv.v_data,
                        lv.v_data_len,
                        lv.v_scales_f16,
                        lv.v_scales_len,
                        v_q,
                        n_tok,
                        n_kv,
                        lv.head_dim,
                        dst.v_bhtd_bf16,
                    )
                else |err|
                    @as(HydrateError!void, err);
                if (v_res) |_| {} else |err| {
                    ctx.layer_errs[i] = err;
                }
            }
        }
    }.run;

    const work_ctx: MkkvWorkCtx = .{
        .page = &page,
        .geo = geo,
        .delta_pos = delta_pos,
        .kv_layers = kv_layers,
        .layer_errs = layer_errs,
        .rope_scratch = rope_scratch,
        .scratch_stride = scratch_floats_per_worker,
        .next_idx = &next_idx,
    };
    runParallelLayerJobs(n_layers, total_elems, worker_cap, &work_ctx, mkkvWorker);

    for (layer_errs) |err_opt| {
        if (err_opt) |err| return err;
    }

    const sparse_swa = geo.has_sliding_window and n_layers < geo.num_hidden_layers;
    const concrete_layers: usize = @intCast(geo.num_hidden_layers);
    var is_pure_attn = !geo.has_sliding_window and geo.arch == .standard_or_gemma and concrete_layers > 0 and n_layers == concrete_layers;
    if (is_pure_attn and geo.layers.len > 0) {
        for (0..@min(concrete_layers, geo.layers.len)) |li| {
            if (geo.layers[li].kind != .full) {
                is_pure_attn = false;
                break;
            }
        }
    }
    return .{
        .allocator = allocator,
        .format = .mkkv,
        .version = page.version,
        .n_tokens = page.n_tokens,
        .pos_offset = opts.pos_offset,
        .captured_token_origin = verified.captured_token_origin,
        .sparse_swa_compacted = sparse_swa,
        .is_complete_pure_attention_mkkv = is_pure_attn,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .kv_layers = kv_layers,
    };
}

fn verifyHybridEnvelopeFingerprints(env: *const mk.mk_hybrid_envelope_t, opts: StageOptions) HydrateError!void {
    if (opts.expected_model_fp != null and opts.expected_tokenizer_fp != null) {
        const st = mk.mk_hybrid_envelope_verify_fingerprints(
            env,
            &opts.expected_model_fp.?,
            &opts.expected_tokenizer_fp.?,
            if (opts.expected_adapter_fp) |*p| p else null,
        );
        if (st != mk.MK_OK) return error.HybridFingerprintMismatch;
    } else {
        if (opts.expected_model_fp) |exp| {
            if (mk.mk_ct_eq(&env.model_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_tokenizer_fp) |exp| {
            if (mk.mk_ct_eq(&env.tokenizer_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
        if (opts.expected_adapter_fp) |exp| {
            if (mk.mk_ct_eq(&env.adapter_fingerprint, &exp, 32) == 0) return error.HybridFingerprintMismatch;
        }
    }
    if (opts.expected_prefix_token_sha256) |exp| {
        if (mk.mk_ct_eq(&env.prefix_token_sha256, &exp, 32) == 0) return error.HybridFingerprintMismatch;
    }
}

fn stageMhsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    const eff_max_blob = security.resolveMaxBlobBytes(opts.max_blob_bytes) catch |err| return mapSecurityLimitError(err, false);
    const eff_max_decoded = security.resolveMaxDecodedBytes(opts.max_decoded_bytes) catch |err| return mapSecurityLimitError(err, true);
    if (verified.bytes.len > eff_max_blob) {
        if (opts.ceiling_error) |ce| {
            ce.* = .{
                .kind = .blob,
                .required_bytes = verified.bytes.len,
                .limit_bytes = eff_max_blob,
                .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
            };
        }
        return error.BlobSizeLimitExceeded;
    }
    // Fail closed on mismatched architecture or non-zero offset BEFORE running `mk_mhsp_decode`.
    if (geo.arch != .hybrid_mhsp) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    var page: mk.mk_mhsp_page_t = undefined;
    var required_decoded: u64 = 0;
    const st = mk_mhsp_decode_with_limits(
        verified.bytes.ptr,
        verified.bytes.len,
        eff_max_blob,
        eff_max_decoded,
        &page,
        &required_decoded,
    );
    if (st != mk.MK_OK) {
        if (st == mk.MK_ERR_SIZE_LIMIT and required_decoded > eff_max_decoded) {
            if (opts.ceiling_error) |ce| {
                ce.* = .{
                    .kind = .decoded,
                    .required_bytes = required_decoded,
                    .limit_bytes = eff_max_decoded,
                    .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
                };
            }
            return error.DecodedSizeLimitExceeded;
        }
        return mapCStatus(st);
    }
    defer mk.mk_mhsp_page_free(&page);

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    // `spec/SECURITY.md` §2.3: verify internal provenance `SHA256(le32(tok_hist[0..n_pos])) == envelope.prefix_token_sha256`.
    if (page.tok_hist_len > 0) {
        if (page.tok_hist == null or page.tok_hist_len != page.envelope.n_pos) return error.GeometryMismatch;
        var pctx = std.crypto.hash.sha2.Sha256.init(.{});
        for (0..page.tok_hist_len) |ti| {
            var le4: [4]u8 = undefined;
            std.mem.writeInt(u32, &le4, @bitCast(page.tok_hist[ti]), .little);
            pctx.update(&le4);
        }
        var actual_prefix_sha: [32]u8 = undefined;
        pctx.final(&actual_prefix_sha);
        if (mk.mk_ct_eq(&actual_prefix_sha, &page.envelope.prefix_token_sha256, 32) == 0) {
            return error.HybridFingerprintMismatch;
        }
    }

    const h = page.header;
    if (geo.num_hidden_layers > 0 and h.n_layers != geo.num_hidden_layers) return error.GeometryMismatch;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.gdn_nk > 0 and h.gdn_nk != geo.gdn_nk) return error.GeometryMismatch;
    if (geo.gdn_nv > 0 and h.gdn_nv != geo.gdn_nv) return error.GeometryMismatch;
    if (geo.gdn_dk > 0 and h.gdn_dk != geo.gdn_dk) return error.GeometryMismatch;
    if (geo.gdn_dv > 0 and h.gdn_dv != geo.gdn_dv) return error.GeometryMismatch;
    if (geo.gdn_dconv > 0 and h.gdn_dconv != geo.gdn_dconv) return error.GeometryMismatch;
    if (geo.hc > 0 and h.hc != geo.hc) return error.GeometryMismatch;
    if (geo.idx_hd > 0 and h.idx_hd != geo.idx_hd) return error.GeometryMismatch;
    if (geo.idx_kpool > 0 and h.idx_kpool != geo.idx_kpool) return error.GeometryMismatch;
    if (geo.ple_conv_k > 0 and h.ple_conv_k != geo.ple_conv_k) return error.GeometryMismatch;
    if (geo.ple_ngram > 0 and h.ple_ngram != geo.ple_ngram) return error.GeometryMismatch;
    if (geo.ple_conv_k > 0 and geo.ple_index != h.ple_index) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

    var kv_list: std.ArrayList(StagedKvLayer) = .empty;
    errdefer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    var idx_list: std.ArrayList(StagedQsaIndexer) = .empty;
    errdefer {
        for (idx_list.items) |*q| q.deinit(allocator);
        idx_list.deinit(allocator);
    }
    var rec_list: std.ArrayList(StagedRecurrentLayer) = .empty;
    errdefer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }

    const gdn_c: u32 = 2 * h.gdn_nk * h.gdn_dk + h.gdn_nv * h.gdn_dv;
    const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, h.n_kv_heads) * @as(usize, h.head_dim);

    // Pre-sum full-page expanded FP32 + tok_hist bytes before allocating any MHSP layer buffers.
    var mhsp_expanded_bytes: u64 = 0;
    mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, page.ple_conv_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
    mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, page.tok_hist_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
    mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, page.last_h_nextn_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
    for (0..page.n_layer_rows) |i| {
        const layer = page.layers[i];
        const row = layer.row;
        if ((row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
            const kv_b = std.math.mul(u64, kv_elems, 8) catch return error.DecodeFailed;
            mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, kv_b) catch return error.DecodeFailed;
        }
        if ((row.presence & mk.MK_MHSP_PRESENCE_INDEXER) != 0) {
            mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, layer.indexer_ring_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
            mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, layer.indexer_pooled_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
        }
        if ((row.presence & mk.MK_MHSP_PRESENCE_CONV) != 0) {
            mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, layer.gdn_conv_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
        }
        if ((row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0) {
            mhsp_expanded_bytes = std.math.add(u64, mhsp_expanded_bytes, std.math.mul(u64, layer.gdn_state_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
        }
    }
    if (mhsp_expanded_bytes > eff_max_decoded) {
        if (opts.ceiling_error) |ce| {
            ce.* = .{
                .kind = .decoded,
                .required_bytes = mhsp_expanded_bytes,
                .limit_bytes = eff_max_decoded,
                .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
            };
        }
        return error.DecodedSizeLimitExceeded;
    }

    const HybridKvJob = struct {
        k_bytes: [*c]const u8,
        v_bytes: [*c]const u8,
        kv_bytes_len: usize,
        kv_slot_idx: usize,
    };
    var kv_jobs: std.ArrayList(HybridKvJob) = .empty;
    defer kv_jobs.deinit(allocator);

    const HybridRecJob = struct {
        conv_ptr: [*c]const f32,
        conv_len: usize,
        state_ptr: [*c]const f32,
        state_len: usize,
        rec_slot_idx: usize,
    };
    var rec_jobs: std.ArrayList(HybridRecJob) = .empty;
    defer rec_jobs.deinit(allocator);
    var total_rec_elems: usize = 0;

    for (0..page.n_layer_rows) |i| {
        const layer = page.layers[i];
        const row = layer.row;
        if (geo.num_hidden_layers > 0 and row.layer_id >= geo.num_hidden_layers) return error.GeometryMismatch;
        if (row.layer_id < geo.layers.len) {
            const expected_kind = geo.layers[row.layer_id].kind;
            if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA and expected_kind != .full) return error.GeometryMismatch;
            if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_GDN and expected_kind != .gdn) return error.GeometryMismatch;
        }
        if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA) {
            if (page.envelope.n_pos > 0 and (row.presence & mk.MK_MHSP_PRESENCE_KV) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                const k_bhtd_bf16 = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
                errdefer allocator.free(k_bhtd_bf16);
                const v_bhtd_bf16 = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
                errdefer allocator.free(v_bhtd_bf16);
                const slot_idx = kv_list.items.len;
                kv_list.append(allocator, .{
                    .layer_id = row.layer_id,
                    .is_global = true,
                    .n_kv_heads = h.n_kv_heads,
                    .n_tokens = page.envelope.n_pos,
                    .head_dim = h.head_dim,
                    .k_bhtd_bf16 = k_bhtd_bf16,
                    .v_bhtd_bf16 = v_bhtd_bf16,
                }) catch return error.OutOfMemory;
                kv_jobs.append(allocator, .{
                    .k_bytes = layer.k_bytes,
                    .v_bytes = layer.v_bytes,
                    .kv_bytes_len = layer.kv_bytes_len,
                    .kv_slot_idx = slot_idx,
                }) catch return error.OutOfMemory;
            }
            if (page.envelope.n_pos > 0 and h.idx_hd > 0 and (row.presence & mk.MK_MHSP_PRESENCE_INDEXER) == 0) {
                return error.GeometryMismatch;
            }
            if ((row.presence & mk.MK_MHSP_PRESENCE_INDEXER) != 0) {
                if (geo.idx_kpool > 0 and row.pool_stride != geo.idx_kpool) return error.GeometryMismatch;
                const ring = try dupeFiniteF32(allocator, layer.indexer_ring, layer.indexer_ring_len);
                errdefer allocator.free(ring);
                const pooled = try dupeFiniteF32(allocator, layer.indexer_pooled_keys, layer.indexer_pooled_len);
                errdefer allocator.free(pooled);
                idx_list.append(allocator, .{
                    .layer_id = row.layer_id,
                    .idx_hd = h.idx_hd,
                    .pool_stride = row.pool_stride,
                    .n_pool = row.n_pool,
                    .ring_f32 = ring,
                    .pooled_f32 = pooled,
                }) catch return error.OutOfMemory;
            }
        } else if (row.layer_type == mk.MK_MHSP_LAYER_TYPE_GDN) {
            if (page.envelope.n_pos > 0 and ((row.presence & mk.MK_MHSP_PRESENCE_CONV) == 0 or (row.presence & mk.MK_MHSP_PRESENCE_GDN) == 0)) {
                return error.GeometryMismatch;
            }
            const has_conv = (row.presence & mk.MK_MHSP_PRESENCE_CONV) != 0 and layer.gdn_conv_len > 0 and layer.gdn_conv_state != null;
            const has_gdn = (row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0 and layer.gdn_state_len > 0 and layer.gdn_state != null;
            const conv: []f32 = if (has_conv) (allocator.alloc(f32, layer.gdn_conv_len) catch return error.OutOfMemory) else &.{};
            errdefer if (conv.len > 0) allocator.free(conv);
            const gdn: []f32 = if (has_gdn) (allocator.alloc(f32, layer.gdn_state_len) catch return error.OutOfMemory) else &.{};
            errdefer if (gdn.len > 0) allocator.free(gdn);
            const rec_idx = rec_list.items.len;
            rec_list.append(allocator, .{
                .layer_id = row.layer_id,
                .conv_rows = h.gdn_dconv -| 1,
                .conv_dim = gdn_c,
                .conv_f32 = conv,
                .state_d0 = h.gdn_nv,
                .state_d1 = h.gdn_dv,
                .state_d2 = h.gdn_dk,
                .state_f32 = gdn,
            }) catch return error.OutOfMemory;
            if (has_conv or has_gdn) {
                total_rec_elems +|= conv.len +| gdn.len;
                rec_jobs.append(allocator, .{
                    .conv_ptr = if (has_conv) layer.gdn_conv_state else null,
                    .conv_len = if (has_conv) layer.gdn_conv_len else 0,
                    .state_ptr = if (has_gdn) layer.gdn_state else null,
                    .state_len = if (has_gdn) layer.gdn_state_len else 0,
                    .rec_slot_idx = rec_idx,
                }) catch return error.OutOfMemory;
            }
        }
    }

    if (rec_jobs.items.len > 0) {
        const rec_errs = allocator.alloc(?HydrateError, rec_jobs.items.len) catch return error.OutOfMemory;
        defer allocator.free(rec_errs);
        @memset(rec_errs, null);
        var next_rec = std.atomic.Value(usize).init(0);
        const MhspRecCtx = struct {
            jobs: []const HybridRecJob,
            rec_layers: []StagedRecurrentLayer,
            errs: []?HydrateError,
            next_job: *std.atomic.Value(usize),
        };
        const mhspRecWorker = struct {
            fn run(ctx: *const MhspRecCtx, _: usize) void {
                while (true) {
                    const ji = ctx.next_job.fetchAdd(1, .monotonic);
                    if (ji >= ctx.jobs.len) break;
                    const job = ctx.jobs[ji];
                    const dst = &ctx.rec_layers[job.rec_slot_idx];
                    if (job.conv_len > 0) {
                        copyFiniteF32Into(job.conv_ptr, job.conv_len, dst.conv_f32) catch |err| {
                            ctx.errs[ji] = err;
                            continue;
                        };
                    }
                    if (job.state_len > 0) {
                        copyFiniteF32Into(job.state_ptr, job.state_len, dst.state_f32) catch |err| {
                            ctx.errs[ji] = err;
                        };
                    }
                }
            }
        }.run;
        const rec_ctx: MhspRecCtx = .{
            .jobs = rec_jobs.items,
            .rec_layers = rec_list.items,
            .errs = rec_errs,
            .next_job = &next_rec,
        };
        runParallelLayerJobs(rec_jobs.items.len, total_rec_elems, MAX_PARALLEL_STAGE_WORKERS, &rec_ctx, mhspRecWorker);
        for (rec_errs) |err_opt| {
            if (err_opt) |err| return err;
        }
    }

    if (kv_jobs.items.len > 0) {
        const kv_errs = allocator.alloc(?HydrateError, kv_jobs.items.len) catch return error.OutOfMemory;
        defer allocator.free(kv_errs);
        @memset(kv_errs, null);
        var next_job = std.atomic.Value(usize).init(0);
        const MhspKvCtx = struct {
            jobs: []const HybridKvJob,
            kv_layers: []StagedKvLayer,
            errs: []?HydrateError,
            kv_type: u8,
            n_pos: usize,
            n_kv_heads: usize,
            head_dim: usize,
            next_job: *std.atomic.Value(usize),
        };
        const mhspKvWorker = struct {
            fn run(ctx: *const MhspKvCtx, _: usize) void {
                while (true) {
                    const ji = ctx.next_job.fetchAdd(1, .monotonic);
                    if (ji >= ctx.jobs.len) break;
                    const job = ctx.jobs[ji];
                    const dst = &ctx.kv_layers[job.kv_slot_idx];
                    if (stageHybridKvTensorToBhtdBf16(job.k_bytes, job.kv_bytes_len, ctx.kv_type, ctx.n_pos, ctx.n_kv_heads, ctx.head_dim, dst.k_bhtd_bf16)) |_| {} else |err| {
                        ctx.errs[ji] = err;
                        continue;
                    }
                    if (stageHybridKvTensorToBhtdBf16(job.v_bytes, job.kv_bytes_len, ctx.kv_type, ctx.n_pos, ctx.n_kv_heads, ctx.head_dim, dst.v_bhtd_bf16)) |_| {} else |err| {
                        ctx.errs[ji] = err;
                    }
                }
            }
        }.run;
        const mhsp_ctx: MhspKvCtx = .{
            .jobs = kv_jobs.items,
            .kv_layers = kv_list.items,
            .errs = kv_errs,
            .kv_type = h.kv_type,
            .n_pos = page.envelope.n_pos,
            .n_kv_heads = h.n_kv_heads,
            .head_dim = h.head_dim,
            .next_job = &next_job,
        };
        runParallelLayerJobs(kv_jobs.items.len, kv_jobs.items.len *| kv_elems, MAX_PARALLEL_STAGE_WORKERS, &mhsp_ctx, mhspKvWorker);
        for (kv_errs) |err_opt| {
            if (err_opt) |err| return err;
        }
    }

    const ple_conv = try dupeFiniteF32(allocator, page.ple_conv, page.ple_conv_len);
    errdefer if (ple_conv.len > 0) allocator.free(ple_conv);
    const nextn = try dupeFiniteF32(allocator, page.last_h_nextn, page.last_h_nextn_len);
    errdefer if (nextn.len > 0) allocator.free(nextn);
    const tok_hist: []i32 = if (page.tok_hist_len > 0) blk: {
        const buf = allocator.alloc(i32, page.tok_hist_len) catch return error.OutOfMemory;
        @memcpy(buf, page.tok_hist[0..page.tok_hist_len]);
        break :blk buf;
    } else &.{};
    errdefer if (tok_hist.len > 0) allocator.free(tok_hist);

    return .{
        .allocator = allocator,
        .format = .mhsp,
        .version = page.envelope.version,
        .n_tokens = page.envelope.n_pos,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .sparse_swa_compacted = false,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .kv_layers = kv_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .qsa_indexers = idx_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .recurrent_layers = rec_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .ple_layer_id = h.ple_index,
        .ple_conv_rows = (h.ple_conv_k -| 1) * h.ple_ngram,
        .ple_conv_dim = h.hc * h.hidden,
        .has_ple_conv = ple_conv.len > 0,
        .ple_conv_f32 = ple_conv,
        .tok_hist = tok_hist,
        .last_h_nextn_f32 = nextn,
        .has_mtp_layer = h.has_mtp != 0,
    };
}

fn stageChsp(
    allocator: std.mem.Allocator,
    verified: *const security.VerifiedPage,
    geo: *const ModelGeometry,
    opts: StageOptions,
    salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
) HydrateError!StagedHydration {
    const eff_max_blob = security.resolveMaxBlobBytes(opts.max_blob_bytes) catch |err| return mapSecurityLimitError(err, false);
    const eff_max_decoded = security.resolveMaxDecodedBytes(opts.max_decoded_bytes) catch |err| return mapSecurityLimitError(err, true);
    if (verified.bytes.len > eff_max_blob) {
        if (opts.ceiling_error) |ce| {
            ce.* = .{
                .kind = .blob,
                .required_bytes = verified.bytes.len,
                .limit_bytes = eff_max_blob,
                .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
            };
        }
        return error.BlobSizeLimitExceeded;
    }
    // Fail closed on mismatched architecture or non-zero offset BEFORE running `mk_chsp_decode`.
    if (geo.arch != .nemotron_h_cascade) return error.UnsupportedArchitecture;
    if (opts.pos_offset != 0 or verified.captured_token_origin != 0) return error.UnsupportedPosOffset;

    var page: mk.mk_chsp_page_t = undefined;
    var required_decoded: u64 = 0;
    const st = mk_chsp_decode_with_limits(
        verified.bytes.ptr,
        verified.bytes.len,
        eff_max_blob,
        eff_max_decoded,
        &page,
        &required_decoded,
    );
    if (st != mk.MK_OK) {
        if (st == mk.MK_ERR_SIZE_LIMIT and required_decoded > eff_max_decoded) {
            if (opts.ceiling_error) |ce| {
                ce.* = .{
                    .kind = .decoded,
                    .required_bytes = required_decoded,
                    .limit_bytes = eff_max_decoded,
                    .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
                };
            }
            return error.DecodedSizeLimitExceeded;
        }
        return mapCStatus(st);
    }
    defer mk.mk_chsp_page_free(&page);

    try verifyHybridEnvelopeFingerprints(&page.envelope, opts);

    const h = page.header;
    if (geo.hidden_size > 0 and h.hidden != geo.hidden_size) return error.GeometryMismatch;
    if (geo.n_kv_heads > 0 and h.n_kv_heads != geo.n_kv_heads) return error.GeometryMismatch;
    if (geo.head_dim > 0 and h.head_dim != geo.head_dim) return error.GeometryMismatch;
    if (geo.ssm_conv_kernel > 0 and h.ssm_conv_kernel != geo.ssm_conv_kernel) return error.GeometryMismatch;
    if (geo.ssm_inner_size > 0 and h.ssm_inner_size != geo.ssm_inner_size) return error.GeometryMismatch;
    if (geo.ssm_n_groups > 0 and h.ssm_n_groups != geo.ssm_n_groups) return error.GeometryMismatch;
    if (geo.ssm_state_size > 0 and h.ssm_state_size != geo.ssm_state_size) return error.GeometryMismatch;
    if (geo.ssm_n_heads > 0 and h.ssm_n_heads != geo.ssm_n_heads) return error.GeometryMismatch;
    if (geo.ssm_head_dim > 0 and h.ssm_head_dim != geo.ssm_head_dim) return error.GeometryMismatch;
    if (geo.max_context > 0 and page.envelope.n_pos >= geo.max_context) return error.ContextOverflow;

    var mamba_ids: std.ArrayList(u32) = .empty;
    defer mamba_ids.deinit(allocator);
    var attn_ids: std.ArrayList(u32) = .empty;
    defer attn_ids.deinit(allocator);

    if (geo.layers.len > 0) {
        for (geo.layers, 0..) |lspec, li| {
            switch (lspec.kind) {
                .mamba2 => mamba_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory,
                .full => attn_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory,
                else => {},
            }
        }
    } else if (h.layer_pattern != null and h.layer_pattern_len > 0) {
        const pat = h.layer_pattern[0..h.layer_pattern_len];
        for (pat, 0..) |ch, li| {
            if (ch == 'M') {
                mamba_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory;
            } else if (ch == 'A' or ch == '*') {
                attn_ids.append(allocator, @intCast(li)) catch return error.OutOfMemory;
            }
        }
    } else {
        for (0..page.n_mamba_layers) |i| mamba_ids.append(allocator, @intCast(i)) catch return error.OutOfMemory;
        for (0..page.n_attn_layers) |i| attn_ids.append(allocator, @intCast(page.n_mamba_layers + i)) catch return error.OutOfMemory;
    }

    if (mamba_ids.items.len != page.n_mamba_layers or attn_ids.items.len != page.n_attn_layers) {
        return error.GeometryMismatch;
    }

    // Pre-sum full-page expanded FP32 bytes before allocating any CHSP layer buffers.
    var chsp_expanded_bytes: u64 = std.math.mul(u64, page.last_hidden_len, 4) catch return error.DecodeFailed;
    for (0..page.n_mamba_layers) |i| {
        const ml = page.mamba_layers[i];
        chsp_expanded_bytes = std.math.add(u64, chsp_expanded_bytes, std.math.mul(u64, ml.conv_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
        chsp_expanded_bytes = std.math.add(u64, chsp_expanded_bytes, std.math.mul(u64, ml.ssm_len, 4) catch return error.DecodeFailed) catch return error.DecodeFailed;
    }
    const chsp_kv_elems = std.math.mul(u64, page.envelope.n_pos, std.math.mul(u64, h.n_kv_heads, h.head_dim) catch return error.DecodeFailed) catch return error.DecodeFailed;
    const chsp_kv_layer_bytes = std.math.mul(u64, chsp_kv_elems, 8) catch return error.DecodeFailed;
    const chsp_all_kv_bytes = std.math.mul(u64, chsp_kv_layer_bytes, page.n_attn_layers) catch return error.DecodeFailed;
    chsp_expanded_bytes = std.math.add(u64, chsp_expanded_bytes, chsp_all_kv_bytes) catch return error.DecodeFailed;
    if (chsp_expanded_bytes > eff_max_decoded) {
        if (opts.ceiling_error) |ce| {
            ce.* = .{
                .kind = .decoded,
                .required_bytes = chsp_expanded_bytes,
                .limit_bytes = eff_max_decoded,
                .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
            };
        }
        return error.DecodedSizeLimitExceeded;
    }

    var rec_list: std.ArrayList(StagedRecurrentLayer) = .empty;
    errdefer {
        for (rec_list.items) |*r| r.deinit(allocator);
        rec_list.deinit(allocator);
    }
    const conv_dim: u32 = h.ssm_inner_size + 2 * h.ssm_n_groups * h.ssm_state_size;
    const conv_rows: u32 = h.ssm_conv_kernel -| 1;

    var total_mamba_elems: usize = 0;
    for (0..page.n_mamba_layers) |i| {
        const ml = page.mamba_layers[i];
        const conv: []f32 = if (ml.conv_len > 0 and ml.conv_state != null)
            (allocator.alloc(f32, ml.conv_len) catch return error.OutOfMemory)
        else
            &.{};
        errdefer if (conv.len > 0) allocator.free(conv);
        const ssm: []f32 = if (ml.ssm_len > 0 and ml.ssm_state != null)
            (allocator.alloc(f32, ml.ssm_len) catch return error.OutOfMemory)
        else
            &.{};
        errdefer if (ssm.len > 0) allocator.free(ssm);
        total_mamba_elems +|= conv.len +| ssm.len;
        rec_list.append(allocator, .{
            .layer_id = mamba_ids.items[i],
            .conv_rows = conv_rows,
            .conv_dim = conv_dim,
            .conv_f32 = conv,
            .state_d0 = h.ssm_n_heads,
            .state_d1 = h.ssm_head_dim,
            .state_d2 = h.ssm_state_size,
            .state_f32 = ssm,
        }) catch return error.OutOfMemory;
    }
    if (page.n_mamba_layers > 0) {
        const rec_errs = allocator.alloc(?HydrateError, page.n_mamba_layers) catch return error.OutOfMemory;
        defer allocator.free(rec_errs);
        @memset(rec_errs, null);
        var next_rec = std.atomic.Value(usize).init(0);
        const ChspRecCtx = struct {
            mamba_layers: [*c]const mk.mk_chsp_mamba_layer_t,
            n_mamba: usize,
            rec_layers: []StagedRecurrentLayer,
            errs: []?HydrateError,
            next_job: *std.atomic.Value(usize),
        };
        const chspRecWorker = struct {
            fn run(ctx: *const ChspRecCtx, _: usize) void {
                while (true) {
                    const i = ctx.next_job.fetchAdd(1, .monotonic);
                    if (i >= ctx.n_mamba) break;
                    const ml = ctx.mamba_layers[i];
                    const dst = &ctx.rec_layers[i];
                    if (dst.conv_f32.len > 0) {
                        copyFiniteF32Into(ml.conv_state, ml.conv_len, dst.conv_f32) catch |err| {
                            ctx.errs[i] = err;
                            continue;
                        };
                    }
                    if (dst.state_f32.len > 0) {
                        copyFiniteF32Into(ml.ssm_state, ml.ssm_len, dst.state_f32) catch |err| {
                            ctx.errs[i] = err;
                        };
                    }
                }
            }
        }.run;
        const chsp_rec_ctx: ChspRecCtx = .{
            .mamba_layers = page.mamba_layers,
            .n_mamba = page.n_mamba_layers,
            .rec_layers = rec_list.items,
            .errs = rec_errs,
            .next_job = &next_rec,
        };
        runParallelLayerJobs(page.n_mamba_layers, total_mamba_elems, MAX_PARALLEL_STAGE_WORKERS, &chsp_rec_ctx, chspRecWorker);
        for (rec_errs) |err_opt| {
            if (err_opt) |err| return err;
        }
    }

    var kv_list: std.ArrayList(StagedKvLayer) = .empty;
    errdefer {
        for (kv_list.items) |*l| l.deinit(allocator);
        kv_list.deinit(allocator);
    }
    const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, h.n_kv_heads) * @as(usize, h.head_dim);
    for (0..page.n_attn_layers) |i| {
        const k_bhtd_bf16 = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
        errdefer allocator.free(k_bhtd_bf16);
        const v_bhtd_bf16 = allocator.alloc(u16, kv_elems) catch return error.OutOfMemory;
        errdefer allocator.free(v_bhtd_bf16);
        kv_list.append(allocator, .{
            .layer_id = attn_ids.items[i],
            .is_global = true,
            .n_kv_heads = h.n_kv_heads,
            .n_tokens = page.envelope.n_pos,
            .head_dim = h.head_dim,
            .k_bhtd_bf16 = k_bhtd_bf16,
            .v_bhtd_bf16 = v_bhtd_bf16,
        }) catch return error.OutOfMemory;
    }
    if (page.n_attn_layers > 0) {
        const kv_errs = allocator.alloc(?HydrateError, page.n_attn_layers) catch return error.OutOfMemory;
        defer allocator.free(kv_errs);
        @memset(kv_errs, null);
        var next_kv = std.atomic.Value(usize).init(0);
        const ChspKvCtx = struct {
            attn_layers: [*c]const mk.mk_chsp_attn_layer_t,
            n_attn: usize,
            kv_layers: []StagedKvLayer,
            errs: []?HydrateError,
            kv_type: u8,
            n_pos: usize,
            n_kv_heads: usize,
            head_dim: usize,
            next_job: *std.atomic.Value(usize),
        };
        const chspKvWorker = struct {
            fn run(ctx: *const ChspKvCtx, _: usize) void {
                while (true) {
                    const i = ctx.next_job.fetchAdd(1, .monotonic);
                    if (i >= ctx.n_attn) break;
                    const al = ctx.attn_layers[i];
                    if (stageHybridKvTensorToBhtdBf16(al.k_bytes, al.kv_bytes_len, ctx.kv_type, ctx.n_pos, ctx.n_kv_heads, ctx.head_dim, ctx.kv_layers[i].k_bhtd_bf16)) |_| {} else |err| {
                        ctx.errs[i] = err;
                        continue;
                    }
                    if (stageHybridKvTensorToBhtdBf16(al.v_bytes, al.kv_bytes_len, ctx.kv_type, ctx.n_pos, ctx.n_kv_heads, ctx.head_dim, ctx.kv_layers[i].v_bhtd_bf16)) |_| {} else |err| {
                        ctx.errs[i] = err;
                    }
                }
            }
        }.run;
        const chsp_kv_ctx: ChspKvCtx = .{
            .attn_layers = page.attn_layers,
            .n_attn = page.n_attn_layers,
            .kv_layers = kv_list.items,
            .errs = kv_errs,
            .kv_type = h.kv_type,
            .n_pos = page.envelope.n_pos,
            .n_kv_heads = h.n_kv_heads,
            .head_dim = h.head_dim,
            .next_job = &next_kv,
        };
        runParallelLayerJobs(page.n_attn_layers, page.n_attn_layers *| kv_elems, MAX_PARALLEL_STAGE_WORKERS, &chsp_kv_ctx, chspKvWorker);
        for (kv_errs) |err_opt| {
            if (err_opt) |err| return err;
        }
    }

    const last_hidden = try dupeFiniteF32(allocator, page.last_hidden, page.last_hidden_len);
    errdefer if (last_hidden.len > 0) allocator.free(last_hidden);

    return .{
        .allocator = allocator,
        .format = .chsp,
        .version = page.envelope.version,
        .n_tokens = page.envelope.n_pos,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .sparse_swa_compacted = false,
        .page_crc32 = verified.crc32,
        .page_sha256 = verified.sha256_hex,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .kv_layers = kv_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .recurrent_layers = rec_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .chsp_rope_dim = h.rope_dim,
        .last_hidden_f32 = last_hidden,
    };
}

fn copyFiniteF32Into(ptr: [*c]const f32, len: usize, dst: []f32) HydrateError!void {
    if (len == 0) return;
    if (ptr == null or dst.len != len) return error.GeometryMismatch;
    for (0..len) |i| {
        const v = ptr[i];
        if (!std.math.isFinite(v)) return error.NonFiniteValue;
        dst[i] = v;
    }
}

fn dupeFiniteF32(allocator: std.mem.Allocator, ptr: [*c]const f32, len: usize) HydrateError![]f32 {
    if (len == 0 or ptr == null) return &.{};
    const out = allocator.alloc(f32, len) catch return error.OutOfMemory;
    errdefer allocator.free(out);
    try copyFiniteF32Into(ptr, len, out);
    return out;
}

fn mapCStatus(st: mk.mk_status_t) HydrateError {
    return switch (st) {
        mk.MK_ERR_NON_FINITE => error.NonFiniteValue,
        mk.MK_ERR_ALLOC => error.OutOfMemory,
        mk.MK_ERR_UNSUPPORTED => error.UnsupportedArchitecture,
        mk.MK_ERR_BAD_HEADER => error.GeometryMismatch,
        else => error.DecodeFailed,
    };
}
