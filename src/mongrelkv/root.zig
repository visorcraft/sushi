//! MongrelKV SDK module for Sushi: fail-closed security (`spec/SECURITY.md`),
//! direct `mongrelkv.h` wire decoding + FP64 RoPE rebasing (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2),
//! pure HTTP request validation, and a portable CPU reference cache for hermetic hydration tests.

const std = @import("std");
pub const security = @import("security.zig");
pub const page = @import("page.zig");
pub const request = @import("request.zig");

pub const DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES: usize = 16;

pub const Policy = security.Policy;
pub const VerifiedPage = security.VerifiedPage;
pub const SecurityError = security.SecurityError;
pub const ModelBaseFingerprint = security.ModelBaseFingerprint;
pub const ByteCeilingKind = security.ByteCeilingKind;
pub const BlobCeilingSource = security.BlobCeilingSource;
pub const ByteCeilingExceeded = security.ByteCeilingExceeded;
pub const FileStatIdentity = security.FileStatIdentity;
pub const BundleStatIdentity = security.BundleStatIdentity;

pub const PageFormat = page.PageFormat;
pub const RopeStyle = page.RopeStyle;
pub const LayerSpec = page.LayerSpec;
pub const ArchFamily = page.ArchFamily;
pub const ModelGeometry = page.ModelGeometry;
pub const HydrateError = page.HydrateError;
pub const SlicePlan = page.SlicePlan;
pub const StagedHydration = page.StagedHydration;
pub const StageOptions = page.StageOptions;
pub const inspectMhspFullDecodedBytes = page.inspectMhspFullDecodedBytes;
pub const inspectChspFullDecodedBytes = page.inspectChspFullDecodedBytes;

pub const LaunchConfig = request.LaunchConfig;
pub const Rejection = request.Rejection;
pub const PreparedRequest = request.PreparedRequest;
pub const HydratedResidencyKey = request.HydratedResidencyKey;
pub const HydratedResidencyLease = request.HydratedResidencyLease;
pub const HydratedResidencyRegistry = request.HydratedResidencyRegistry;
pub const HydratedProbeTarget = request.HydratedProbeTarget;
pub const HydratedResidencyProbe = request.HydratedResidencyProbe;
pub const VerifiedPageSummary = request.VerifiedPageSummary;
pub const PageAdmissionCache = request.PageAdmissionCache;
pub const AdmissionCacheStats = request.AdmissionCacheStats;
pub const buildSaltedPrefixKey = request.buildSaltedPrefixKey;
pub const invalidateBaseFingerprintCache = request.invalidateBaseFingerprintCache;
pub const clearBaseFingerprintCache = request.clearBaseFingerprintCache;
pub const invalidateImmutableCache = request.invalidateImmutableCache;
pub const invalidatePathMetaCache = request.invalidatePathMetaCache;
pub const invalidatePathMetaForTenant = request.invalidatePathMetaForTenant;
pub const invalidatePathMetaForPath = request.invalidatePathMetaForPath;
pub const clearAdmissionCaches = request.clearAdmissionCaches;
pub const admissionCacheStats = request.admissionCacheStats;
pub const recordHydratedKey = request.recordHydratedKey;
pub const removeHydratedKey = request.removeHydratedKey;
pub const isHydratedKeyResident = request.isHydratedKeyResident;
pub const invalidateHydratedModel = request.invalidateHydratedModel;
pub const clearHydratedRegistry = request.clearHydratedRegistry;

pub const CpuLayerCache = struct {
    initialized: bool = false,
    offset: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    k_bhtd_bf16: std.ArrayList(u16) = .empty,
    v_bhtd_bf16: std.ArrayList(u16) = .empty,

    pub fn deinit(self: *CpuLayerCache, allocator: std.mem.Allocator) void {
        self.k_bhtd_bf16.deinit(allocator);
        self.v_bhtd_bf16.deinit(allocator);
    }

    pub fn appendBhtdBf16(
        self: *CpuLayerCache,
        allocator: std.mem.Allocator,
        n_kv_heads: u32,
        n_tokens: u32,
        head_dim: u32,
        k_new: []const u16,
        v_new: []const u16,
    ) !void {
        const elems = @as(usize, n_kv_heads) * @as(usize, n_tokens) * @as(usize, head_dim);
        if (k_new.len != elems or v_new.len != elems) return error.GeometryMismatch;
        if (!self.initialized) {
            self.n_kv_heads = n_kv_heads;
            self.head_dim = head_dim;
            try self.k_bhtd_bf16.appendSlice(allocator, k_new);
            try self.v_bhtd_bf16.appendSlice(allocator, v_new);
            self.offset = n_tokens;
            self.initialized = true;
            return;
        }
        if (self.n_kv_heads != n_kv_heads or self.head_dim != head_dim) return error.GeometryMismatch;
        const old_t: usize = self.offset;
        const new_t: usize = old_t + n_tokens;
        const h_count: usize = n_kv_heads;
        const hd: usize = head_dim;
        var k_merged = try std.ArrayList(u16).initCapacity(allocator, h_count * new_t * hd);
        errdefer k_merged.deinit(allocator);
        var v_merged = try std.ArrayList(u16).initCapacity(allocator, h_count * new_t * hd);
        errdefer v_merged.deinit(allocator);
        for (0..h_count) |h| {
            const old_off = h * old_t * hd;
            const add_off = h * @as(usize, n_tokens) * hd;
            k_merged.appendSliceAssumeCapacity(self.k_bhtd_bf16.items[old_off .. old_off + old_t * hd]);
            k_merged.appendSliceAssumeCapacity(k_new[add_off .. add_off + @as(usize, n_tokens) * hd]);
            v_merged.appendSliceAssumeCapacity(self.v_bhtd_bf16.items[old_off .. old_off + old_t * hd]);
            v_merged.appendSliceAssumeCapacity(v_new[add_off .. add_off + @as(usize, n_tokens) * hd]);
        }
        self.k_bhtd_bf16.deinit(allocator);
        self.v_bhtd_bf16.deinit(allocator);
        self.k_bhtd_bf16 = k_merged;
        self.v_bhtd_bf16 = v_merged;
        self.offset = @intCast(new_t);
    }

    pub fn truncate(self: *CpuLayerCache, new_offset: u32) void {
        if (!self.initialized or new_offset >= self.offset) return;
        if (new_offset == 0) {
            self.k_bhtd_bf16.clearRetainingCapacity();
            self.v_bhtd_bf16.clearRetainingCapacity();
            self.offset = 0;
            self.n_kv_heads = 0;
            self.head_dim = 0;
            self.initialized = false;
            return;
        }
        const old_t: usize = self.offset;
        const new_t: usize = new_offset;
        const nh: usize = self.n_kv_heads;
        const hd: usize = self.head_dim;
        for (0..nh) |h| {
            const old_off = h * old_t * hd;
            const dst_off = h * new_t * hd;
            const span = new_t * hd;
            if (dst_off != old_off) {
                std.mem.copyForwards(u16, self.k_bhtd_bf16.items[dst_off .. dst_off + span], self.k_bhtd_bf16.items[old_off .. old_off + span]);
                std.mem.copyForwards(u16, self.v_bhtd_bf16.items[dst_off .. dst_off + span], self.v_bhtd_bf16.items[old_off .. old_off + span]);
            }
        }
        self.k_bhtd_bf16.items.len = nh * new_t * hd;
        self.v_bhtd_bf16.items.len = nh * new_t * hd;
        self.offset = new_offset;
    }
};

fn sliceStagedBf16(
    allocator: std.mem.Allocator,
    l: *const page.StagedKvLayer,
    slice_start: u32,
    slice_len: u32,
) HydrateError!struct { k: []u16, v: []u16 } {
    if (slice_start > l.n_tokens or slice_len > l.n_tokens - slice_start) return error.GeometryMismatch;
    const nh: usize = l.n_kv_heads;
    const tot_t: usize = l.n_tokens;
    const sl_t: usize = slice_len;
    const hd: usize = l.head_dim;
    const k_out = allocator.alloc(u16, nh * sl_t * hd) catch return error.OutOfMemory;
    errdefer allocator.free(k_out);
    const v_out = allocator.alloc(u16, nh * sl_t * hd) catch return error.OutOfMemory;
    errdefer allocator.free(v_out);
    for (0..nh) |h| {
        const src_off = (h * tot_t + @as(usize, slice_start)) * hd;
        const dst_off = h * sl_t * hd;
        const span = sl_t * hd;
        @memcpy(k_out[dst_off .. dst_off + span], l.k_bhtd_bf16[src_off .. src_off + span]);
        @memcpy(v_out[dst_off .. dst_off + span], l.v_bhtd_bf16[src_off .. src_off + span]);
    }
    return .{ .k = k_out, .v = v_out };
}

pub const CpuSsmLayer = struct {
    initialized: bool = false,
    conv_f32: []f32 = &.{},
    state_f32: []f32 = &.{},
    qsa_ring_f32: []f32 = &.{},
    qsa_pooled_f32: []f32 = &.{},
    qsa_hist_rows: u32 = 0,
    ple_conv_f32: []f32 = &.{},
    ple_prev: [8]u32 = @splat(0),
    ple_prev_valid: bool = false,

    pub fn deinit(self: *CpuSsmLayer, allocator: std.mem.Allocator) void {
        if (self.conv_f32.len > 0) allocator.free(self.conv_f32);
        if (self.state_f32.len > 0) allocator.free(self.state_f32);
        if (self.qsa_ring_f32.len > 0) allocator.free(self.qsa_ring_f32);
        if (self.qsa_pooled_f32.len > 0) allocator.free(self.qsa_pooled_f32);
        if (self.ple_conv_f32.len > 0) allocator.free(self.ple_conv_f32);
        self.* = .{};
    }
};

/// Metal-free portable CPU mirror of Sushi's `KVCache` + `SSMCacheEntry` array used to verify
/// two-phase atomic hydration, sparse empty-SWA semantics, circular QSA linearization, and hybrid state injection.
pub const CpuReferenceCache = struct {
    allocator: std.mem.Allocator,
    step: u32 = 0,
    layers: []CpuLayerCache,
    ssm: []CpuSsmLayer,
    /// Optional fault-injection index for transactional rollback tests.
    fail_kv_layer_index: ?usize = null,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !CpuReferenceCache {
        const layers = try allocator.alloc(CpuLayerCache, num_layers);
        errdefer allocator.free(layers);
        for (layers) |*l| l.* = .{};
        const ssm = try allocator.alloc(CpuSsmLayer, num_layers);
        for (ssm) |*s| s.* = .{};
        return .{ .allocator = allocator, .step = 0, .layers = layers, .ssm = ssm };
    }

    pub fn deinit(self: *CpuReferenceCache) void {
        for (self.layers) |*l| l.deinit(self.allocator);
        for (self.ssm) |*s| s.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.ssm);
    }

    /// Two-phase atomic hydration with worker-side TOCTOU check and transactional rollback
    /// on any mid-loop KV layer failure.
    pub fn hydrateAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        pinned_sha256: []const u8,
        pinned_crc32: u32,
    ) HydrateError!void {
        if (staged.pos_offset != self.step) return error.GeometryMismatch;
        _ = try self.hydrateSliceAtomic(staged, pinned_sha256, pinned_crc32);
    }

    /// Two-phase atomic hydration supporting full injection, pure-GQA partial-overlap slice-injection
    /// (`pos_offset < self.step < pos_offset + n_tokens`, preserving exact RoPE `delta_pos`), and
    /// full-coverage no-op (`self.step >= pos_offset + n_tokens`), with transactional rollback on error.
    pub fn hydrateSliceAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        pinned_sha256: []const u8,
        pinned_crc32: u32,
    ) HydrateError!u32 {
        try staged.verifyStagedIntegrity(pinned_sha256, pinned_crc32);
        if (staged.metadata_only) return error.ToctouMismatch;
        const plan = try staged.slicePlan(self.step);
        switch (plan.kind) {
            .already_covered => return 0,
            .full => {
                if (plan.prefix_prefill_start != plan.prefix_prefill_end) return error.GeometryMismatch;
                return try self.commitRangeAtomic(staged, 0, staged.n_tokens, true);
            },
            .partial_slice => {
                return try self.commitRangeAtomic(staged, plan.kv_slice_start, plan.kv_slice_len, false);
            },
        }
    }

    fn commitRangeAtomic(
        self: *CpuReferenceCache,
        staged: *const StagedHydration,
        slice_start: u32,
        slice_len: u32,
        include_recurrent: bool,
    ) HydrateError!u32 {
        const expected_offset = self.step;
        for (staged.kv_layers) |l| {
            if (l.layer_id >= self.layers.len) return error.GeometryMismatch;
            if (self.layers[l.layer_id].offset != expected_offset) return error.GeometryMismatch;
        }
        if (include_recurrent) {
            for (staged.recurrent_layers) |r| {
                if (r.layer_id >= self.ssm.len) return error.GeometryMismatch;
            }
            for (staged.qsa_indexers) |q| {
                if (q.layer_id >= self.ssm.len) return error.GeometryMismatch;
            }
            if ((staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) and staged.ple_layer_id >= self.ssm.len) {
                return error.GeometryMismatch;
            }
        }

        // Phase 2: Transactional commit with rollback on any mid-loop KV failure.
        const prev_step = self.step;
        var written_kv: usize = 0;
        var committed = false;
        errdefer if (!committed) {
            for (0..written_kv) |wi| {
                self.layers[staged.kv_layers[wi].layer_id].truncate(expected_offset);
            }
            self.step = prev_step;
        };

        for (staged.kv_layers, 0..) |*l, i| {
            if (self.fail_kv_layer_index) |fi| {
                if (fi == i) return error.OutOfMemory;
            }
            if (slice_start == 0 and slice_len == l.n_tokens) {
                self.layers[l.layer_id].appendBhtdBf16(
                    self.allocator,
                    l.n_kv_heads,
                    l.n_tokens,
                    l.head_dim,
                    l.k_bhtd_bf16,
                    l.v_bhtd_bf16,
                ) catch return error.OutOfMemory;
            } else {
                const sub = try sliceStagedBf16(self.allocator, l, slice_start, slice_len);
                defer {
                    self.allocator.free(sub.k);
                    self.allocator.free(sub.v);
                }
                self.layers[l.layer_id].appendBhtdBf16(
                    self.allocator,
                    l.n_kv_heads,
                    slice_len,
                    l.head_dim,
                    sub.k,
                    sub.v,
                ) catch return error.OutOfMemory;
            }
            written_kv = i + 1;
        }
        if (include_recurrent) {
            for (staged.recurrent_layers) |r| {
                const dst = &self.ssm[r.layer_id];
                if (r.conv_f32.len > 0) {
                    const c = self.allocator.dupe(f32, r.conv_f32) catch return error.OutOfMemory;
                    if (dst.conv_f32.len > 0) self.allocator.free(dst.conv_f32);
                    dst.conv_f32 = c;
                }
                if (r.state_f32.len > 0) {
                    const st = self.allocator.dupe(f32, r.state_f32) catch return error.OutOfMemory;
                    if (dst.state_f32.len > 0) self.allocator.free(dst.state_f32);
                    dst.state_f32 = st;
                }
                dst.initialized = true;
            }
            for (staged.qsa_indexers) |q| {
                const dst = &self.ssm[q.layer_id];
                if (q.ring_f32.len > 0 and q.idx_hd > 0) {
                    const lin = try page.linearizeCircularQsaRing(self.allocator, q.ring_f32, q.idx_hd, staged.n_tokens, 32);
                    if (dst.qsa_ring_f32.len > 0) self.allocator.free(dst.qsa_ring_f32);
                    dst.qsa_ring_f32 = lin.data;
                    dst.qsa_hist_rows = staged.n_tokens;
                }
                if (q.pooled_f32.len > 0) {
                    const p = self.allocator.dupe(f32, q.pooled_f32) catch return error.OutOfMemory;
                    if (dst.qsa_pooled_f32.len > 0) self.allocator.free(dst.qsa_pooled_f32);
                    dst.qsa_pooled_f32 = p;
                }
                dst.initialized = true;
            }
            if (staged.ple_conv_f32.len > 0 or staged.tok_hist.len > 0) {
                const dst = &self.ssm[staged.ple_layer_id];
                if (staged.ple_conv_f32.len > 0) {
                    const p = self.allocator.dupe(f32, staged.ple_conv_f32) catch return error.OutOfMemory;
                    if (dst.ple_conv_f32.len > 0) self.allocator.free(dst.ple_conv_f32);
                    dst.ple_conv_f32 = p;
                }
                if (staged.tok_hist.len > 0) {
                    dst.ple_prev = page.extractPlePrevTail(staged.tok_hist, 3, 0);
                    dst.ple_prev_valid = true;
                }
                dst.initialized = true;
            }
        }
        self.step = expected_offset + slice_len;
        committed = true;
        return slice_len;
    }
};
