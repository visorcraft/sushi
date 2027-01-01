//! Pure HTTP request-body parser and fail-closed validator for MongrelKV requests
//! (`mongrel_kv_page`, `mongrel_kv_pos_offset`, `mongrel_kv_system_prompt_sha256`,
//! `mongrel_kv_base_fingerprint`, inline opt-in, and system-prompt provenance binding).
//! Metal-free so every server validation rule runs hermetically in `zig build mongrelkv-test`.

const std = @import("std");
const security = @import("security.zig");
const page_mod = @import("page.zig");

pub const LaunchConfig = struct {
    arena: std.heap.ArenaAllocator,
    allowed_dirs: []const []const u8 = &.{},
    hmac_key: ?[]u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    expected_base_fingerprint: ?[]const u8 = null,
    allow_inline_pages: bool = false,
    /// Opt-in immutable path cache (default false). When false, disk pages use the TOCTOU-safe
    /// stat-verified hydrated-first fast path (open/fstat fd checking dev/ino/size/mtime/ctime)
    /// falling back to confined disk read + SHA-256/CRC32 on stat change or hydrated miss.
    immutable_page_cache: bool = false,
    /// Opt-in escape hatch (default false) forcing a full confined disk re-read + SHA-256/CRC32
    /// re-hash on every hit. Also enabled via `MONGRELKV_STRICT_DISK_REVERIFY=1`.
    strict_disk_reverify: bool = false,
    /// Optional explicit wall-clock Unix epoch seconds for deterministic `[valid_from_ts, valid_to_ts]` tests.
    current_unix_ts: ?i64 = null,
    max_inline_bytes: ?usize = null,

    pub fn deinit(self: *LaunchConfig) void {
        if (self.hmac_key) |k| std.crypto.secureZero(u8, k);
        self.arena.deinit();
    }
};

fn envFlagTruthy(name: [*:0]const u8) bool {
    const ptr = std.c.getenv(name) orelse return false;
    const raw = std.mem.trim(u8, std.mem.span(ptr), " \t\r\n");
    return std.ascii.eqlIgnoreCase(raw, "1") or
        std.ascii.eqlIgnoreCase(raw, "true") or
        std.ascii.eqlIgnoreCase(raw, "yes") or
        std.ascii.eqlIgnoreCase(raw, "on");
}

pub fn effectiveStrictDiskReverify(launch_cfg: ?*const LaunchConfig) bool {
    if (launch_cfg) |lc| {
        if (lc.strict_disk_reverify) return true;
    }
    return envFlagTruthy("MONGRELKV_STRICT_DISK_REVERIFY");
}

/// Build a deterministic salted prefix-cache token sequence for a pure-GQA MongrelKV request:
/// `full_prompt[0..pos_offset] ++ [sentinel; n_tokens] ++ full_prompt[pos_offset..]`.
/// Paired with the slot's non-zero salted `KVQuantConfig.variant`, this enables warm prefix reuse
/// and partial-overlap slice-injection across independent queries with strict tenant/page isolation.
pub fn buildSaltedPrefixKey(
    allocator: std.mem.Allocator,
    full_prompt: []const u32,
    pos_offset: u32,
    n_tokens: u32,
    page_sha256: []const u8,
) ![]u32 {
    const off: usize = pos_offset;
    const nt: usize = n_tokens;
    if (off > full_prompt.len) return error.InvalidPosOffset;
    const total = try std.math.add(usize, full_prompt.len, nt);
    const out = try allocator.alloc(u32, total);
    const h = std.hash.Wyhash.hash(0x4d4b_5653_414c_5401, page_sha256);
    const sentinel: u32 = 0xF000_0000 | @as(u32, @truncate(h & 0x0FFF_FFFF));
    @memcpy(out[0..off], full_prompt[0..off]);
    @memset(out[off .. off + nt], sentinel);
    @memcpy(out[off + nt ..], full_prompt[off..]);
    return out;
}

const BaseFpEntry = struct {
    occupied: bool = false,
    dir_len: usize = 0,
    dir_buf: [512]u8 = undefined,
    state: enum { absent, valid, invalid } = .absent,
    fp: security.ModelBaseFingerprint = .{},
    last_used: u64 = 0,
};

var g_base_fp_mu: std.atomic.Mutex = .unlocked;
var g_base_fp_entries: [32]BaseFpEntry = @splat(.{});
var g_base_fp_clock: u64 = 0;
var g_base_fp_disk_reads: std.atomic.Value(u64) = .init(0);

fn lockBaseFp() void {
    while (!g_base_fp_mu.tryLock()) std.atomic.spinLoopHint();
}

pub fn getCachedBaseFingerprint(allocator: std.mem.Allocator, model_dir: []const u8) !?security.ModelBaseFingerprint {
    if (model_dir.len == 0) return null;
    if (model_dir.len > 512) {
        _ = g_base_fp_disk_reads.fetchAdd(1, .monotonic);
        return security.readBaseFingerprintFromDir(allocator, model_dir);
    }
    lockBaseFp();
    for (&g_base_fp_entries) |*e| {
        if (e.occupied and e.dir_len == model_dir.len and std.mem.eql(u8, e.dir_buf[0..e.dir_len], model_dir)) {
            g_base_fp_clock += 1;
            e.last_used = g_base_fp_clock;
            const st = e.state;
            const fp = e.fp;
            g_base_fp_mu.unlock();
            return switch (st) {
                .absent => null,
                .valid => fp,
                .invalid => error.InvalidBaseFingerprint,
            };
        }
    }
    g_base_fp_mu.unlock();

    _ = g_base_fp_disk_reads.fetchAdd(1, .monotonic);
    const probed = security.readBaseFingerprintFromDir(allocator, model_dir);

    lockBaseFp();
    defer g_base_fp_mu.unlock();
    var target: *BaseFpEntry = &g_base_fp_entries[0];
    var oldest: u64 = std.math.maxInt(u64);
    for (&g_base_fp_entries) |*e| {
        if (e.occupied and e.dir_len == model_dir.len and std.mem.eql(u8, e.dir_buf[0..e.dir_len], model_dir)) {
            target = e;
            break;
        }
        if (!e.occupied) {
            target = e;
            break;
        }
        if (e.last_used < oldest) {
            oldest = e.last_used;
            target = e;
        }
    }
    g_base_fp_clock += 1;
    target.occupied = true;
    target.dir_len = model_dir.len;
    @memcpy(target.dir_buf[0..model_dir.len], model_dir);
    target.last_used = g_base_fp_clock;
    if (probed) |opt_fp| {
        if (opt_fp) |fp| {
            target.state = .valid;
            target.fp = fp;
        } else {
            target.state = .absent;
            target.fp = .{};
        }
        return opt_fp;
    } else |err| {
        target.state = .invalid;
        target.fp = .{};
        return err;
    }
}

pub fn invalidateBaseFingerprintCache(model_dir: []const u8) void {
    if (model_dir.len == 0 or model_dir.len > 512) return;
    lockBaseFp();
    defer g_base_fp_mu.unlock();
    for (&g_base_fp_entries) |*e| {
        if (e.occupied and e.dir_len == model_dir.len and std.mem.eql(u8, e.dir_buf[0..e.dir_len], model_dir)) {
            e.occupied = false;
            e.dir_len = 0;
        }
    }
}

pub fn clearBaseFingerprintCache() void {
    lockBaseFp();
    defer g_base_fp_mu.unlock();
    for (&g_base_fp_entries) |*e| e.* = .{};
    g_base_fp_clock = 0;
}

pub fn baseFingerprintDiskReadCount() u64 {
    return g_base_fp_disk_reads.load(.monotonic);
}

pub const DEFAULT_ADMISSION_CACHE_MAX_ENTRIES: usize = 16;
pub const DEFAULT_ADMISSION_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_PATH_META_MAX_ENTRIES: usize = 1024;
pub const DEFAULT_PATH_META_MAX_BYTES: usize = 16 * 1024 * 1024;

pub const AdmissionCacheStats = struct {
    digest_hits: u64 = 0,
    immutable_hits: u64 = 0,
    stage_misses: u64 = 0,
    disk_reads: u64 = 0,
    stat_path_hits: u64 = 0,
    stat_path_misses: u64 = 0,
    stat_path_stale_evictions: u64 = 0,
    path_meta_entries: usize = 0,
};

pub const HydratedResidencyKey = page_mod.HydratedResidencyKey;
pub const HydratedResidencyLease = page_mod.HydratedResidencyLease;

pub const HydratedResidencyRegistry = struct {
    const capacity = 64;
    const Slot = struct {
        occupied: bool = false,
        pin_count: u32 = 0,
        generation: u64 = 0,
        key: HydratedResidencyKey = undefined,
    };

    mu: std.atomic.Mutex = .unlocked,
    next_generation: u64 = 1,
    slots: [capacity]Slot = @splat(.{}),

    fn lock(self: *HydratedResidencyRegistry) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }

    fn allocGenerationLocked(self: *HydratedResidencyRegistry) u64 {
        const g = self.next_generation;
        self.next_generation +%= 1;
        if (self.next_generation == 0) self.next_generation = 1;
        return g;
    }

    pub fn record(self: *HydratedResidencyRegistry, key: HydratedResidencyKey) void {
        self.lock();
        defer self.mu.unlock();
        var free_idx: ?usize = null;
        for (&self.slots, 0..) |*s, idx| {
            if (s.occupied) {
                if (s.key.eql(&key)) return;
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }
        if (free_idx) |fi| {
            self.slots[fi] = .{
                .occupied = true,
                .pin_count = 0,
                .generation = self.allocGenerationLocked(),
                .key = key,
            };
        }
    }

    pub fn remove(self: *HydratedResidencyRegistry, key: *const HydratedResidencyKey) void {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.occupied and s.key.eql(key)) {
                s.occupied = false;
                s.pin_count = 0;
                s.generation = 0;
                return;
            }
        }
    }

    /// Atomically remove `key` iff it has zero active in-flight leases.
    /// Returns true if removed (or already absent), false if currently pinned.
    pub fn tryRemoveIfUnpinned(self: *HydratedResidencyRegistry, key: *const HydratedResidencyKey) bool {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.occupied and s.key.eql(key)) {
                if (s.pin_count > 0) return false;
                s.occupied = false;
                s.pin_count = 0;
                s.generation = 0;
                return true;
            }
        }
        return true;
    }

    /// Atomically increment the pin count for `key` iff it is resident and pin count can grow.
    /// Returns the slot's monotonic non-zero generation token on success, or `null` on miss.
    pub fn tryPin(self: *HydratedResidencyRegistry, key: *const HydratedResidencyKey) ?u64 {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.occupied and s.key.eql(key)) {
                if (s.pin_count == std.math.maxInt(u32)) return null;
                s.pin_count += 1;
                return s.generation;
            }
        }
        return null;
    }

    pub fn releasePin(self: *HydratedResidencyRegistry, key: *const HydratedResidencyKey, generation: u64) void {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.occupied and s.key.eql(key) and s.generation == generation) {
                if (s.pin_count > 0) s.pin_count -= 1;
                return;
            }
        }
    }

    pub fn contains(self: *HydratedResidencyRegistry, key: *const HydratedResidencyKey) bool {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.occupied and s.key.eql(key)) return true;
        }
        return false;
    }

    pub fn invalidateModel(self: *HydratedResidencyRegistry, model_ptr: usize) void {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.occupied and s.key.model_ptr == model_ptr) {
                s.occupied = false;
                s.pin_count = 0;
                s.generation = 0;
            }
        }
    }

    pub fn clearAll(self: *HydratedResidencyRegistry) void {
        self.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            s.occupied = false;
            s.pin_count = 0;
            s.generation = 0;
        }
    }
};

var g_hydrated_registry: HydratedResidencyRegistry = .{};

pub fn recordHydratedKey(key: HydratedResidencyKey) void {
    g_hydrated_registry.record(key);
}

pub fn removeHydratedKey(key: *const HydratedResidencyKey) void {
    g_hydrated_registry.remove(key);
}

pub fn isHydratedKeyResident(key: *const HydratedResidencyKey) bool {
    return g_hydrated_registry.contains(key);
}

pub fn invalidateHydratedModel(model_ptr: usize) void {
    g_hydrated_registry.invalidateModel(model_ptr);
}

pub fn clearHydratedRegistry() void {
    g_hydrated_registry.clearAll();
}

pub const HydratedProbeTarget = struct {
    format: page_mod.PageFormat,
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    page_sha256: [64]u8,
    page_crc32: u32,
    pos_offset: u32,
    captured_token_origin: u32,
};

pub const HydratedResidencyProbe = struct {
    ctx: *const anyopaque,
    is_resident_fn: *const fn (ctx: *const anyopaque, target: *const HydratedProbeTarget) bool,
    acquire_lease_fn: ?*const fn (ctx: *const anyopaque, target: *const HydratedProbeTarget) ?HydratedResidencyLease = null,

    pub fn isResident(self: HydratedResidencyProbe, target: *const HydratedProbeTarget) bool {
        return self.is_resident_fn(self.ctx, target);
    }

    pub fn acquire(self: HydratedResidencyProbe, target: *const HydratedProbeTarget) ?HydratedResidencyLease {
        const af = self.acquire_lease_fn orelse return null;
        return af(self.ctx, target);
    }
};

pub const KvLayerMeta = struct {
    layer_id: u32,
    is_global: bool,
    n_kv_heads: u32,
    n_tokens: u32,
    head_dim: u32,
};

/// Lightweight verified page summary cached by `PageAdmissionCache.path_meta_lru`.
/// Never retains raw page blobs or host KV/SSM tensor buffers.
pub const VerifiedPageSummary = struct {
    allocator: std.mem.Allocator,
    format: page_mod.PageFormat,
    version: u16,
    n_tokens: u32,
    pos_offset: u32,
    captured_token_origin: u32,
    sparse_swa_compacted: bool,
    is_complete_pure_attention_mkkv: bool,
    has_manifest: bool,
    page_crc32: u32,
    page_sha256: [64]u8,
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
    cache_variant: u64,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    kv_layers: []KvLayerMeta = &.{},
    recurrent_layer_ids: []u32 = &.{},
    qsa_layer_ids: []u32 = &.{},
    ple_layer_id: u32 = 0,
    has_ple_conv: bool = false,
    tok_hist: []i32 = &.{},

    pub fn deinit(self: *VerifiedPageSummary) void {
        if (self.kv_layers.len > 0) self.allocator.free(self.kv_layers);
        if (self.recurrent_layer_ids.len > 0) self.allocator.free(self.recurrent_layer_ids);
        if (self.qsa_layer_ids.len > 0) self.allocator.free(self.qsa_layer_ids);
        if (self.tok_hist.len > 0) self.allocator.free(self.tok_hist);
        self.* = undefined;
    }

    pub fn estimatedBytes(self: *const VerifiedPageSummary) usize {
        return @sizeOf(VerifiedPageSummary) +|
            self.kv_layers.len * @sizeOf(KvLayerMeta) +|
            self.recurrent_layer_ids.len * @sizeOf(u32) +|
            self.qsa_layer_ids.len * @sizeOf(u32) +|
            self.tok_hist.len * @sizeOf(i32);
    }

    pub fn clone(self: *const VerifiedPageSummary, allocator: std.mem.Allocator) error{OutOfMemory}!VerifiedPageSummary {
        const kv: []KvLayerMeta = if (self.kv_layers.len > 0) try allocator.dupe(KvLayerMeta, self.kv_layers) else &.{};
        errdefer if (kv.len > 0) allocator.free(kv);
        const rec: []u32 = if (self.recurrent_layer_ids.len > 0) try allocator.dupe(u32, self.recurrent_layer_ids) else &.{};
        errdefer if (rec.len > 0) allocator.free(rec);
        const qsa: []u32 = if (self.qsa_layer_ids.len > 0) try allocator.dupe(u32, self.qsa_layer_ids) else &.{};
        errdefer if (qsa.len > 0) allocator.free(qsa);
        const th: []i32 = if (self.tok_hist.len > 0) try allocator.dupe(i32, self.tok_hist) else &.{};
        return .{
            .allocator = allocator,
            .format = self.format,
            .version = self.version,
            .n_tokens = self.n_tokens,
            .pos_offset = self.pos_offset,
            .captured_token_origin = self.captured_token_origin,
            .sparse_swa_compacted = self.sparse_swa_compacted,
            .is_complete_pure_attention_mkkv = self.is_complete_pure_attention_mkkv,
            .has_manifest = self.has_manifest,
            .page_crc32 = self.page_crc32,
            .page_sha256 = self.page_sha256,
            .isolation_salt = self.isolation_salt,
            .cache_variant = self.cache_variant,
            .system_prompt_sha256 = self.system_prompt_sha256,
            .vo_basis_sha256 = self.vo_basis_sha256,
            .is_oscar_rv_folded = self.is_oscar_rv_folded,
            .valid_from_ts = self.valid_from_ts,
            .valid_to_ts = self.valid_to_ts,
            .kv_layers = kv,
            .recurrent_layer_ids = rec,
            .qsa_layer_ids = qsa,
            .ple_layer_id = self.ple_layer_id,
            .has_ple_conv = self.has_ple_conv,
            .tok_hist = th,
        };
    }

    pub fn fromStagedAndVerified(
        allocator: std.mem.Allocator,
        staged: *const page_mod.StagedHydration,
        verified: *const security.VerifiedPage,
    ) error{OutOfMemory}!VerifiedPageSummary {
        const kv: []KvLayerMeta = if (staged.kv_layers.len > 0) try allocator.alloc(KvLayerMeta, staged.kv_layers.len) else &.{};
        errdefer if (kv.len > 0) allocator.free(kv);
        for (staged.kv_layers, 0..) |l, i| {
            kv[i] = .{
                .layer_id = l.layer_id,
                .is_global = l.is_global,
                .n_kv_heads = l.n_kv_heads,
                .n_tokens = l.n_tokens,
                .head_dim = l.head_dim,
            };
        }
        const rec: []u32 = if (staged.recurrent_layers.len > 0) try allocator.alloc(u32, staged.recurrent_layers.len) else &.{};
        errdefer if (rec.len > 0) allocator.free(rec);
        for (staged.recurrent_layers, 0..) |r, i| rec[i] = r.layer_id;

        const qsa: []u32 = if (staged.qsa_indexers.len > 0) try allocator.alloc(u32, staged.qsa_indexers.len) else &.{};
        errdefer if (qsa.len > 0) allocator.free(qsa);
        for (staged.qsa_indexers, 0..) |q, i| qsa[i] = q.layer_id;

        const th: []i32 = if (staged.tok_hist.len > 0) try allocator.dupe(i32, staged.tok_hist) else &.{};
        return .{
            .allocator = allocator,
            .format = staged.format,
            .version = staged.version,
            .n_tokens = staged.n_tokens,
            .pos_offset = staged.pos_offset,
            .captured_token_origin = staged.captured_token_origin,
            .sparse_swa_compacted = staged.sparse_swa_compacted,
            .is_complete_pure_attention_mkkv = staged.is_complete_pure_attention_mkkv,
            .has_manifest = verified.has_manifest,
            .page_crc32 = verified.crc32,
            .page_sha256 = verified.sha256_hex,
            .isolation_salt = staged.isolation_salt,
            .cache_variant = staged.cache_variant,
            .system_prompt_sha256 = verified.system_prompt_sha256,
            .vo_basis_sha256 = verified.vo_basis_sha256,
            .is_oscar_rv_folded = verified.is_oscar_rv_folded,
            .valid_from_ts = verified.valid_from_ts,
            .valid_to_ts = verified.valid_to_ts,
            .kv_layers = kv,
            .recurrent_layer_ids = rec,
            .qsa_layer_ids = qsa,
            .ple_layer_id = staged.ple_layer_id,
            .has_ple_conv = staged.has_ple_conv or staged.ple_conv_f32.len > 0,
            .tok_hist = th,
        };
    }

    pub fn toMetadataOnlyStaged(self: *const VerifiedPageSummary, allocator: std.mem.Allocator) error{OutOfMemory}!page_mod.StagedHydration {
        const kv: []page_mod.StagedKvLayer = if (self.kv_layers.len > 0) try allocator.alloc(page_mod.StagedKvLayer, self.kv_layers.len) else &.{};
        errdefer if (kv.len > 0) allocator.free(kv);
        for (self.kv_layers, 0..) |l, i| {
            kv[i] = .{
                .layer_id = l.layer_id,
                .is_global = l.is_global,
                .n_kv_heads = l.n_kv_heads,
                .n_tokens = l.n_tokens,
                .head_dim = l.head_dim,
            };
        }
        const rec: []page_mod.StagedRecurrentLayer = if (self.recurrent_layer_ids.len > 0) try allocator.alloc(page_mod.StagedRecurrentLayer, self.recurrent_layer_ids.len) else &.{};
        errdefer if (rec.len > 0) allocator.free(rec);
        for (self.recurrent_layer_ids, 0..) |lid, i| {
            rec[i] = .{
                .layer_id = lid,
                .conv_rows = 0,
                .conv_dim = 0,
                .conv_f32 = &.{},
                .state_d0 = 0,
                .state_d1 = 0,
                .state_d2 = 0,
                .state_f32 = &.{},
            };
        }
        const qsa: []page_mod.StagedQsaIndexer = if (self.qsa_layer_ids.len > 0) try allocator.alloc(page_mod.StagedQsaIndexer, self.qsa_layer_ids.len) else &.{};
        errdefer if (qsa.len > 0) allocator.free(qsa);
        for (self.qsa_layer_ids, 0..) |lid, i| {
            qsa[i] = .{
                .layer_id = lid,
                .idx_hd = 0,
                .pool_stride = 0,
                .n_pool = 0,
                .ring_f32 = &.{},
                .pooled_f32 = &.{},
            };
        }
        const th: []i32 = if (self.tok_hist.len > 0) try allocator.dupe(i32, self.tok_hist) else &.{};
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
            .metadata_only = true,
            .kv_layers = kv,
            .qsa_indexers = qsa,
            .recurrent_layers = rec,
            .ple_layer_id = self.ple_layer_id,
            .has_ple_conv = self.has_ple_conv,
            .tok_hist = th,
        };
    }

    pub fn toCachedProvenance(self: *const VerifiedPageSummary) CachedProvenance {
        return .{
            .has_manifest = self.has_manifest,
            .crc32 = self.page_crc32,
            .sha256_hex = self.page_sha256,
            .system_prompt_sha256 = self.system_prompt_sha256,
            .vo_basis_sha256 = self.vo_basis_sha256,
            .is_oscar_rv_folded = self.is_oscar_rv_folded,
            .captured_token_origin = self.captured_token_origin,
            .valid_from_ts = self.valid_from_ts,
            .valid_to_ts = self.valid_to_ts,
        };
    }
};

const PathMetaEntry = struct {
    tenant_id: []u8,
    page_path: []u8,
    policy_digest: [32]u8,
    geo_hash: u64,
    pos_offset: u32,
    bundle_id: security.BundleStatIdentity,
    summary: VerifiedPageSummary,
    bytes_used: usize,
};

const PathMetaLookup = union(enum) {
    hit: VerifiedPageSummary,
    stale_evicted,
    miss,
};

const CachedProvenance = struct {
    has_manifest: bool = false,
    crc32: u32 = 0,
    sha256_hex: [64]u8 = @splat(0),
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    captured_token_origin: u32 = 0,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
};

const DigestCacheKey = struct {
    page_sha256: [64]u8,
    page_crc32: u32,
    has_manifest_sha: bool,
    manifest_sha256: [64]u8,
    has_raw_sha: bool,
    raw_sha256: [64]u8,
    geo_hash: u64,
    pos_offset: u32,
    captured_token_origin: u32,
    max_decoded_bytes: usize,
    tenant_hash: u64,

    fn eql(a: *const DigestCacheKey, b: *const DigestCacheKey) bool {
        return a.page_crc32 == b.page_crc32 and
            a.has_manifest_sha == b.has_manifest_sha and
            a.has_raw_sha == b.has_raw_sha and
            a.geo_hash == b.geo_hash and
            a.pos_offset == b.pos_offset and
            a.captured_token_origin == b.captured_token_origin and
            a.max_decoded_bytes == b.max_decoded_bytes and
            a.tenant_hash == b.tenant_hash and
            std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
            (!a.has_manifest_sha or std.mem.eql(u8, &a.manifest_sha256, &b.manifest_sha256)) and
            (!a.has_raw_sha or std.mem.eql(u8, &a.raw_sha256, &b.raw_sha256));
    }
};

const DigestCacheEntry = struct {
    key: DigestCacheKey,
    tenant_id: []u8,
    staged: page_mod.StagedHydration,
    bytes: usize,
    last_used: u64,
};

const ImmutableCacheKey = struct {
    path_hash: u64,
    path_len: usize,
    policy_digest: [32]u8,
    geo_hash: u64,
    pos_offset: u32,
    tenant_hash: u64,
    generation: u64,

    fn eql(a: *const ImmutableCacheKey, b: *const ImmutableCacheKey) bool {
        return a.path_hash == b.path_hash and
            a.path_len == b.path_len and
            a.geo_hash == b.geo_hash and
            a.pos_offset == b.pos_offset and
            a.tenant_hash == b.tenant_hash and
            a.generation == b.generation and
            std.mem.eql(u8, &a.policy_digest, &b.policy_digest);
    }
};

const ImmutableCacheEntry = struct {
    key: ImmutableCacheKey,
    tenant_id: []u8,
    req_path: []u8,
    prov: CachedProvenance,
    staged: page_mod.StagedHydration,
    bytes: usize,
    last_used: u64,
};

pub const PageAdmissionCache = struct {
    mu: std.atomic.Mutex = .unlocked,
    path_meta_lru: std.ArrayList(PathMetaEntry) = .empty,
    path_meta_bytes: usize = 0,
    digest_entries: std.ArrayList(DigestCacheEntry) = .empty,
    digest_bytes: usize = 0,
    immutable_entries: std.ArrayList(ImmutableCacheEntry) = .empty,
    immutable_bytes: usize = 0,
    clock: u64 = 0,
    immutable_generation: u64 = 1,
    stats: AdmissionCacheStats = .{},

    fn lock(self: *PageAdmissionCache) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }

    fn lookupPathMetaStatVerified(
        self: *PageAdmissionCache,
        out_alloc: std.mem.Allocator,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        geo_hash: u64,
        pos_offset: u32,
        current_bundle_id: security.BundleStatIdentity,
    ) error{OutOfMemory}!PathMetaLookup {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items, 0..) |*e, idx| {
            if (e.geo_hash == geo_hash and
                e.pos_offset == pos_offset and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                if (e.bundle_id.eql(current_bundle_id)) {
                    const cloned = try e.summary.clone(out_alloc);
                    if (idx + 1 < self.path_meta_lru.items.len) {
                        const hit = self.path_meta_lru.orderedRemove(idx);
                        self.path_meta_lru.appendAssumeCapacity(hit);
                    }
                    return .{ .hit = cloned };
                }
                var stale = self.path_meta_lru.orderedRemove(idx);
                self.path_meta_bytes -|= stale.bytes_used;
                a.free(stale.tenant_id);
                a.free(stale.page_path);
                stale.summary.deinit();
                self.stats.stat_path_stale_evictions += 1;
                return .stale_evicted;
            }
        }
        self.stats.stat_path_misses += 1;
        return .miss;
    }

    fn evictPathMeta(
        self: *PageAdmissionCache,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        geo_hash: u64,
        pos_offset: u32,
    ) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items, 0..) |*e, idx| {
            if (e.geo_hash == geo_hash and
                e.pos_offset == pos_offset and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                var old = self.path_meta_lru.orderedRemove(idx);
                self.path_meta_bytes -|= old.bytes_used;
                a.free(old.tenant_id);
                a.free(old.page_path);
                old.summary.deinit();
                return;
            }
        }
    }

    fn putPathMeta(
        self: *PageAdmissionCache,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        geo_hash: u64,
        pos_offset: u32,
        bundle_id: security.BundleStatIdentity,
        summary: *const VerifiedPageSummary,
    ) void {
        const entry_bytes = @sizeOf(PathMetaEntry) +| tenant_id.len +| page_path.len +| summary.estimatedBytes();
        if (entry_bytes > DEFAULT_PATH_META_MAX_BYTES) return;
        const a = std.heap.c_allocator;

        const tcopy = a.dupe(u8, tenant_id) catch return;
        const pcopy = a.dupe(u8, page_path) catch {
            a.free(tcopy);
            return;
        };
        const cloned = summary.clone(a) catch {
            a.free(tcopy);
            a.free(pcopy);
            return;
        };

        self.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items, 0..) |*e, idx| {
            if (e.geo_hash == geo_hash and
                e.pos_offset == pos_offset and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                var old = self.path_meta_lru.orderedRemove(idx);
                self.path_meta_bytes -|= old.bytes_used;
                a.free(old.tenant_id);
                a.free(old.page_path);
                old.summary.deinit();
                break;
            }
        }
        while (self.path_meta_lru.items.len >= DEFAULT_PATH_META_MAX_ENTRIES or
            (self.path_meta_bytes + entry_bytes > DEFAULT_PATH_META_MAX_BYTES and self.path_meta_lru.items.len > 0))
        {
            var old = self.path_meta_lru.orderedRemove(0);
            self.path_meta_bytes -|= old.bytes_used;
            a.free(old.tenant_id);
            a.free(old.page_path);
            old.summary.deinit();
        }
        self.path_meta_lru.append(a, .{
            .tenant_id = tcopy,
            .page_path = pcopy,
            .policy_digest = policy_digest,
            .geo_hash = geo_hash,
            .pos_offset = pos_offset,
            .bundle_id = bundle_id,
            .summary = cloned,
            .bytes_used = entry_bytes,
        }) catch {
            var c = cloned;
            c.deinit();
            a.free(tcopy);
            a.free(pcopy);
            return;
        };
        self.path_meta_bytes += entry_bytes;
    }

    pub fn invalidatePathMeta(self: *PageAdmissionCache) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items) |*e| {
            a.free(e.tenant_id);
            a.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.clearAndFree(a);
        self.path_meta_bytes = 0;
    }

    pub fn invalidatePathMetaForTenant(self: *PageAdmissionCache, tenant_id: []const u8) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        var i: usize = 0;
        while (i < self.path_meta_lru.items.len) {
            if (std.mem.eql(u8, self.path_meta_lru.items[i].tenant_id, tenant_id)) {
                var old = self.path_meta_lru.orderedRemove(i);
                self.path_meta_bytes -|= old.bytes_used;
                a.free(old.tenant_id);
                a.free(old.page_path);
                old.summary.deinit();
            } else {
                i += 1;
            }
        }
    }

    pub fn invalidatePathMetaForPath(self: *PageAdmissionCache, page_path: []const u8) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        var i: usize = 0;
        while (i < self.path_meta_lru.items.len) {
            if (std.mem.eql(u8, self.path_meta_lru.items[i].page_path, page_path)) {
                var old = self.path_meta_lru.orderedRemove(i);
                self.path_meta_bytes -|= old.bytes_used;
                a.free(old.tenant_id);
                a.free(old.page_path);
                old.summary.deinit();
            } else {
                i += 1;
            }
        }
    }

    fn recordStatPathHit(self: *PageAdmissionCache) void {
        self.lock();
        defer self.mu.unlock();
        self.stats.stat_path_hits += 1;
    }

    fn recordStatPathMiss(self: *PageAdmissionCache) void {
        self.lock();
        defer self.mu.unlock();
        self.stats.stat_path_misses += 1;
    }

    fn lookupDigestClone(
        self: *PageAdmissionCache,
        allocator: std.mem.Allocator,
        key: *const DigestCacheKey,
        tenant_id: []const u8,
    ) !?page_mod.StagedHydration {
        self.lock();
        defer self.mu.unlock();
        for (self.digest_entries.items) |*e| {
            if (!e.key.eql(key) or !std.mem.eql(u8, e.tenant_id, tenant_id)) continue;
            self.clock += 1;
            e.last_used = self.clock;
            self.stats.digest_hits += 1;
            return try e.staged.clone(allocator);
        }
        return null;
    }

    fn insertDigest(
        self: *PageAdmissionCache,
        key: DigestCacheKey,
        tenant_id: []const u8,
        src: *const page_mod.StagedHydration,
    ) void {
        const bytes = src.estimateMemoryBytes() +| tenant_id.len;
        if (bytes == 0 or bytes > DEFAULT_ADMISSION_CACHE_MAX_BYTES) return;
        const a = std.heap.c_allocator;
        const tenant_dup = a.dupe(u8, tenant_id) catch return;
        var tenant_owned = true;
        defer if (tenant_owned) a.free(tenant_dup);
        var cloned = src.clone(a) catch return;
        var stored = false;
        defer if (!stored) cloned.deinit();

        self.lock();
        defer self.mu.unlock();
        for (self.digest_entries.items, 0..) |*e, idx| {
            if (e.key.eql(&key) and std.mem.eql(u8, e.tenant_id, tenant_id)) {
                self.digest_bytes -|= e.bytes;
                a.free(e.tenant_id);
                e.staged.deinit();
                _ = self.digest_entries.orderedRemove(idx);
                break;
            }
        }
        while (self.digest_entries.items.len > 0 and (self.digest_bytes + bytes > DEFAULT_ADMISSION_CACHE_MAX_BYTES or self.digest_entries.items.len >= DEFAULT_ADMISSION_CACHE_MAX_ENTRIES)) {
            var oldest_idx: usize = 0;
            var oldest_ts: u64 = std.math.maxInt(u64);
            for (self.digest_entries.items, 0..) |e, idx| {
                if (e.last_used < oldest_ts) {
                    oldest_ts = e.last_used;
                    oldest_idx = idx;
                }
            }
            var victim = self.digest_entries.orderedRemove(oldest_idx);
            self.digest_bytes -|= victim.bytes;
            a.free(victim.tenant_id);
            victim.staged.deinit();
        }
        self.clock += 1;
        self.digest_entries.append(a, .{
            .key = key,
            .tenant_id = tenant_dup,
            .staged = cloned,
            .bytes = bytes,
            .last_used = self.clock,
        }) catch return;
        self.digest_bytes += bytes;
        tenant_owned = false;
        stored = true;
    }

    fn lookupImmutableClone(
        self: *PageAdmissionCache,
        allocator: std.mem.Allocator,
        key: *const ImmutableCacheKey,
        tenant_id: []const u8,
        req_path: []const u8,
    ) !?struct { prov: CachedProvenance, staged: page_mod.StagedHydration } {
        self.lock();
        defer self.mu.unlock();
        for (self.immutable_entries.items) |*e| {
            if (!e.key.eql(key) or
                !std.mem.eql(u8, e.tenant_id, tenant_id) or
                !std.mem.eql(u8, e.req_path, req_path)) continue;
            self.clock += 1;
            e.last_used = self.clock;
            self.stats.immutable_hits += 1;
            return .{
                .prov = e.prov,
                .staged = try e.staged.clone(allocator),
            };
        }
        return null;
    }

    fn insertImmutable(
        self: *PageAdmissionCache,
        key: ImmutableCacheKey,
        tenant_id: []const u8,
        req_path: []const u8,
        prov: CachedProvenance,
        src: *const page_mod.StagedHydration,
    ) void {
        const bytes = src.estimateMemoryBytes() +| tenant_id.len +| req_path.len;
        if (bytes == 0 or bytes > DEFAULT_ADMISSION_CACHE_MAX_BYTES) return;
        const a = std.heap.c_allocator;
        const tenant_dup = a.dupe(u8, tenant_id) catch return;
        var tenant_owned = true;
        defer if (tenant_owned) a.free(tenant_dup);
        const path_dup = a.dupe(u8, req_path) catch return;
        var path_owned = true;
        defer if (path_owned) a.free(path_dup);
        var cloned = src.clone(a) catch return;
        var stored = false;
        defer if (!stored) cloned.deinit();

        self.lock();
        defer self.mu.unlock();
        if (key.generation != self.immutable_generation) return;
        for (self.immutable_entries.items, 0..) |*e, idx| {
            if (e.key.eql(&key) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.req_path, req_path))
            {
                self.immutable_bytes -|= e.bytes;
                a.free(e.tenant_id);
                a.free(e.req_path);
                e.staged.deinit();
                _ = self.immutable_entries.orderedRemove(idx);
                break;
            }
        }
        while (self.immutable_entries.items.len > 0 and (self.immutable_bytes + bytes > DEFAULT_ADMISSION_CACHE_MAX_BYTES or self.immutable_entries.items.len >= DEFAULT_ADMISSION_CACHE_MAX_ENTRIES)) {
            var oldest_idx: usize = 0;
            var oldest_ts: u64 = std.math.maxInt(u64);
            for (self.immutable_entries.items, 0..) |e, idx| {
                if (e.last_used < oldest_ts) {
                    oldest_ts = e.last_used;
                    oldest_idx = idx;
                }
            }
            var victim = self.immutable_entries.orderedRemove(oldest_idx);
            self.immutable_bytes -|= victim.bytes;
            a.free(victim.tenant_id);
            a.free(victim.req_path);
            victim.staged.deinit();
        }
        self.clock += 1;
        self.immutable_entries.append(a, .{
            .key = key,
            .tenant_id = tenant_dup,
            .req_path = path_dup,
            .prov = prov,
            .staged = cloned,
            .bytes = bytes,
            .last_used = self.clock,
        }) catch return;
        self.immutable_bytes += bytes;
        tenant_owned = false;
        path_owned = false;
        stored = true;
    }

    pub fn invalidateImmutable(self: *PageAdmissionCache) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        self.immutable_generation +%= 1;
        if (self.immutable_generation == 0) self.immutable_generation = 1;
        for (self.immutable_entries.items) |*e| {
            a.free(e.tenant_id);
            a.free(e.req_path);
            e.staged.deinit();
        }
        self.immutable_entries.clearAndFree(a);
        self.immutable_bytes = 0;
        for (self.path_meta_lru.items) |*e| {
            a.free(e.tenant_id);
            a.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.clearAndFree(a);
        self.path_meta_bytes = 0;
    }

    pub fn clearAll(self: *PageAdmissionCache) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        self.immutable_generation +%= 1;
        if (self.immutable_generation == 0) self.immutable_generation = 1;
        for (self.path_meta_lru.items) |*e| {
            a.free(e.tenant_id);
            a.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.clearAndFree(a);
        self.path_meta_bytes = 0;
        for (self.digest_entries.items) |*e| {
            a.free(e.tenant_id);
            e.staged.deinit();
        }
        self.digest_entries.clearAndFree(a);
        self.digest_bytes = 0;
        for (self.immutable_entries.items) |*e| {
            a.free(e.tenant_id);
            a.free(e.req_path);
            e.staged.deinit();
        }
        self.immutable_entries.clearAndFree(a);
        self.immutable_bytes = 0;
        self.stats = .{};
    }

    pub fn snapshotStats(self: *PageAdmissionCache) AdmissionCacheStats {
        self.lock();
        defer self.mu.unlock();
        var s = self.stats;
        s.path_meta_entries = self.path_meta_lru.items.len;
        return s;
    }

    fn noteDiskRead(self: *PageAdmissionCache) void {
        self.lock();
        defer self.mu.unlock();
        self.stats.disk_reads += 1;
    }

    fn noteStageMiss(self: *PageAdmissionCache) void {
        self.lock();
        defer self.mu.unlock();
        self.stats.stage_misses += 1;
    }

    fn currentImmutableGeneration(self: *PageAdmissionCache) u64 {
        self.lock();
        defer self.mu.unlock();
        return self.immutable_generation;
    }
};

var g_admission_cache: PageAdmissionCache = .{};

pub fn invalidateImmutableCache() void {
    g_admission_cache.invalidateImmutable();
}

pub fn invalidatePathMetaCache() void {
    g_admission_cache.invalidatePathMeta();
}

pub fn invalidatePathMetaForTenant(tenant_id: []const u8) void {
    g_admission_cache.invalidatePathMetaForTenant(tenant_id);
}

pub fn invalidatePathMetaForPath(page_path: []const u8) void {
    g_admission_cache.invalidatePathMetaForPath(page_path);
}

pub fn clearAdmissionCaches() void {
    g_admission_cache.clearAll();
}

pub fn admissionCacheStats() AdmissionCacheStats {
    return g_admission_cache.snapshotStats();
}

fn hashU64(h: *std.hash.Wyhash, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}

fn computeGeometryHash(geo: *const page_mod.ModelGeometry) u64 {
    var h = std.hash.Wyhash.init(0x5355_5348_4947_454f);
    hashU64(&h, @backingInt(geo.arch));
    h.update(geo.model_type);
    hashU64(&h, geo.num_hidden_layers);
    hashU64(&h, geo.hidden_size);
    hashU64(&h, geo.max_context);
    hashU64(&h, geo.n_kv_heads);
    hashU64(&h, geo.head_dim);
    hashU64(&h, geo.global_head_dim);
    hashU64(&h, @intFromBool(geo.has_sliding_window));
    hashU64(&h, geo.sliding_window);
    hashU64(&h, geo.sliding_window_pattern);
    hashU64(&h, @intFromBool(geo.rope_proportional));
    hashU64(&h, @bitCast(geo.rope_theta));
    hashU64(&h, @bitCast(geo.rope_local_base));
    hashU64(&h, @bitCast(geo.partial_rotary_factor_global));
    hashU64(&h, @bitCast(geo.freq_scale));
    hashU64(&h, @intFromBool(geo.has_k_norm_after_rope));
    hashU64(&h, @bitCast(geo.yarn_ext_factor));
    hashU64(&h, geo.layers.len);
    for (geo.layers) |l| {
        hashU64(&h, @backingInt(l.kind));
        hashU64(&h, l.head_dim);
        hashU64(&h, l.n_kv_heads);
        hashU64(&h, l.rope_dim);
        hashU64(&h, @bitCast(l.rope_base));
        hashU64(&h, @backingInt(l.rope_style));
        hashU64(&h, @bitCast(l.freq_scale));
        hashU64(&h, @intFromBool(l.has_k_norm_after_rope));
        hashU64(&h, @bitCast(l.yarn_ext_factor));
    }
    hashU64(&h, geo.gdn_nk);
    hashU64(&h, geo.gdn_nv);
    hashU64(&h, geo.gdn_dk);
    hashU64(&h, geo.gdn_dv);
    hashU64(&h, geo.gdn_dconv);
    hashU64(&h, geo.ple_index);
    hashU64(&h, geo.ple_conv_k);
    hashU64(&h, geo.ple_ngram);
    hashU64(&h, geo.hc);
    hashU64(&h, geo.idx_hd);
    hashU64(&h, geo.idx_kpool);
    hashU64(&h, geo.ssm_conv_kernel);
    hashU64(&h, geo.ssm_inner_size);
    hashU64(&h, geo.ssm_n_groups);
    hashU64(&h, geo.ssm_state_size);
    hashU64(&h, geo.ssm_n_heads);
    hashU64(&h, geo.ssm_head_dim);
    return h.final();
}

fn computePolicyDigest(policy: security.Policy, eff_max_blob: usize, eff_max_decoded: usize) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("mongrelkv:sushi_policy_v2:");
    var buf8: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf8, policy.allowed_dirs.len, .little);
    hasher.update(&buf8);
    for (policy.allowed_dirs) |d| {
        std.mem.writeInt(u64, &buf8, d.len, .little);
        hasher.update(&buf8);
        hasher.update(d);
    }
    if (policy.hmac_key) |k| {
        hasher.update(&.{1});
        std.mem.writeInt(u64, &buf8, k.len, .little);
        hasher.update(&buf8);
        hasher.update(k);
    } else {
        hasher.update(&.{0});
    }
    hasher.update(&.{ @intFromBool(policy.require_hmac), @intFromBool(policy.allow_inline_pages) });
    std.mem.writeInt(u64, &buf8, eff_max_blob, .little);
    hasher.update(&buf8);
    std.mem.writeInt(u64, &buf8, policy.max_manifest_bytes, .little);
    hasher.update(&buf8);
    std.mem.writeInt(u64, &buf8, eff_max_decoded, .little);
    hasher.update(&buf8);
    for ([_]?[]const u8{
        policy.expected_model_fingerprint,
        policy.expected_tokenizer_fingerprint,
        policy.expected_adapter_fingerprint,
        policy.expected_prefix_token_sha256,
    }) |opt| {
        if (opt) |s| {
            hasher.update(&.{1});
            std.mem.writeInt(u64, &buf8, s.len, .little);
            hasher.update(&buf8);
            hasher.update(s);
        } else {
            hasher.update(&.{0});
        }
    }
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

/// Re-enforce EVERY per-request security, provenance, and temporal invariant on an immutable cache hit.
fn verifyCachedProvenance(
    allocator: std.mem.Allocator,
    prov: *const CachedProvenance,
    policy: security.Policy,
    root: std.json.ObjectMap,
    is_completions: bool,
) ?Rejection {
    if (policy.expected_crc32) |exp_crc| {
        if (prov.crc32 != exp_crc) return .{ .msg = securityErrorMessage(error.Crc32Mismatch) };
    }
    if (policy.expected_sha256_hex) |exp_sha| {
        const ok = security.ctEqHex32(&prov.sha256_hex, exp_sha) catch false;
        if (!ok) return .{ .msg = securityErrorMessage(error.PageSha256Mismatch) };
    }
    const needs_hmac = policy.require_hmac or policy.hmac_key != null;
    const needs_sys = policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256 != null;
    const needs_base = policy.require_base_fingerprint or policy.expected_base_fingerprint != null or policy.expected_is_oscar_rv_folded != null;
    if ((needs_hmac or needs_sys or needs_base) and !prov.has_manifest) {
        return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
    }
    if (prov.has_manifest) {
        security.enforceValidityWindow(prov.valid_from_ts, prov.valid_to_ts, policy.current_unix_ts) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
    }
    if (needs_sys) {
        const obs = prov.system_prompt_sha256 orelse return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
        if (policy.expected_system_prompt_sha256) |exp| {
            const ok = security.ctEqHex32(&obs, exp) catch false;
            if (!ok) return .{ .msg = securityErrorMessage(error.SystemPromptSha256Mismatch) };
        }
    }
    if (needs_base) {
        if (policy.expected_base_fingerprint != null or policy.require_base_fingerprint) {
            const obs = prov.vo_basis_sha256 orelse return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
            if (policy.expected_base_fingerprint) |exp| {
                const ok = security.ctEqHex32(&obs, exp) catch false;
                if (!ok) return .{ .msg = securityErrorMessage(error.BaseFingerprintMismatch) };
            }
        }
        if (policy.expected_is_oscar_rv_folded) |exp_f| {
            const obs_f = prov.is_oscar_rv_folded orelse return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
            if (obs_f != exp_f) return .{ .msg = securityErrorMessage(error.OscarFoldedMismatch) };
        }
    }
    if (prov.system_prompt_sha256) |manifest_sys| {
        if (is_completions) {
            return .{ .msg = "MongrelKV manifest system_prompt_sha256 binding is unsupported on /v1/completions" };
        }
        const eff_sys = extractEffectiveSystemPrompt(allocator, root) catch
            return .{ .msg = "Failed to extract effective system prompt for MongrelKV verification" };
        defer allocator.free(eff_sys);
        const eff_sha = security.computeSha256Hex(eff_sys);
        const match = security.ctEqHex32(&manifest_sys, &eff_sha) catch false;
        if (!match) {
            return .{ .msg = "Effective request system prompt SHA-256 does not match MongrelKV manifest system_prompt_sha256" };
        }
    }
    return null;
}

pub const Rejection = struct {
    status: []const u8 = "400 Bad Request",
    code: u32 = 400,
    msg: []const u8,
    detail_buf: [384]u8 = undefined,
    detail_len: u16 = 0,
    ceiling: ?security.ByteCeilingExceeded = null,

    pub fn message(self: *const Rejection) []const u8 {
        return if (self.detail_len > 0) self.detail_buf[0..self.detail_len] else self.msg;
    }
};

pub fn ceilingRejection(info: security.ByteCeilingExceeded) Rejection {
    var rej: Rejection = .{
        .msg = switch (info.kind) {
            .blob => "MongrelKV serialized page exceeds MONGRELKV_MAX_BLOB_BYTES ceiling",
            .decoded => "MongrelKV expanded FP32 page size exceeds MONGRELKV_MAX_DECODED_BYTES ceiling",
        },
        .ceiling = info,
    };
    const formatted = info.formatMessage(&rej.detail_buf);
    rej.detail_len = @intCast(formatted.len);
    return rej;
}

/// Ownership-tracked staged page + scheduler-pinned integrity digests carried from HTTP validation to the scheduler slot.
pub const PreparedRequest = struct {
    allocator: std.mem.Allocator,
    staged: page_mod.StagedHydration,
    pinned_sha256: [64]u8,
    pinned_crc32: u32,
    stat_path_hit: bool = false,
    digest_cache_hit: bool = false,
    immutable_cache_hit: bool = false,

    pub fn deinit(self: *PreparedRequest) void {
        const a = self.allocator;
        self.staged.deinit();
        a.destroy(self);
    }
};

/// Fast zero-allocation probe returning true iff the request JSON carries any `mongrel_kv_*` field.
pub fn hasAnyField(root: std.json.ObjectMap) bool {
    return root.get("mongrel_kv_page") != null or
        root.get("mongrel_kv_page_b64") != null or
        root.get("mongrel_kv_pos_offset") != null or
        root.get("mongrel_kv_system_prompt_sha256") != null or
        root.get("mongrel_kv_base_fingerprint") != null or
        root.get("mongrel_kv_expected_crc32") != null or
        root.get("mongrel_kv_expected_sha256") != null or
        root.get("mongrel_kv_tenant_id") != null or
        root.get("mongrel_kv_manifest_json") != null;
}

/// Extract the effective system prompt text from OpenAI `messages`, Anthropic `system`, or Responses `instructions`.
/// Fails closed with `error.MalformedSystemPrompt` on any non-text or malformed system prompt content block.
pub fn extractEffectiveSystemPrompt(allocator: std.mem.Allocator, root: std.json.ObjectMap) error{ MalformedSystemPrompt, OutOfMemory }![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    if (root.get("system")) |sv| {
        try appendTextValue(allocator, &out, sv);
    } else if (root.get("instructions")) |iv| {
        try appendTextValue(allocator, &out, iv);
    } else if (root.get("messages")) |mv| {
        if (mv != .array) return error.MalformedSystemPrompt;
        for (mv.array.items) |item| {
            if (item != .object) continue;
            const role = item.object.get("role") orelse continue;
            if (role != .string) continue;
            if (!std.mem.eql(u8, role.string, "system") and !std.mem.eql(u8, role.string, "developer")) continue;
            const cv = item.object.get("content") orelse continue;
            if (cv == .null) continue;
            if (out.items.len > 0) try out.append(allocator, '\n');
            try appendTextValue(allocator, &out, cv);
        }
    }
    return out.toOwnedSlice(allocator);
}

fn appendTextValue(allocator: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) error{ MalformedSystemPrompt, OutOfMemory }!void {
    switch (v) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .array => |arr| {
            var n: usize = 0;
            for (arr.items) |part| {
                if (part != .object) return error.MalformedSystemPrompt;
                const pt = part.object.get("type") orelse return error.MalformedSystemPrompt;
                const tv = part.object.get("text") orelse return error.MalformedSystemPrompt;
                if (pt != .string or !std.mem.eql(u8, pt.string, "text") or tv != .string) {
                    return error.MalformedSystemPrompt;
                }
                if (n > 0) try out.append(allocator, '\n');
                try out.appendSlice(allocator, tv.string);
                n += 1;
            }
        },
        else => return error.MalformedSystemPrompt,
    }
}

fn parseJsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        .number_string => |s| std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 10) catch null,
        else => null,
    };
}

/// Fail-closed validation and Phase-1 CPU staging of a request body.
/// Returns `null` with `out_prepared.* == null` when the request carries no MongrelKV fields (zero overhead when disabled).
pub fn prepareForRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    has_media: bool,
    is_completions: bool,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    return prepareForRequestWithProbe(
        allocator,
        root,
        launch_cfg,
        geo,
        model_dir,
        has_media,
        is_completions,
        null,
        out_prepared,
    );
}

/// Fail-closed validation and Phase-1 staging with an optional `HydratedResidencyProbe`
/// enabling the TOCTOU-safe stat-verified hydrated-first fast path.
pub fn prepareForRequestWithProbe(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    has_media: bool,
    is_completions: bool,
    probe: ?HydratedResidencyProbe,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    return prepareForRequestWithCacheAndProbe(
        &g_admission_cache,
        allocator,
        root,
        launch_cfg,
        geo,
        model_dir,
        has_media,
        is_completions,
        probe,
        out_prepared,
    );
}

/// Fail-closed validation and Phase-1 staging backed by an explicit caller-owned
/// (or cross-unit `SharedOwned`) `PageAdmissionCache` and optional `HydratedResidencyProbe`.
pub fn prepareForRequestWithCacheAndProbe(
    cache: *PageAdmissionCache,
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    has_media: bool,
    is_completions: bool,
    probe: ?HydratedResidencyProbe,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;

    const req_page = root.get("mongrel_kv_page");
    const req_b64 = root.get("mongrel_kv_page_b64");
    const req_offset = root.get("mongrel_kv_pos_offset");
    const req_sys_sha = root.get("mongrel_kv_system_prompt_sha256");
    const req_base_fp = root.get("mongrel_kv_base_fingerprint");
    const req_crc = root.get("mongrel_kv_expected_crc32");
    const req_sha = root.get("mongrel_kv_expected_sha256");
    const req_tenant = root.get("mongrel_kv_tenant_id");
    const req_manifest = root.get("mongrel_kv_manifest_json");

    const has_any = req_page != null or req_b64 != null or req_offset != null or
        req_sys_sha != null or req_base_fp != null or req_crc != null or
        req_sha != null or req_tenant != null or req_manifest != null;
    if (!has_any) return null;

    if (req_page != null and req_b64 != null) {
        return .{ .msg = "Specify at most one of 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req_page != null and req_manifest != null) {
        return .{ .msg = "'mongrel_kv_manifest_json' is only supported with inline 'mongrel_kv_page_b64', not disk 'mongrel_kv_page'" };
    }
    if (req_page == null and req_b64 == null) {
        return .{ .msg = "MongrelKV option fields require 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }

    const pos_offset: u32 = if (req_offset) |ov|
        parseJsonU32(ov) orelse return .{ .msg = "'mongrel_kv_pos_offset' must be a non-negative 32-bit integer" }
    else
        0;

    if (has_media and pos_offset > 0) {
        return .{ .msg = "Non-zero 'mongrel_kv_pos_offset' is not supported with multimodal inputs" };
    }

    if (validateThinkingControlsDisabled(root)) |rej| return rej;

    const tenant_id: []const u8 = if (req_tenant) |tv| switch (tv) {
        .string => |s| blk: {
            if (std.mem.indexOfScalar(u8, s, 0) != null) {
                return .{ .msg = "'mongrel_kv_tenant_id' must not contain NUL bytes" };
            }
            break :blk s;
        },
        else => return .{ .msg = "'mongrel_kv_tenant_id' must be a string" },
    } else "";

    var policy: security.Policy = if (launch_cfg) |lc| .{
        .allowed_dirs = lc.allowed_dirs,
        .allow_inline_pages = lc.allow_inline_pages,
        .max_inline_bytes = lc.max_inline_bytes,
        .hmac_key = lc.hmac_key,
        .expected_system_prompt_sha256 = lc.expected_system_prompt_sha256,
        .expected_base_fingerprint = lc.expected_base_fingerprint,
        .current_unix_ts = lc.current_unix_ts,
    } else .{};

    // Fail closed immediately on invalid MONGRELKV_MAX_BLOB_BYTES / MONGRELKV_MAX_DECODED_BYTES env overrides.
    const eff_max_blob = security.resolveMaxBlobBytes(policy.max_page_bytes) catch |err| {
        return .{ .msg = securityErrorMessage(err) };
    };
    const eff_max_decoded = security.resolveMaxDecodedBytes(null) catch |err| {
        return .{ .msg = securityErrorMessage(err) };
    };

    var req_sys_norm: ?[64]u8 = null;
    if (req_sys_sha) |sv| {
        if (sv != .string) return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a 64-hex string" };
        req_sys_norm = security.normalizeHex64(sv.string) catch
            return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_system_prompt_sha256) |srv| {
            const same = security.ctEqHex32(srv, &req_sys_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_system_prompt_sha256' conflicts with server policy" };
        } else {
            policy.expected_system_prompt_sha256 = &req_sys_norm.?;
        }
    }

    var req_base_norm: ?[64]u8 = null;
    if (req_base_fp) |bv| {
        if (bv != .string) return .{ .msg = "'mongrel_kv_base_fingerprint' must be a 64-hex string" };
        req_base_norm = security.normalizeHex64(bv.string) catch
            return .{ .msg = "'mongrel_kv_base_fingerprint' must be a valid 64-hex SHA-256 digest" };
        if (policy.expected_base_fingerprint) |srv| {
            const same = security.ctEqHex32(srv, &req_base_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_base_fingerprint' conflicts with server policy" };
        } else {
            policy.expected_base_fingerprint = &req_base_norm.?;
        }
    }

    var local_vo_buf: ?[64]u8 = null;
    if (model_dir) |mdir| {
        if (mdir.len > 0) {
            const local_fp = getCachedBaseFingerprint(allocator, mdir) catch
                return .{ .msg = "Invalid mindfall_base_fingerprint.json in model directory" };
            if (local_fp) |fp| {
                if (fp.vo_basis_sha256) |vo| {
                    local_vo_buf = vo;
                    if (policy.expected_base_fingerprint) |exp| {
                        const same = security.ctEqHex32(exp, &local_vo_buf.?) catch false;
                        if (!same) return .{ .msg = "Expected base_fingerprint disagrees with model mindfall_base_fingerprint.json" };
                    } else {
                        policy.expected_base_fingerprint = &local_vo_buf.?;
                    }
                }
                if (fp.is_oscar_rv_folded) |folded| {
                    policy.expected_is_oscar_rv_folded = folded;
                }
            }
        }
    }

    if (req_crc) |cv| {
        switch (cv) {
            .integer, .number_string => {
                policy.expected_crc32 = parseJsonU32(cv) orelse return .{ .msg = "'mongrel_kv_expected_crc32' out of u32 range" };
            },
            .string => |s| {
                policy.expected_crc32 = std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 16) catch
                    return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or 8-hex string" };
            },
            else => return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or hex string" },
        }
    }

    var req_sha_norm: ?[64]u8 = null;
    if (req_sha) |sv| {
        if (sv != .string) return .{ .msg = "'mongrel_kv_expected_sha256' must be a 64-hex string" };
        req_sha_norm = security.normalizeHex64(sv.string) catch
            return .{ .msg = "'mongrel_kv_expected_sha256' must be a valid 64-hex SHA-256 digest" };
        policy.expected_sha256_hex = &req_sha_norm.?;
    }

    if (is_completions and policy.expected_system_prompt_sha256 != null) {
        return .{ .msg = "MongrelKV system_prompt_sha256 binding is unsupported on /v1/completions" };
    }

    const strict_disk_reverify = effectiveStrictDiskReverify(launch_cfg);
    const immutable_cache_on = (if (launch_cfg) |lc| lc.immutable_page_cache else false) and !strict_disk_reverify;
    const geo_hash = computeGeometryHash(geo);
    const tenant_hash = std.hash.Wyhash.hash(0x5355_5348_4954_4e54, tenant_id);
    const policy_digest = computePolicyDigest(policy, eff_max_blob, eff_max_decoded);

    var imm_key_opt: ?ImmutableCacheKey = null;
    if (req_page) |pv| {
        if (pv != .string or pv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        }
        const page_path = pv.string;

        if (immutable_cache_on) {
            // Opt-in immutable path cache (disabled by default): skips confined disk read + SHA-256 on
            // warm hits while re-enforcing every per-request security, provenance, and temporal invariant.
            const imm_key: ImmutableCacheKey = .{
                .path_hash = std.hash.Wyhash.hash(0x5355_5348_4950_4154, page_path),
                .path_len = page_path.len,
                .policy_digest = policy_digest,
                .geo_hash = geo_hash,
                .pos_offset = pos_offset,
                .tenant_hash = tenant_hash,
                .generation = cache.currentImmutableGeneration(),
            };
            imm_key_opt = imm_key;
            const hit_opt = cache.lookupImmutableClone(allocator, &imm_key, tenant_id, page_path) catch
                return .{ .msg = "Out of memory staging MongrelKV page" };
            if (hit_opt) |hit_val| {
                var staged_hit = hit_val.staged;
                var staged_hit_owned = true;
                defer if (staged_hit_owned) staged_hit.deinit();
                if (verifyCachedProvenance(allocator, &hit_val.prov, policy, root, is_completions)) |rej| {
                    return rej;
                }
                if (has_media and (hit_val.prov.captured_token_origin != 0 or staged_hit.format != .mkkv)) {
                    return .{ .msg = "Hybrid state pages or non-zero captured_token_origin are not supported with multimodal inputs" };
                }
                const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
                staged_hit_owned = false;
                prep.* = .{
                    .allocator = allocator,
                    .staged = staged_hit,
                    .pinned_sha256 = hit_val.prov.sha256_hex,
                    .pinned_crc32 = hit_val.prov.crc32,
                    .immutable_cache_hit = true,
                };
                out_prepared.* = prep;
                return null;
            }
        } else if (!strict_disk_reverify and probe != null) {
            // TOCTOU-safe stat-verified hydrated-first fast path:
            // open & fstat confined fd (O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, S_ISREG) and verify
            // (dev, ino, size, mtime, ctime) against path_meta_lru + hydrated residency BEFORE
            // reading, hashing, or decoding page bytes.
            var stat_ceiling: security.ByteCeilingExceeded = .{
                .kind = .blob,
                .required_bytes = 0,
                .limit_bytes = 0,
                .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
            };
            const current_bundle_id = security.statConfinedBundle(allocator, page_path, policy, &stat_ceiling) catch |err| {
                if (err == error.SizeLimitExceeded and stat_ceiling.required_bytes > 0) {
                    return ceilingRejection(stat_ceiling);
                }
                return .{ .msg = securityErrorMessage(err) };
            };
            const lookup = cache.lookupPathMetaStatVerified(
                allocator,
                tenant_id,
                page_path,
                policy_digest,
                geo_hash,
                pos_offset,
                current_bundle_id,
            ) catch return .{ .msg = "Out of memory looking up MongrelKV path metadata cache" };
            switch (lookup) {
                .hit => |hit_sum| {
                    var cand = hit_sum;
                    defer cand.deinit();

                    const cand_prov = cand.toCachedProvenance();
                    if (verifyCachedProvenance(allocator, &cand_prov, policy, root, is_completions)) |rej| {
                        return rej;
                    }
                    if (has_media and (cand.captured_token_origin != 0 or cand.format != .mkkv)) {
                        return .{ .msg = "Hybrid state pages or non-zero captured_token_origin are not supported with multimodal inputs" };
                    }
                    const target: HydratedProbeTarget = .{
                        .format = cand.format,
                        .isolation_salt = cand.isolation_salt,
                        .page_sha256 = cand.page_sha256,
                        .page_crc32 = cand.page_crc32,
                        .pos_offset = cand.pos_offset,
                        .captured_token_origin = cand.captured_token_origin,
                    };
                    if (probe.?.acquire(&target)) |lease_val| {
                        var lease = lease_val;
                        var lease_owned = true;
                        defer if (lease_owned) lease.release();

                        var staged_meta = cand.toMetadataOnlyStaged(allocator) catch
                            return .{ .msg = "Out of memory staging MongrelKV metadata" };
                        staged_meta.residency_lease = lease;
                        lease_owned = false;
                        var staged_meta_owned = true;
                        defer if (staged_meta_owned) staged_meta.deinit();

                        const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
                        staged_meta_owned = false;
                        prep.* = .{
                            .allocator = allocator,
                            .staged = staged_meta,
                            .pinned_sha256 = cand.page_sha256,
                            .pinned_crc32 = cand.page_crc32,
                            .stat_path_hit = true,
                        };
                        cache.recordStatPathHit();
                        out_prepared.* = prep;
                        return null;
                    } else {
                        cache.evictPathMeta(tenant_id, page_path, policy_digest, geo_hash, pos_offset);
                        cache.recordStatPathMiss();
                    }
                },
                .stale_evicted, .miss => {},
            }
        }
    }

    var load_ceiling: security.ByteCeilingExceeded = .{
        .kind = .blob,
        .required_bytes = 0,
        .limit_bytes = 0,
        .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
    };
    var verified = if (req_page) |pv| blk: {
        cache.noteDiskRead();
        break :blk security.loadConfinedPageWithCeiling(allocator, pv.string, policy, &load_ceiling) catch |err| {
            if (err == error.SizeLimitExceeded and load_ceiling.required_bytes > 0) {
                return ceilingRejection(load_ceiling);
            }
            return .{ .msg = securityErrorMessage(err) };
        };
    } else blk: {
        const bv = req_b64.?;
        if (bv != .string or bv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" };
        }
        const mjson: ?[]const u8 = if (req_manifest) |mv| switch (mv) {
            .string => |s| s,
            else => return .{ .msg = "'mongrel_kv_manifest_json' must be a JSON string" },
        } else null;
        break :blk security.loadInlinePageBase64WithCeiling(allocator, bv.string, mjson, null, policy, &load_ceiling) catch |err| {
            if (err == error.SizeLimitExceeded and load_ceiling.required_bytes > 0) {
                return ceilingRejection(load_ceiling);
            }
            return .{ .msg = securityErrorMessage(err) };
        };
    };
    defer verified.deinit(allocator);

    // If the verified manifest binds a `system_prompt_sha256`, verify it matches the effective request system prompt.
    // On `/v1/completions` (no system-prompt boundary), fail closed unconditionally even when `system_prompt_sha256 == sha256("")`.
    if (verified.system_prompt_sha256) |manifest_sys| {
        if (is_completions) {
            return .{ .msg = "MongrelKV manifest system_prompt_sha256 binding is unsupported on /v1/completions" };
        }
        const eff_sys = extractEffectiveSystemPrompt(allocator, root) catch
            return .{ .msg = "Failed to extract effective system prompt for MongrelKV verification" };
        defer allocator.free(eff_sys);
        const eff_sha = security.computeSha256Hex(eff_sys);
        const match = security.ctEqHex32(&manifest_sys, &eff_sha) catch false;
        if (!match) {
            return .{ .msg = "Effective request system prompt SHA-256 does not match MongrelKV manifest system_prompt_sha256" };
        }
    }

    // TOCTOU-safe digest cache: page + manifest + raw sidecar have already been read and verified
    // fresh from disk/inline; warm hits skip wire parse, INT4/INT8 dequant, and FP64 RoPE rebasing.
    const digest_key: DigestCacheKey = .{
        .page_sha256 = verified.sha256_hex,
        .page_crc32 = verified.crc32,
        .has_manifest_sha = verified.manifest_sha256 != null,
        .manifest_sha256 = verified.manifest_sha256 orelse @splat(0),
        .has_raw_sha = verified.raw_sha256 != null,
        .raw_sha256 = verified.raw_sha256 orelse @splat(0),
        .geo_hash = geo_hash,
        .pos_offset = pos_offset,
        .captured_token_origin = verified.captured_token_origin,
        .max_decoded_bytes = eff_max_decoded,
        .tenant_hash = tenant_hash,
    };

    var digest_hit = false;
    var staged = if (cache.lookupDigestClone(allocator, &digest_key, tenant_id) catch
        return .{ .msg = "Out of memory staging MongrelKV page" }) |cached_staged| blk: {
        digest_hit = true;
        break :blk cached_staged;
    } else blk: {
        cache.noteStageMiss();
        var stage_ceiling: security.ByteCeilingExceeded = .{
            .kind = .decoded,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
        };
        const fresh = page_mod.stageVerifiedPage(allocator, &verified, geo, .{
            .pos_offset = pos_offset,
            .tenant_id = tenant_id,
            .max_blob_bytes = eff_max_blob,
            .max_decoded_bytes = eff_max_decoded,
            .ceiling_error = &stage_ceiling,
        }) catch |err| {
            if ((err == error.BlobSizeLimitExceeded or err == error.DecodedSizeLimitExceeded) and stage_ceiling.required_bytes > 0) {
                return ceilingRejection(stage_ceiling);
            }
            return .{ .msg = hydrateErrorMessage(err) };
        };
        cache.insertDigest(digest_key, tenant_id, &fresh);
        break :blk fresh;
    };
    var staged_owned = true;
    defer if (staged_owned) staged.deinit();

    if (has_media and (verified.captured_token_origin != 0 or staged.format != .mkkv)) {
        return .{ .msg = "Hybrid state pages or non-zero captured_token_origin are not supported with multimodal inputs" };
    }

    if (req_page) |pv| {
        if (imm_key_opt) |imm_key| {
            const prov: CachedProvenance = .{
                .has_manifest = verified.has_manifest,
                .crc32 = verified.crc32,
                .sha256_hex = verified.sha256_hex,
                .system_prompt_sha256 = verified.system_prompt_sha256,
                .vo_basis_sha256 = verified.vo_basis_sha256,
                .is_oscar_rv_folded = verified.is_oscar_rv_folded,
                .captured_token_origin = verified.captured_token_origin,
                .valid_from_ts = verified.valid_from_ts,
                .valid_to_ts = verified.valid_to_ts,
            };
            cache.insertImmutable(imm_key, tenant_id, pv.string, prov, &staged);
        } else if (!strict_disk_reverify) {
            if (verified.stable_bundle_id) |stable_id| {
                if (VerifiedPageSummary.fromStagedAndVerified(allocator, &staged, &verified)) |sum_val| {
                    var sum = sum_val;
                    defer sum.deinit();
                    cache.putPathMeta(tenant_id, pv.string, policy_digest, geo_hash, pos_offset, stable_id, &sum);
                } else |_| {}
            }
        }
    }

    const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
    staged_owned = false;
    prep.* = .{
        .allocator = allocator,
        .staged = staged,
        .pinned_sha256 = verified.sha256_hex,
        .pinned_crc32 = verified.crc32,
        .digest_cache_hit = digest_hit,
    };
    out_prepared.* = prep;
    return null;
}

pub fn securityErrorMessage(err: security.SecurityError) []const u8 {
    return switch (err) {
        error.DiskLoadingDisabled => "MongrelKV disk page loading is disabled; start server with --enable-mongrel-kv-dir",
        error.InlineLoadingDisabled => "Inline MongrelKV pages are disabled; start server with --enable-mongrel-kv-inline",
        error.InvalidPath, error.PathEscapesAllowlist => "MongrelKV page path rejected by confined path security policy",
        error.FileReadFailed => "MongrelKV page file could not be read",
        error.SizeLimitExceeded => "MongrelKV page or manifest exceeds the configured blob (MONGRELKV_MAX_BLOB_BYTES) or 4 MiB manifest ceiling",
        error.InvalidByteLimitEnv => "Invalid MONGRELKV_MAX_BLOB_BYTES or MONGRELKV_MAX_DECODED_BYTES environment variable (must be a positive integer within hard cap)",
        error.InvalidManifestJson => "MongrelKV companion manifest JSON is malformed",
        error.InvalidHmacKey => "MongrelKV manifest HMAC key is invalid or empty",
        error.ManifestHmacMismatch => "MongrelKV manifest HMAC-SHA256 verification failed",
        error.UnsignedClientManifest => "Client-supplied 'mongrel_kv_manifest_json' requires --mongrel-kv-hmac-key-file to verify HMAC-SHA256",
        error.EnableThinkingForbidden => "MongrelKV manifest enable_thinking must be false or omitted",
        error.InvalidBaseFingerprint => "MongrelKV base_fingerprint schema or boolean field is invalid",
        error.MissingRawSidecar => "MongrelKV manifest declares content_hash/checksum but .raw sidecar is missing",
        error.ContentHashMismatch => "MongrelKV .raw sidecar SHA-256 does not match manifest content_hash",
        error.CombinedChecksumMismatch => "MongrelKV combined .raw+page checksum does not match manifest checksum",
        error.Crc32Mismatch => "MongrelKV page CRC32 checksum mismatch",
        error.PageSha256Mismatch => "MongrelKV page SHA-256 digest mismatch",
        error.MissingManifestProvenance => "MongrelKV provenance policy requires a verified companion manifest",
        error.SystemPromptSha256Mismatch => "MongrelKV manifest system_prompt_sha256 does not match expected digest",
        error.BaseFingerprintMismatch => "MongrelKV manifest vo_basis_sha256 does not match expected base fingerprint",
        error.OscarFoldedMismatch => "MongrelKV manifest is_oscar_rv_folded does not match model policy",
        error.HybridFingerprintMismatch => "MongrelKV model/tokenizer/adapter/prefix fingerprint mismatch",
        error.ExpiredOrNotYetValid => "MongrelKV manifest is expired or not yet valid for the current timestamp",
        error.InvalidHexDigest => "MongrelKV digest must be a valid 64-character hex SHA-256 string",
        error.InvalidBase64 => "MongrelKV inline payload is not valid base64",
        error.OutOfMemory => "Out of memory verifying MongrelKV page",
    };
}

pub fn hydrateErrorMessage(err: page_mod.HydrateError) []const u8 {
    return switch (err) {
        error.UnknownMagic => "MongrelKV page has unknown binary magic (expected MKKV, MHSP, or CHSP)",
        error.DecodeFailed => "MongrelKV binary page failed fail-closed wire decoding",
        error.BlobSizeLimitExceeded => "MongrelKV serialized page exceeds MONGRELKV_MAX_BLOB_BYTES ceiling",
        error.DecodedSizeLimitExceeded => "MongrelKV expanded FP32 page size exceeds MONGRELKV_MAX_DECODED_BYTES ceiling",
        error.InvalidByteLimitEnv => "Invalid MONGRELKV_MAX_BLOB_BYTES or MONGRELKV_MAX_DECODED_BYTES environment variable (must be a positive integer within hard cap)",
        error.NonFiniteValue => "MongrelKV page contains non-finite (NaN or Inf) tensor values",
        error.UnsupportedArchitecture => "MongrelKV page format is unsupported by the loaded model architecture",
        error.UnsupportedPosOffset => "Requested mongrel_kv_pos_offset is unsupported for this page scope or format",
        error.UnsupportedRopeRebase => "RoPE position rebasing is unsupported for local SWA, post-RoPE K-norm, or YaRN layers",
        error.GeometryMismatch => "MongrelKV page dimensions or layer geometry do not match the loaded model",
        error.HybridFingerprintMismatch => "MongrelKV hybrid envelope model/tokenizer/adapter/prefix fingerprint mismatch",
        error.ContextOverflow => "MongrelKV page plus pos_offset exceeds the model context window",
        error.ToctouMismatch => "MongrelKV staged page failed integrity re-verification",
        error.OutOfMemory => "Out of memory decoding MongrelKV page",
    };
}

fn validateDisabledBudgetField(v: std.json.Value, msg_active: []const u8, msg_type: []const u8) ?Rejection {
    switch (v) {
        .null => return null,
        else => if (parseJsonI64(v)) |n| {
            if (n > 0) return .{ .msg = msg_active };
            return null;
        } else return .{ .msg = msg_type },
    }
}

fn validateDisabledBoolField(v: std.json.Value, msg: []const u8) ?Rejection {
    switch (v) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = msg } else return null,
        else => return .{ .msg = msg },
    }
}

fn validateThinkingObjectDisabled(tv: std.json.Value) ?Rejection {
    switch (tv) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" } else return null,
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (std.ascii.eqlIgnoreCase(trimmed, "disabled") or std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off")) {
                return null;
            }
            return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
        },
        .object => |to| {
            const tt_opt = to.get("type");
            const en_opt = to.get("enabled");
            if (tt_opt == null and en_opt == null) {
                return .{ .msg = "'thinking' object must explicitly disable thinking when hydrating a MongrelKV page" };
            }
            if (tt_opt) |tt| {
                if (tt != .string) return .{ .msg = "Thinking mode type must be disabled when hydrating a MongrelKV page" };
                if (!std.ascii.eqlIgnoreCase(tt.string, "disabled") and !std.ascii.eqlIgnoreCase(tt.string, "none") and !std.ascii.eqlIgnoreCase(tt.string, "off")) {
                    return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
                }
            }
            if (en_opt) |en| {
                if (validateDisabledBoolField(en, "'thinking.enabled' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (to.get("enable")) |en| {
                if (validateDisabledBoolField(en, "'thinking.enable' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (to.get("budget_tokens")) |bt| {
                if (validateDisabledBudgetField(bt, "'thinking.budget_tokens' must be <= 0 when hydrating a MongrelKV page", "'thinking.budget_tokens' must be an integer when hydrating a MongrelKV page")) |r| return r;
            }
            return null;
        },
        else => return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" },
    }
}

fn validateThinkingControlsDisabled(root: std.json.ObjectMap) ?Rejection {
    if (root.get("enable_thinking")) |et| {
        if (validateDisabledBoolField(et, "'enable_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
    }
    if (root.get("chat_template_kwargs")) |ctk| switch (ctk) {
        .null => {},
        .object => |co| {
            if (co.get("enable_thinking")) |et| {
                if (validateDisabledBoolField(et, "'chat_template_kwargs.enable_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (co.get("preserve_thinking")) |pt| {
                if (validateDisabledBoolField(pt, "'chat_template_kwargs.preserve_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (co.get("thinking")) |tv| {
                if (validateThinkingObjectDisabled(tv)) |r| return r;
            }
            inline for (.{ "reasoning_effort", "effort" }) |ek| {
                if (co.get(ek)) |re| {
                    if (isActiveReasoningEffort(re)) return .{ .msg = "'chat_template_kwargs' effort control must be disabled when hydrating a MongrelKV page" };
                }
            }
            inline for (.{ "thinking_budget", "thinking_budget_tokens", "reasoning_budget", "reasoning_budget_tokens", "max_thinking_tokens", "budget_tokens" }) |bk| {
                if (co.get(bk)) |bv| {
                    if (validateDisabledBudgetField(bv, "Thinking/reasoning budget in 'chat_template_kwargs' must be <= 0 when hydrating a MongrelKV page", "Thinking/reasoning budget in 'chat_template_kwargs' must be an integer when hydrating a MongrelKV page")) |r| return r;
                }
            }
        },
        else => return .{ .msg = "'chat_template_kwargs' must be an object when hydrating a MongrelKV page" },
    };
    if (root.get("thinking")) |tv| {
        if (validateThinkingObjectDisabled(tv)) |r| return r;
    }
    if (root.get("reasoning")) |rv| switch (rv) {
        .null => {},
        .object => |ro| {
            if (ro.get("enabled")) |en| {
                if (validateDisabledBoolField(en, "'reasoning.enabled' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (ro.get("effort")) |re| {
                if (isActiveReasoningEffort(re)) return .{ .msg = "'reasoning.effort' must be disabled when hydrating a MongrelKV page" };
            }
            inline for (.{ "budget_tokens", "max_tokens" }) |bk| {
                if (ro.get(bk)) |bv| {
                    if (validateDisabledBudgetField(bv, "'reasoning' token budget must be <= 0 when hydrating a MongrelKV page", "'reasoning' token budget must be an integer when hydrating a MongrelKV page")) |r| return r;
                }
            }
        },
        else => return .{ .msg = "'reasoning' must be an object when hydrating a MongrelKV page" },
    };
    if (root.get("output_config")) |oc| switch (oc) {
        .null => {},
        .object => |oo| {
            if (oo.get("effort")) |ef| {
                if (isActiveReasoningEffort(ef)) return .{ .msg = "'output_config.effort' must be disabled when hydrating a MongrelKV page" };
            }
        },
        else => return .{ .msg = "'output_config' must be an object when hydrating a MongrelKV page" },
    };
    inline for (.{ "reasoning_effort", "effort" }) |ek| {
        if (root.get(ek)) |re| {
            if (isActiveReasoningEffort(re)) return .{ .msg = "Reasoning effort must be disabled when hydrating a MongrelKV page" };
        }
    }
    inline for (.{ "reasoning_budget_tokens", "reasoning_budget", "thinking_budget", "thinking_budget_tokens", "max_thinking_tokens", "budget_tokens" }) |bk| {
        if (root.get(bk)) |bv| {
            if (validateDisabledBudgetField(bv, "Thinking/reasoning token budget must be <= 0 when hydrating a MongrelKV page", "Thinking/reasoning token budget must be an integer when hydrating a MongrelKV page")) |r| return r;
        }
    }
    return null;
}

fn isActiveReasoningEffort(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .string => |s| blk: {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) break :blk false;
            if (std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off")) break :blk false;
            break :blk true;
        },
        else => true,
    };
}

fn parseJsonI64(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .number_string => |s| std.fmt.parseInt(i64, s, 10) catch null,
        else => null,
    };
}
