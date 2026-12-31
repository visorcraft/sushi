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
    /// Opt-in immutable path cache (default `false` — mutable paths stay 100% TOCTOU-safe).
    immutable_page_cache: bool = false,
    /// Optional explicit wall-clock Unix epoch seconds for deterministic `[valid_from_ts, valid_to_ts]` tests.
    current_unix_ts: ?i64 = null,
    max_inline_bytes: usize = security.MAX_PAGE_BYTES,

    pub fn deinit(self: *LaunchConfig) void {
        if (self.hmac_key) |k| std.crypto.secureZero(u8, k);
        self.arena.deinit();
    }
};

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

pub const AdmissionCacheStats = struct {
    digest_hits: u64 = 0,
    immutable_hits: u64 = 0,
    stage_misses: u64 = 0,
    disk_reads: u64 = 0,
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
    tenant_hash: u64,

    fn eql(a: *const DigestCacheKey, b: *const DigestCacheKey) bool {
        return a.page_crc32 == b.page_crc32 and
            a.has_manifest_sha == b.has_manifest_sha and
            a.has_raw_sha == b.has_raw_sha and
            a.geo_hash == b.geo_hash and
            a.pos_offset == b.pos_offset and
            a.captured_token_origin == b.captured_token_origin and
            a.tenant_hash == b.tenant_hash and
            std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
            (!a.has_manifest_sha or std.mem.eql(u8, &a.manifest_sha256, &b.manifest_sha256)) and
            (!a.has_raw_sha or std.mem.eql(u8, &a.raw_sha256, &b.raw_sha256));
    }
};

const DigestCacheEntry = struct {
    key: DigestCacheKey,
    staged: page_mod.StagedHydration,
    bytes: usize,
    last_used: u64,
};

const ImmutableCacheKey = struct {
    path_hash: u64,
    path_len: usize,
    allowed_dirs_hash: u64,
    hmac_key_hash: u64,
    geo_hash: u64,
    pos_offset: u32,
    tenant_hash: u64,
    generation: u64,

    fn eql(a: *const ImmutableCacheKey, b: *const ImmutableCacheKey) bool {
        return a.path_hash == b.path_hash and
            a.path_len == b.path_len and
            a.allowed_dirs_hash == b.allowed_dirs_hash and
            a.hmac_key_hash == b.hmac_key_hash and
            a.geo_hash == b.geo_hash and
            a.pos_offset == b.pos_offset and
            a.tenant_hash == b.tenant_hash and
            a.generation == b.generation;
    }
};

const ImmutableCacheEntry = struct {
    key: ImmutableCacheKey,
    req_path: []u8,
    prov: CachedProvenance,
    staged: page_mod.StagedHydration,
    bytes: usize,
    last_used: u64,
};

const PageAdmissionCache = struct {
    mu: std.atomic.Mutex = .unlocked,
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

    fn lookupDigestClone(self: *PageAdmissionCache, allocator: std.mem.Allocator, key: *const DigestCacheKey) !?page_mod.StagedHydration {
        self.lock();
        defer self.mu.unlock();
        for (self.digest_entries.items) |*e| {
            if (!e.key.eql(key)) continue;
            self.clock += 1;
            e.last_used = self.clock;
            self.stats.digest_hits += 1;
            return try e.staged.clone(allocator);
        }
        return null;
    }

    fn insertDigest(self: *PageAdmissionCache, key: DigestCacheKey, src: *const page_mod.StagedHydration) void {
        const bytes = src.estimateMemoryBytes();
        if (bytes == 0 or bytes > DEFAULT_ADMISSION_CACHE_MAX_BYTES) return;
        const a = std.heap.c_allocator;
        var cloned = src.clone(a) catch return;
        var stored = false;
        defer if (!stored) cloned.deinit();

        self.lock();
        defer self.mu.unlock();
        for (self.digest_entries.items, 0..) |*e, idx| {
            if (e.key.eql(&key)) {
                self.digest_bytes -|= e.bytes;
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
            victim.staged.deinit();
        }
        self.clock += 1;
        self.digest_entries.append(a, .{
            .key = key,
            .staged = cloned,
            .bytes = bytes,
            .last_used = self.clock,
        }) catch return;
        self.digest_bytes += bytes;
        stored = true;
    }

    fn lookupImmutableClone(
        self: *PageAdmissionCache,
        allocator: std.mem.Allocator,
        key: *const ImmutableCacheKey,
        req_path: []const u8,
    ) !?struct { prov: CachedProvenance, staged: page_mod.StagedHydration } {
        self.lock();
        defer self.mu.unlock();
        for (self.immutable_entries.items) |*e| {
            if (!e.key.eql(key) or !std.mem.eql(u8, e.req_path, req_path)) continue;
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
        req_path: []const u8,
        prov: CachedProvenance,
        src: *const page_mod.StagedHydration,
    ) void {
        const bytes = src.estimateMemoryBytes() +| req_path.len;
        if (bytes == 0 or bytes > DEFAULT_ADMISSION_CACHE_MAX_BYTES) return;
        const a = std.heap.c_allocator;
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
            if (e.key.eql(&key) and std.mem.eql(u8, e.req_path, req_path)) {
                self.immutable_bytes -|= e.bytes;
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
            a.free(victim.req_path);
            victim.staged.deinit();
        }
        self.clock += 1;
        self.immutable_entries.append(a, .{
            .key = key,
            .req_path = path_dup,
            .prov = prov,
            .staged = cloned,
            .bytes = bytes,
            .last_used = self.clock,
        }) catch return;
        self.immutable_bytes += bytes;
        path_owned = false;
        stored = true;
    }

    fn invalidateImmutable(self: *PageAdmissionCache) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        self.immutable_generation +%= 1;
        if (self.immutable_generation == 0) self.immutable_generation = 1;
        for (self.immutable_entries.items) |*e| {
            a.free(e.req_path);
            e.staged.deinit();
        }
        self.immutable_entries.clearAndFree(a);
        self.immutable_bytes = 0;
    }

    fn clearAll(self: *PageAdmissionCache) void {
        const a = std.heap.c_allocator;
        self.lock();
        defer self.mu.unlock();
        self.immutable_generation +%= 1;
        if (self.immutable_generation == 0) self.immutable_generation = 1;
        for (self.digest_entries.items) |*e| e.staged.deinit();
        self.digest_entries.clearAndFree(a);
        self.digest_bytes = 0;
        for (self.immutable_entries.items) |*e| {
            a.free(e.req_path);
            e.staged.deinit();
        }
        self.immutable_entries.clearAndFree(a);
        self.immutable_bytes = 0;
        self.stats = .{};
    }

    fn snapshotStats(self: *PageAdmissionCache) AdmissionCacheStats {
        self.lock();
        defer self.mu.unlock();
        return self.stats;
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

fn hashAllowedDirs(dirs: []const []const u8) u64 {
    var h = std.hash.Wyhash.init(0x5355_5348_4944_4952);
    hashU64(&h, dirs.len);
    for (dirs) |d| {
        hashU64(&h, d.len);
        h.update(d);
    }
    return h.final();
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
};

/// Ownership-tracked staged page + scheduler-pinned integrity digests carried from HTTP validation to the scheduler slot.
pub const PreparedRequest = struct {
    allocator: std.mem.Allocator,
    staged: page_mod.StagedHydration,
    pinned_sha256: [64]u8,
    pinned_crc32: u32,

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

    const immutable_cache_on = if (launch_cfg) |lc| lc.immutable_page_cache else false;
    const geo_hash = computeGeometryHash(geo);
    const tenant_hash = std.hash.Wyhash.hash(0x5355_5348_4954_4e54, tenant_id);

    // Opt-in immutable path cache (disabled by default): skips confined disk read + SHA-256 on
    // warm hits while re-enforcing every per-request security, provenance, and temporal invariant.
    var imm_key_opt: ?ImmutableCacheKey = null;
    if (immutable_cache_on) if (req_page) |pv| {
        if (pv != .string or pv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        }
        const hmac_hash: u64 = if (policy.hmac_key) |k| std.hash.Wyhash.hash(0x5355_5348_4948_4d43, k) else 0;
        const imm_key: ImmutableCacheKey = .{
            .path_hash = std.hash.Wyhash.hash(0x5355_5348_4950_4154, pv.string),
            .path_len = pv.string.len,
            .allowed_dirs_hash = hashAllowedDirs(policy.allowed_dirs),
            .hmac_key_hash = hmac_hash,
            .geo_hash = geo_hash,
            .pos_offset = pos_offset,
            .tenant_hash = tenant_hash,
            .generation = g_admission_cache.currentImmutableGeneration(),
        };
        imm_key_opt = imm_key;
        const hit_opt = g_admission_cache.lookupImmutableClone(allocator, &imm_key, pv.string) catch
            return .{ .msg = "Out of memory staging MongrelKV page" };
        if (hit_opt) |hit_val| {
            var staged_hit = hit_val.staged;
            errdefer staged_hit.deinit();
            if (verifyCachedProvenance(allocator, &hit_val.prov, policy, root, is_completions)) |rej| {
                staged_hit.deinit();
                return rej;
            }
            const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
            prep.* = .{
                .allocator = allocator,
                .staged = staged_hit,
                .pinned_sha256 = hit_val.prov.sha256_hex,
                .pinned_crc32 = hit_val.prov.crc32,
            };
            out_prepared.* = prep;
            return null;
        }
    };

    var verified = if (req_page) |pv| blk: {
        if (pv != .string or pv.string.len == 0) {
            return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        }
        g_admission_cache.noteDiskRead();
        break :blk security.loadConfinedPage(allocator, pv.string, policy) catch |err| {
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
        break :blk security.loadInlinePageBase64(allocator, bv.string, mjson, null, policy) catch |err| {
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
        .tenant_hash = tenant_hash,
    };

    var staged = if (g_admission_cache.lookupDigestClone(allocator, &digest_key) catch
        return .{ .msg = "Out of memory staging MongrelKV page" }) |cached_staged|
        cached_staged
    else blk: {
        g_admission_cache.noteStageMiss();
        const fresh = page_mod.stageVerifiedPage(allocator, &verified, geo, .{
            .pos_offset = pos_offset,
            .tenant_id = tenant_id,
        }) catch |err| {
            return .{ .msg = hydrateErrorMessage(err) };
        };
        g_admission_cache.insertDigest(digest_key, &fresh);
        break :blk fresh;
    };
    errdefer staged.deinit();

    if (imm_key_opt) |imm_key| if (req_page) |pv| {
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
        g_admission_cache.insertImmutable(imm_key, pv.string, prov, &staged);
    };

    const prep = allocator.create(PreparedRequest) catch return .{ .msg = "Out of memory staging MongrelKV page" };
    prep.* = .{
        .allocator = allocator,
        .staged = staged,
        .pinned_sha256 = verified.sha256_hex,
        .pinned_crc32 = verified.crc32,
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
        error.SizeLimitExceeded => "MongrelKV page or manifest exceeds the 256 MiB / 4 MiB ceiling",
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
