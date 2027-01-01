//! Fail-closed MongrelKV security, manifest provenance, confined POSIX loading,
//! RFC 2104 HMAC-SHA256 verification, and prefix-cache isolation (`spec/SECURITY.md`).
//! Consumes the canonical C11 `mongrelkv.h` library directly (zero duplicated wire codec).

const std = @import("std");
const builtin = @import("builtin");
const mk = @import("mongrelkv_c");

pub const MAX_PAGE_BYTES: usize = @intCast(mk.MK_MAX_PAGE_BYTES);
pub const MAX_DECODED_BYTES: usize = @intCast(mk.MK_MAX_DECODED_BYTES);
pub const HARD_MAX_PAGE_BYTES: usize = @intCast(mk.MK_HARD_MAX_PAGE_BYTES);
pub const HARD_MAX_DECODED_BYTES: usize = @intCast(mk.MK_HARD_MAX_DECODED_BYTES);
pub const MAX_MANIFEST_BYTES: usize = @intCast(mk.MK_MAX_MANIFEST_BYTES);
pub const MONGRELKV_SALT_PREFIX = "mongrelkv:";
pub const STANDARD_ESCAPE_PREFIX = "standard:";
pub const BASE_FINGERPRINT_SCHEMA_V1 = "mindfall.base_vo_fingerprint.v1";
pub const BASE_FINGERPRINT_SCHEMA_V2 = "mindfall.base_vo_fingerprint.v2";
pub const BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json";

pub const SecurityError = error{
    DiskLoadingDisabled,
    InlineLoadingDisabled,
    InvalidPath,
    PathEscapesAllowlist,
    FileReadFailed,
    SizeLimitExceeded,
    InvalidByteLimitEnv,
    InvalidManifestJson,
    InvalidHmacKey,
    ManifestHmacMismatch,
    UnsignedClientManifest,
    EnableThinkingForbidden,
    InvalidBaseFingerprint,
    MissingRawSidecar,
    ContentHashMismatch,
    CombinedChecksumMismatch,
    Crc32Mismatch,
    PageSha256Mismatch,
    MissingManifestProvenance,
    SystemPromptSha256Mismatch,
    BaseFingerprintMismatch,
    OscarFoldedMismatch,
    HybridFingerprintMismatch,
    ExpiredOrNotYetValid,
    InvalidHexDigest,
    InvalidBase64,
    OutOfMemory,
};

pub const ByteCeilingKind = enum {
    blob,
    decoded,
};

pub const BlobCeilingSource = enum {
    page_limit,
    page_explicit_limit,
    inline_explicit_limit,
    inline_env_limit,
    inline_explicit_and_page_explicit_limits,
    inline_explicit_and_page_env_limits,
    inline_env_and_page_explicit_limits,
    inline_env_and_page_env_limits,
};

/// Exact full-page byte ceiling diagnostic populated whenever a blob or decoded FP32 cap is exceeded.
pub const ByteCeilingExceeded = struct {
    kind: ByteCeilingKind,
    required_bytes: u64,
    limit_bytes: usize,
    hard_max_bytes: usize,
    blob_source: BlobCeilingSource = .page_limit,

    pub fn formatHint(self: ByteCeilingExceeded, buf: []u8) []const u8 {
        if (self.required_bytes > self.hard_max_bytes) {
            return std.fmt.bufPrint(
                buf,
                "exceeds hard maximum {d} bytes",
                .{self.hard_max_bytes},
            ) catch buf[0..0];
        }
        return switch (self.kind) {
            .blob => switch (self.blob_source) {
                .page_limit => std.fmt.bufPrint(
                    buf,
                    "set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .page_explicit_limit => std.fmt.bufPrint(
                    buf,
                    "pass max_page_bytes={d} to override",
                    .{self.required_bytes},
                ) catch buf[0..0],
                .inline_explicit_limit => std.fmt.bufPrint(
                    buf,
                    "pass max_inline_bytes={d} to override",
                    .{self.required_bytes},
                ) catch buf[0..0],
                .inline_env_limit => std.fmt.bufPrint(
                    buf,
                    "set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_inline_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_explicit_and_page_explicit_limits => std.fmt.bufPrint(
                    buf,
                    "pass max_inline_bytes={d} and max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_explicit_and_page_env_limits => std.fmt.bufPrint(
                    buf,
                    "pass max_inline_bytes={d} and either set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_env_and_page_explicit_limits => std.fmt.bufPrint(
                    buf,
                    "pass max_page_bytes={d} and either set MONGRELKV_MAX_BLOB_BYTES to at least {d} or pass max_inline_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
                .inline_env_and_page_env_limits => std.fmt.bufPrint(
                    buf,
                    "set MONGRELKV_MAX_BLOB_BYTES to at least {d}, or pass both max_inline_bytes={d} and max_page_bytes={d} to override",
                    .{ self.required_bytes, self.required_bytes, self.required_bytes },
                ) catch buf[0..0],
            },
            .decoded => std.fmt.bufPrint(
                buf,
                "set MONGRELKV_MAX_DECODED_BYTES to at least {d} or pass max_decoded_bytes={d} to override",
                .{ self.required_bytes, self.required_bytes },
            ) catch buf[0..0],
        };
    }

    pub fn formatMessage(self: ByteCeilingExceeded, buf: []u8) []const u8 {
        var hint_buf: [256]u8 = undefined;
        const hint = self.formatHint(&hint_buf);
        return switch (self.kind) {
            .blob => std.fmt.bufPrint(
                buf,
                "MongrelKV blob size {d} bytes exceeds limit {d} ({s})",
                .{ self.required_bytes, self.limit_bytes, hint },
            ) catch buf[0..0],
            .decoded => std.fmt.bufPrint(
                buf,
                "MongrelKV expanded FP32 size {d} bytes exceeds limit {d} ({s})",
                .{ self.required_bytes, self.limit_bytes, hint },
            ) catch buf[0..0],
        };
    }
};

/// Resolve effective serialized blob ceiling (`explicit` > `MONGRELKV_MAX_BLOB_BYTES` > `MAX_PAGE_BYTES`),
/// failing closed on invalid environment values or out-of-range explicit bounds.
pub fn resolveMaxBlobBytes(explicit: ?usize) SecurityError!usize {
    var env_limit: usize = 0;
    const st = mk.mk_resolve_max_page_bytes(&env_limit);
    if (st != mk.MK_OK) return error.InvalidByteLimitEnv;
    if (explicit) |v| {
        if (v == 0 or v > HARD_MAX_PAGE_BYTES) return error.SizeLimitExceeded;
        return v;
    }
    return env_limit;
}

/// Resolve effective expanded FP32 ceiling (`explicit` > `MONGRELKV_MAX_DECODED_BYTES` > `MAX_DECODED_BYTES`),
/// failing closed on invalid environment values or out-of-range explicit bounds.
pub fn resolveMaxDecodedBytes(explicit: ?usize) SecurityError!usize {
    var env_limit: usize = 0;
    const st = mk.mk_resolve_max_decoded_bytes(&env_limit);
    if (st != mk.MK_OK) return error.InvalidByteLimitEnv;
    if (explicit) |v| {
        if (v == 0 or v > HARD_MAX_DECODED_BYTES) return error.SizeLimitExceeded;
        return v;
    }
    return env_limit;
}

pub const FileStatIdentity = struct {
    dev: u64 = 0,
    ino: u64 = 0,
    size: u64 = 0,
    mtime_sec: i64 = 0,
    mtime_nsec: i64 = 0,
    ctime_sec: i64 = 0,
    ctime_nsec: i64 = 0,

    pub fn eql(a: FileStatIdentity, b: FileStatIdentity) bool {
        return a.dev == b.dev and
            a.ino == b.ino and
            a.size == b.size and
            a.mtime_sec == b.mtime_sec and
            a.mtime_nsec == b.mtime_nsec and
            a.ctime_sec == b.ctime_sec and
            a.ctime_nsec == b.ctime_nsec;
    }
};

pub const BundleStatIdentity = struct {
    page: FileStatIdentity,
    has_manifest: bool = false,
    manifest: FileStatIdentity = .{},
    has_raw: bool = false,
    raw: FileStatIdentity = .{},

    pub fn eql(a: BundleStatIdentity, b: BundleStatIdentity) bool {
        if (!a.page.eql(b.page)) return false;
        if (a.has_manifest != b.has_manifest) return false;
        if (a.has_manifest and !a.manifest.eql(b.manifest)) return false;
        if (a.has_raw != b.has_raw) return false;
        if (a.has_raw and !a.raw.eql(b.raw)) return false;
        return true;
    }
};

pub const ModelBaseFingerprint = struct {
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
};

pub const Policy = struct {
    allowed_dirs: []const []const u8 = &.{},
    allow_inline_pages: bool = false,
    max_page_bytes: ?usize = null,
    max_manifest_bytes: usize = MAX_MANIFEST_BYTES,
    max_inline_bytes: ?usize = null,
    hmac_key: ?[]const u8 = null,
    require_hmac: bool = false,
    expected_crc32: ?u32 = null,
    expected_sha256_hex: ?[]const u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    require_system_prompt_sha256: bool = false,
    expected_base_fingerprint: ?[]const u8 = null,
    require_base_fingerprint: bool = false,
    expected_is_oscar_rv_folded: ?bool = null,
    expected_model_fingerprint: ?[]const u8 = null,
    expected_tokenizer_fingerprint: ?[]const u8 = null,
    expected_adapter_fingerprint: ?[]const u8 = null,
    expected_prefix_token_sha256: ?[]const u8 = null,
    /// Optional explicit wall-clock Unix epoch seconds for `[valid_from_ts, valid_to_ts]` checks.
    /// When null, current wall-clock time is read whenever a manifest sets non-zero temporal bounds.
    current_unix_ts: ?i64 = null,
};

pub const BaseFingerprint = struct {
    schema: ?[]const u8 = null,
    base_model_name_or_path: ?[]const u8 = null,
    vo_basis_sha256: ?[]const u8 = null,
    is_oscar_rv_folded: ?bool = null,
    rotation_kind: ?[]const u8 = null,
    rotation_sha256: ?[]const u8 = null,
};

pub const ManifestInfo = struct {
    content_hash: ?[]const u8 = null,
    checksum: ?[]const u8 = null,
    payload_reference: ?[]const u8 = null,
    manifest_hmac_hex: ?[]const u8 = null,
    system_prompt_sha256: ?[]const u8 = null,
    model_fingerprint: ?[]const u8 = null,
    tokenizer_fingerprint: ?[]const u8 = null,
    adapter_fingerprint: ?[]const u8 = null,
    prefix_token_sha256: ?[]const u8 = null,
    captured_token_origin: ?u32 = null,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    enable_thinking: ?bool = null,
    base_fingerprint: ?BaseFingerprint = null,
};

pub const VerifiedPage = struct {
    bytes: []u8,
    crc32: u32,
    sha256_hex: [64]u8,
    has_manifest: bool = false,
    manifest_sha256: ?[64]u8 = null,
    raw_sha256: ?[64]u8 = null,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    captured_token_origin: u32 = 0,
    valid_from_ts: i64 = 0,
    valid_to_ts: i64 = 0,
    stable_bundle_id: ?BundleStatIdentity = null,

    pub fn deinit(self: *VerifiedPage, allocator: std.mem.Allocator) void {
        allocator.free(self.bytes);
        self.* = undefined;
    }
};

/// Current wall-clock Unix timestamp in seconds (fail-closed if unavailable or negative).
pub fn currentUnixTsSeconds() SecurityError!i64 {
    if (comptime builtin.os.tag == .windows) {
        const w = struct {
            extern "c" fn _time64(timer: ?*i64) i64;
        };
        const raw = w._time64(null);
        if (raw < 0) return error.ExpiredOrNotYetValid;
        return raw;
    }
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.REALTIME, &ts) != 0 or ts.sec < 0) return error.ExpiredOrNotYetValid;
    return @intCast(ts.sec);
}

/// Enforce `[valid_from_ts, valid_to_ts]` temporal bounds against `current_unix_ts` (or wall clock).
pub fn enforceValidityWindow(valid_from_ts: i64, valid_to_ts: i64, explicit_now_ts: ?i64) SecurityError!void {
    if (valid_to_ts > 0 and valid_from_ts > valid_to_ts) return error.ExpiredOrNotYetValid;
    if (explicit_now_ts == null and valid_from_ts == 0 and valid_to_ts == 0) return;
    const now_ts = explicit_now_ts orelse try currentUnixTsSeconds();
    if (now_ts < valid_from_ts) return error.ExpiredOrNotYetValid;
    if (valid_to_ts > 0 and now_ts > valid_to_ts) return error.ExpiredOrNotYetValid;
}

pub fn computeCrc32(data: []const u8) u32 {
    return std.hash.Crc32.hash(data);
}

pub fn computeSha256Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn computeCombinedChecksumHex(raw: []const u8, page: ?[]const u8) SecurityError![64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(raw);
    if (page) |p| {
        if (p.len > 0) {
            hasher.update(&.{0x01});
            hasher.update(p);
        } else {
            hasher.update(&.{0x00});
        }
    } else {
        hasher.update(&.{0x00});
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn ctEqHex32(a: []const u8, b: []const u8) SecurityError!bool {
    const trimmed_a = std.mem.trim(u8, a, " \t\r\n");
    const trimmed_b = std.mem.trim(u8, b, " \t\r\n");
    if (trimmed_a.len != 64 or trimmed_b.len != 64) return error.InvalidHexDigest;
    var da: [32]u8 = undefined;
    var db: [32]u8 = undefined;
    var ha: [65]u8 = undefined;
    var hb: [65]u8 = undefined;
    @memcpy(ha[0..64], trimmed_a);
    ha[64] = 0;
    @memcpy(hb[0..64], trimmed_b);
    hb[64] = 0;
    if (mk.mk_hex_decode_32(&ha, &da) != mk.MK_OK) return error.InvalidHexDigest;
    if (mk.mk_hex_decode_32(&hb, &db) != mk.MK_OK) return error.InvalidHexDigest;
    return mk.mk_ct_eq(&da, &db, 32) != 0;
}

pub fn normalizeHex64(input: []const u8) SecurityError![64]u8 {
    const trimmed = std.mem.trim(u8, input, " \t\r\n");
    if (trimmed.len != 64) return error.InvalidHexDigest;
    var raw: [32]u8 = undefined;
    var z: [65]u8 = undefined;
    @memcpy(z[0..64], trimmed);
    z[64] = 0;
    if (mk.mk_hex_decode_32(&z, &raw) != mk.MK_OK) return error.InvalidHexDigest;
    var hex_buf: [65]u8 = undefined;
    mk.mk_hex_encode(&raw, 32, &hex_buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, hex_buf[0..64]);
    return out;
}

/// Syntax-level path validation before handing off to `mk_read_file_confined`.
pub fn validatePathSyntax(path: []const u8) SecurityError!void {
    if (path.len == 0) return error.InvalidPath;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
    if (path[0] == '~') return error.InvalidPath;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..")) return error.PathEscapesAllowlist;
    }
}

pub const ConfinedRead = struct {
    bytes: []u8,
    root_dir: []const u8,
};

const ConfinedParent = struct {
    dir_fd: std.posix.fd_t,
    leaf_buf: [256]u8,
    leaf_len: usize,

    fn leafZ(self: *const ConfinedParent) [*:0]const u8 {
        return @ptrCast(self.leaf_buf[0..self.leaf_len :0].ptr);
    }

    fn leafSlice(self: *const ConfinedParent) []const u8 {
        return self.leaf_buf[0..self.leaf_len];
    }

    fn close(self: *ConfinedParent) void {
        _ = std.c.close(self.dir_fd);
        self.dir_fd = -1;
    }
};

fn errnoVal() c_int {
    return std.c._errno().*;
}

fn statFdIdentity(
    fd: std.posix.fd_t,
    max_bytes_opt: ?usize,
    is_blob_ceiling: bool,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!FileStatIdentity {
    if (comptime builtin.os.tag == .windows) return error.FileReadFailed;
    if (comptime builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(
            fd,
            "",
            std.os.linux.AT.EMPTY_PATH,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true, .MTIME = true, .CTIME = true },
            &stx,
        ) != 0) {
            return error.FileReadFailed;
        }
        if (!stx.mask.TYPE or !stx.mask.INO or !stx.mask.SIZE or !stx.mask.MTIME or !stx.mask.CTIME) {
            return error.FileReadFailed;
        }
        if ((@as(u32, stx.mode) & std.posix.S.IFMT) != std.posix.S.IFREG) {
            return error.PathEscapesAllowlist;
        }
        if (max_bytes_opt) |max_bytes| {
            if (stx.size > max_bytes) {
                if (is_blob_ceiling) if (ceiling_out) |ce| {
                    ce.* = .{
                        .kind = .blob,
                        .required_bytes = stx.size,
                        .limit_bytes = max_bytes,
                        .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                    };
                };
                return error.SizeLimitExceeded;
            }
        }
        return .{
            .dev = (@as(u64, stx.dev_major) << 32) | @as(u64, stx.dev_minor),
            .ino = stx.ino,
            .size = stx.size,
            .mtime_sec = stx.mtime.sec,
            .mtime_nsec = stx.mtime.nsec,
            .ctime_sec = stx.ctime.sec,
            .ctime_nsec = stx.ctime.nsec,
        };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
        if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) {
            return error.PathEscapesAllowlist;
        }
        if (st.size < 0) return error.FileReadFailed;
        const size_u64: u64 = @intCast(st.size);
        if (max_bytes_opt) |max_bytes| {
            if (size_u64 > max_bytes) {
                if (is_blob_ceiling) if (ceiling_out) |ce| {
                    ce.* = .{
                        .kind = .blob,
                        .required_bytes = size_u64,
                        .limit_bytes = max_bytes,
                        .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                    };
                };
                return error.SizeLimitExceeded;
            }
        }
        const dev_u64: u64 = switch (@typeInfo(@TypeOf(st.dev))) {
            .int => |info| if (info.signedness == .signed)
                @as(u64, @as(std.meta.Int(.unsigned, info.bits), @bitCast(st.dev)))
            else
                @as(u64, st.dev),
            else => @compileError("unexpected st.dev type"),
        };
        const mt = st.mtime();
        const ct = st.ctime();
        return .{
            .dev = dev_u64,
            .ino = @intCast(st.ino),
            .size = size_u64,
            .mtime_sec = @intCast(mt.sec),
            .mtime_nsec = @intCast(mt.nsec),
            .ctime_sec = @intCast(ct.sec),
            .ctime_nsec = @intCast(ct.nsec),
        };
    }
}

fn statFd(fd: std.posix.fd_t) SecurityError!struct { mode: u32, size: u64 } {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true, .SIZE = true }, &stx) != 0) {
            return error.FileReadFailed;
        }
        return .{ .mode = @intCast(stx.mode), .size = stx.size };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
        if (st.size < 0) return error.FileReadFailed;
        return .{ .mode = @intCast(st.mode), .size = @intCast(st.size) };
    }
}

/// Resolve `req_path` strictly under `allowed_dir` using descriptor-pinned `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`
/// so symlinks, `..`, `~`, `\`, and path escapes fail closed without TOCTOU races.
fn openConfinedParentDirFd(
    allocator: std.mem.Allocator,
    allowed_dir: []const u8,
    req_path: []const u8,
) SecurityError!ConfinedParent {
    if (comptime builtin.os.tag == .windows) return error.FileReadFailed;
    if (allowed_dir.len == 0 or req_path.len == 0) return error.InvalidPath;
    if (std.mem.indexOfScalar(u8, allowed_dir, 0) != null or std.mem.indexOfScalar(u8, req_path, 0) != null) {
        return error.InvalidPath;
    }
    if (req_path[0] == '~' or std.mem.indexOfScalar(u8, req_path, '\\') != null or req_path[req_path.len - 1] == '/') {
        return error.PathEscapesAllowlist;
    }

    const root_z = allocator.dupeSentinel(u8, allowed_dir, 0) catch return error.OutOfMemory;
    defer allocator.free(root_z);

    var dir_fd = std.c.open(root_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (dir_fd < 0) {
        const e = errnoVal();
        if (e == @backingInt(std.c.E.NOTDIR) or e == @backingInt(std.c.E.ACCES) or e == @backingInt(std.c.E.LOOP)) {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    errdefer if (dir_fd >= 0) {
        _ = std.c.close(dir_fd);
    };

    const root_st = try statFd(dir_fd);
    if ((root_st.mode & std.posix.S.IFMT) != std.posix.S.IFDIR) {
        return error.PathEscapesAllowlist;
    }

    var rel: ?[]const u8 = null;
    if (req_path[0] == '/') {
        var raw_root_len = allowed_dir.len;
        while (raw_root_len > 1 and allowed_dir[raw_root_len - 1] == '/') : (raw_root_len -= 1) {}
        if (raw_root_len == 1 and allowed_dir[0] == '/') {
            rel = req_path[1..];
        } else if (allowed_dir[0] == '/' and
            req_path.len > raw_root_len and
            std.mem.eql(u8, req_path[0..raw_root_len], allowed_dir[0..raw_root_len]) and
            req_path[raw_root_len] == '/')
        {
            rel = req_path[raw_root_len + 1 ..];
        } else {
            var resolved_buf: [std.fs.max_path_bytes]u8 = undefined;
            if (std.c.realpath(root_z.ptr, &resolved_buf)) |rp| {
                const canon_full = std.mem.span(rp);
                var canon_len = canon_full.len;
                while (canon_len > 1 and canon_full[canon_len - 1] == '/') : (canon_len -= 1) {}
                if (canon_len == 1 and canon_full[0] == '/') {
                    rel = req_path[1..];
                } else if (req_path.len > canon_len and
                    std.mem.eql(u8, req_path[0..canon_len], canon_full[0..canon_len]) and
                    req_path[canon_len] == '/')
                {
                    rel = req_path[canon_len + 1 ..];
                }
            }
        }
        if (rel == null or rel.?.len == 0) return error.PathEscapesAllowlist;
    } else {
        rel = req_path;
    }

    var p = rel.?;
    while (p.len > 0) {
        const slash_opt = std.mem.indexOfScalar(u8, p, '/');
        const comp = if (slash_opt) |idx| p[0..idx] else p;
        const is_last = slash_opt == null;

        if (comp.len == 0 or comp.len >= 256) return error.PathEscapesAllowlist;
        if (std.mem.eql(u8, comp, ".") or std.mem.eql(u8, comp, "..")) return error.PathEscapesAllowlist;

        var comp_buf: [256]u8 = undefined;
        @memcpy(comp_buf[0..comp.len], comp);
        comp_buf[comp.len] = 0;

        if (!is_last) {
            const comp_z: [*:0]const u8 = @ptrCast(comp_buf[0..comp.len :0].ptr);
            const next_fd = std.c.openat(
                dir_fd,
                comp_z,
                .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
                @as(std.c.mode_t, 0),
            );
            if (next_fd < 0) {
                const e = errnoVal();
                if (e == @backingInt(std.c.E.LOOP) or e == @backingInt(std.c.E.NOTDIR) or e == @backingInt(std.c.E.ACCES)) {
                    return error.PathEscapesAllowlist;
                }
                return error.FileReadFailed;
            }
            _ = std.c.close(dir_fd);
            dir_fd = next_fd;
            p = p[slash_opt.? + 1 ..];
            if (p.len == 0) return error.PathEscapesAllowlist;
        } else {
            const out_fd = dir_fd;
            dir_fd = -1;
            return .{
                .dir_fd = out_fd,
                .leaf_buf = comp_buf,
                .leaf_len = comp.len,
            };
        }
    }
    return error.PathEscapesAllowlist;
}

/// Open a leaf inside pinned `dir_fd` with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
/// and fstat the open fd (`S_ISREG`, live readability, `max_bytes`) without reading contents.
fn statConfinedLeafFd(
    dir_fd: std.posix.fd_t,
    leaf_z: [*:0]const u8,
    max_bytes: usize,
    optional: bool,
    is_blob_ceiling: bool,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!?FileStatIdentity {
    if (max_bytes == 0 or max_bytes > HARD_MAX_PAGE_BYTES) return error.SizeLimitExceeded;

    const leaf_fd = std.c.openat(
        dir_fd,
        leaf_z,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        @as(std.c.mode_t, 0),
    );
    if (leaf_fd < 0) {
        const e = errnoVal();
        if (optional and e == @backingInt(std.c.E.NOENT)) return null;
        if (e == @backingInt(std.c.E.LOOP) or
            e == @backingInt(std.c.E.ACCES) or
            e == @backingInt(std.c.E.PERM) or
            e == @backingInt(std.c.E.ISDIR) or
            e == @backingInt(std.c.E.NOTDIR) or
            e == @backingInt(std.c.E.NXIO) or
            e == @backingInt(std.c.E.OPNOTSUPP))
        {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    defer _ = std.c.close(leaf_fd);
    return try statFdIdentity(leaf_fd, max_bytes, is_blob_ceiling, ceiling_out);
}

const LeafReadWithId = struct {
    bytes: []u8,
    stable_id: ?FileStatIdentity,
};

/// Read a single leaf directly into a Zig-owned slice from pinned `dir_fd` using
/// `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, pre/post `fstat` stability checks,
/// `S_ISREG` verification, and strict `max_bytes` cap.
fn readConfinedLeafFdWithId(
    allocator: std.mem.Allocator,
    dir_fd: std.posix.fd_t,
    leaf_z: [*:0]const u8,
    max_bytes: usize,
    optional: bool,
    is_blob_ceiling: bool,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!?LeafReadWithId {
    if (max_bytes == 0 or max_bytes > HARD_MAX_PAGE_BYTES) return error.SizeLimitExceeded;

    const leaf_fd = std.c.openat(
        dir_fd,
        leaf_z,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        @as(std.c.mode_t, 0),
    );
    if (leaf_fd < 0) {
        const e = errnoVal();
        if (optional and e == @backingInt(std.c.E.NOENT)) return null;
        if (e == @backingInt(std.c.E.LOOP) or
            e == @backingInt(std.c.E.ACCES) or
            e == @backingInt(std.c.E.PERM) or
            e == @backingInt(std.c.E.ISDIR) or
            e == @backingInt(std.c.E.NOTDIR) or
            e == @backingInt(std.c.E.NXIO) or
            e == @backingInt(std.c.E.OPNOTSUPP))
        {
            return error.PathEscapesAllowlist;
        }
        return error.FileReadFailed;
    }
    defer _ = std.c.close(leaf_fd);

    const id_pre = try statFdIdentity(leaf_fd, max_bytes, is_blob_ceiling, ceiling_out);

    const init_cap: usize = @intCast(id_pre.size);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    if (init_cap > 0) {
        list.ensureTotalCapacityPrecise(allocator, init_cap) catch return error.OutOfMemory;
        list.items.len = init_cap;
        var total: usize = 0;
        while (total < init_cap) {
            const n = std.c.read(leaf_fd, list.items[total..].ptr, init_cap - total);
            if (n < 0) {
                if (errnoVal() == @backingInt(std.c.E.INTR)) continue;
                return error.FileReadFailed;
            }
            if (n == 0) {
                list.items.len = total;
                break;
            }
            total += @intCast(n);
        }
    }

    // Verify EOF (or capture concurrent growth up to `max_bytes`, rejecting overflow fail-closed).
    if (list.items.len == init_cap) {
        var tail: [16384]u8 = undefined;
        while (true) {
            const n = std.c.read(leaf_fd, &tail, tail.len);
            if (n < 0) {
                if (errnoVal() == @backingInt(std.c.E.INTR)) continue;
                return error.FileReadFailed;
            }
            if (n == 0) break;
            const got: usize = @intCast(n);
            if (got > max_bytes - list.items.len) {
                if (is_blob_ceiling) if (ceiling_out) |ce| {
                    const observed: u64 = @as(u64, list.items.len) + @as(u64, got);
                    if (statFdIdentity(leaf_fd, null, false, null)) |post| {
                        ce.* = .{
                            .kind = .blob,
                            .required_bytes = @max(observed, post.size),
                            .limit_bytes = max_bytes,
                            .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                        };
                    } else |_| {}
                };
                return error.SizeLimitExceeded;
            }
            list.appendSlice(allocator, tail[0..got]) catch return error.OutOfMemory;
        }
    }

    const id_post_opt: ?FileStatIdentity = statFdIdentity(leaf_fd, max_bytes, false, null) catch null;
    const bytes = list.toOwnedSlice(allocator) catch return error.OutOfMemory;
    const stable_id: ?FileStatIdentity = if (id_post_opt) |id_post|
        if (id_pre.eql(id_post) and bytes.len == id_post.size) id_post else null
    else
        null;
    return .{ .bytes = bytes, .stable_id = stable_id };
}

fn readConfinedLeafFd(
    allocator: std.mem.Allocator,
    dir_fd: std.posix.fd_t,
    leaf_z: [*:0]const u8,
    max_bytes: usize,
    optional: bool,
) SecurityError!?[]u8 {
    const res = try readConfinedLeafFdWithId(allocator, dir_fd, leaf_z, max_bytes, optional, false, null);
    return if (res) |r| r.bytes else null;
}

/// Confined POSIX regular-file reader directly into a Zig-owned slice (zero extra copy).
/// Enforces opt-in allowlist, component-wise symlink rejection, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`,
/// `fstat` `S_ISREG` verification (rejecting FIFOs without hanging), and `max_bytes`.
pub fn readFileConfined(
    allocator: std.mem.Allocator,
    allowed_dirs: []const []const u8,
    req_path: []const u8,
    max_bytes: usize,
) SecurityError!ConfinedRead {
    if (allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);

    var last_err: SecurityError = error.PathEscapesAllowlist;
    for (allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;
        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.PathEscapesAllowlist => last_err = error.PathEscapesAllowlist,
                error.FileReadFailed => {
                    if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
                },
                else => last_err = err,
            }
            continue;
        };
        defer parent.close();

        const bytes_opt = readConfinedLeafFd(allocator, parent.dir_fd, parent.leafZ(), max_bytes, false) catch |err| {
            switch (err) {
                error.SizeLimitExceeded => return error.SizeLimitExceeded,
                error.OutOfMemory => return error.OutOfMemory,
                error.PathEscapesAllowlist => last_err = error.PathEscapesAllowlist,
                error.FileReadFailed => {
                    if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
                },
                else => last_err = err,
            }
            continue;
        };
        return .{ .bytes = bytes_opt.?, .root_dir = root };
    }
    return last_err;
}

fn tryReadConfinedSibling(
    allocator: std.mem.Allocator,
    root_dir: []const u8,
    sibling_rel: []const u8,
    max_bytes: usize,
) SecurityError!?[]u8 {
    try validatePathSyntax(sibling_rel);
    var parent = openConfinedParentDirFd(allocator, root_dir, sibling_rel) catch |err| {
        if (err == error.FileReadFailed) return null;
        return err;
    };
    defer parent.close();
    return readConfinedLeafFd(allocator, parent.dir_fd, parent.leafZ(), max_bytes, true);
}

/// Strictly parse `base_fingerprint` JSON object (`spec/SECURITY.md` §2.2).
/// Enforces closed schema (rejects unknown keys), rejects non-boolean `is_oscar_rv_folded`,
/// and validates schemas and hex digests.
pub fn parseBaseFingerprintObject(obj: std.json.ObjectMap) SecurityError!BaseFingerprint {
    var it = obj.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        var ok = false;
        inline for (.{
            "schema",             "base_model_name_or_path", "vo_basis_sha256",
            "is_oscar_rv_folded", "rotation_kind",           "rotation_layers",
            "rotation_sha256",
        }) |allowed| {
            if (std.mem.eql(u8, k, allowed)) {
                ok = true;
                break;
            }
        }
        if (!ok) return error.InvalidBaseFingerprint;
    }
    var out: BaseFingerprint = .{};
    if (obj.get("schema")) |v| switch (v) {
        .null => {},
        .string => |s| {
            if (!std.mem.eql(u8, s, BASE_FINGERPRINT_SCHEMA_V1) and !std.mem.eql(u8, s, BASE_FINGERPRINT_SCHEMA_V2)) {
                return error.InvalidBaseFingerprint;
            }
            out.schema = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("base_model_name_or_path")) |v| switch (v) {
        .null => {},
        .string => |s| out.base_model_name_or_path = s,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("vo_basis_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            out.vo_basis_sha256 = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("is_oscar_rv_folded")) |v| switch (v) {
        .null => {},
        .bool => |b| out.is_oscar_rv_folded = b,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_kind")) |v| switch (v) {
        .null => {},
        .string => |s| out.rotation_kind = s,
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_layers")) |v| switch (v) {
        .null => {},
        .array => |arr| {
            for (arr.items) |elem| {
                if (elem != .integer) return error.InvalidBaseFingerprint;
                _ = std.math.cast(u32, elem.integer) orelse return error.InvalidBaseFingerprint;
            }
        },
        else => return error.InvalidBaseFingerprint,
    };
    if (obj.get("rotation_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            out.rotation_sha256 = s;
        },
        else => return error.InvalidBaseFingerprint,
    };
    return out;
}

/// Parse a standalone `mindfall_base_fingerprint.json` file from a directory using confined POSIX I/O.
pub fn readBaseFingerprintFromDir(allocator: std.mem.Allocator, dir: []const u8) SecurityError!?ModelBaseFingerprint {
    const raw = (try tryReadConfinedSibling(allocator, dir, BASE_FINGERPRINT_FILENAME, MAX_MANIFEST_BYTES)) orelse return null;
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .duplicate_field_behavior = .@"error" }) catch return error.InvalidBaseFingerprint;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidBaseFingerprint;
    const fp = try parseBaseFingerprintObject(parsed.value.object);
    return .{
        .vo_basis_sha256 = if (fp.vo_basis_sha256) |s| try normalizeHex64(s) else null,
        .is_oscar_rv_folded = fp.is_oscar_rv_folded,
    };
}

/// Strictly parse manifest JSON bytes according to `spec/SECURITY.md`.
pub fn parseManifestJson(allocator: std.mem.Allocator, json_bytes: []const u8) SecurityError!struct {
    parsed: std.json.Parsed(std.json.Value),
    info: ManifestInfo,
} {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{ .duplicate_field_behavior = .@"error" }) catch return error.InvalidManifestJson;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifestJson;
    const obj = parsed.value.object;

    // Closed schema (`spec/SECURITY.md` §1.2, matching canonical `mk_manifest_field_index` 42-field set):
    // reject any unknown top-level key or unsigned alias.
    var it = obj.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        var ok = false;
        inline for (.{
            "memory_id",              "revision_id",           "parent_id",
            "lineage_id",             "principal_scope",       "policy_generation",
            "transaction_generation", "valid_from_ts",         "valid_to_ts",
            "content_hash",           "source_byte_ranges",    "tokenizer_fingerprint",
            "token_ids",              "byte_token_map",        "embedder_fingerprint",
            "representation_kind",    "model_fingerprint",     "adapter_fingerprint",
            "layer_set",              "shape",                 "dtype",
            "quantization",           "position_contract",     "payload_reference",
            "checksum",               "manifest_hmac_hex",     "manifest_schema",
            "ordered_revisions",      "prefix_token_sha256",   "n_pos",
            "tmax",                   "enable_thinking",       "separator",
            "family",                 "question_sha256",       "system_prompt_sha256",
            "chunk_spans",            "rank0_chunk_id",        "chunk_layout_unknown",
            "constituent_memory_ids", "captured_token_origin", "base_fingerprint",
        }) |allowed| {
            if (std.mem.eql(u8, k, allowed)) {
                ok = true;
                break;
            }
        }
        if (!ok) return error.InvalidManifestJson;
    }

    // Closed nested schemas for `ordered_revisions` and `chunk_spans`.
    if (obj.get("ordered_revisions")) |v| switch (v) {
        .null => {},
        .array => |arr| {
            for (arr.items) |elem| {
                if (elem != .object) return error.InvalidManifestJson;
                var rit = elem.object.iterator();
                while (rit.next()) |rkv| {
                    var rok = false;
                    inline for (.{ "memory_id", "revision_id", "lineage_id", "content_hash", "valid_from_ts", "valid_to_ts", "repo_id" }) |ak| {
                        if (std.mem.eql(u8, rkv.key_ptr.*, ak)) {
                            rok = true;
                            break;
                        }
                    }
                    if (!rok) return error.InvalidManifestJson;
                }
            }
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("chunk_spans")) |v| switch (v) {
        .null => {},
        .array => |arr| {
            for (arr.items) |elem| {
                if (elem != .object) return error.InvalidManifestJson;
                var sit = elem.object.iterator();
                while (sit.next()) |skv| {
                    var sok = false;
                    inline for (.{ "id", "start", "end" }) |ak| {
                        if (std.mem.eql(u8, skv.key_ptr.*, ak)) {
                            sok = true;
                            break;
                        }
                    }
                    if (!sok) return error.InvalidManifestJson;
                }
            }
        },
        else => return error.InvalidManifestJson,
    };

    var info: ManifestInfo = .{};
    if (obj.get("enable_thinking")) |v| switch (v) {
        .null => info.enable_thinking = null,
        .bool => |b| {
            if (b) return error.EnableThinkingForbidden;
            info.enable_thinking = false;
        },
        else => return error.EnableThinkingForbidden,
    };
    if (obj.get("content_hash")) |v| switch (v) {
        .null => {},
        .string => |s| info.content_hash = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("checksum")) |v| switch (v) {
        .null => {},
        .string => |s| info.checksum = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("payload_reference")) |v| switch (v) {
        .null => {},
        .string => |s| info.payload_reference = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("manifest_hmac_hex")) |v| switch (v) {
        .null => {},
        .string => |s| info.manifest_hmac_hex = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("system_prompt_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| {
            _ = try normalizeHex64(s);
            info.system_prompt_sha256 = s;
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("model_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.model_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("tokenizer_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.tokenizer_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("adapter_fingerprint")) |v| switch (v) {
        .null => {},
        .string => |s| info.adapter_fingerprint = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("prefix_token_sha256")) |v| switch (v) {
        .null => {},
        .string => |s| info.prefix_token_sha256 = s,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("captured_token_origin")) |v| switch (v) {
        .null => {},
        .integer => |i| {
            info.captured_token_origin = std.math.cast(u32, i) orelse return error.InvalidManifestJson;
        },
        else => return error.InvalidManifestJson,
    };
    if (obj.get("valid_from_ts")) |v| switch (v) {
        .null => {},
        .integer => |i| info.valid_from_ts = i,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("valid_to_ts")) |v| switch (v) {
        .null => {},
        .integer => |i| info.valid_to_ts = i,
        else => return error.InvalidManifestJson,
    };
    if (obj.get("base_fingerprint")) |v| switch (v) {
        .null => {},
        .object => |bobj| info.base_fingerprint = try parseBaseFingerprintObject(bobj),
        else => return error.InvalidBaseFingerprint,
    };

    return .{ .parsed = parsed, .info = info };
}

/// Verify canonical RFC 2104 HMAC-SHA256 signature on manifest JSON using `mk_verify_manifest_json_hmac`.
pub fn verifyManifestHmac(manifest_json: []const u8, hmac_key: []const u8) SecurityError!void {
    if (hmac_key.len == 0) return error.InvalidHmacKey;
    const st = mk.mk_verify_manifest_json_hmac(
        if (manifest_json.len == 0) null else manifest_json.ptr,
        manifest_json.len,
        hmac_key.ptr,
        hmac_key.len,
    );
    if (st != mk.MK_OK) return error.ManifestHmacMismatch;
}

/// Verify page bytes + optional manifest JSON + optional `.raw` sidecar bytes under `policy`.
/// Caller retains ownership of `page_bytes` on error; on success ownership transfers into `VerifiedPage`.
pub fn verifyPageAndManifest(
    allocator: std.mem.Allocator,
    page_bytes: []u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    return verifyPageAndManifestWithCeiling(allocator, page_bytes, manifest_json, raw_bytes, policy, null);
}

pub fn verifyPageAndManifestWithCeiling(
    allocator: std.mem.Allocator,
    page_bytes: []u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!VerifiedPage {
    const eff_max_page = try resolveMaxBlobBytes(policy.max_page_bytes);
    if (page_bytes.len == 0) return error.SizeLimitExceeded;
    if (page_bytes.len > eff_max_page) {
        if (ceiling_out) |ce| {
            ce.* = .{
                .kind = .blob,
                .required_bytes = page_bytes.len,
                .limit_bytes = eff_max_page,
                .hard_max_bytes = HARD_MAX_PAGE_BYTES,
            };
        }
        return error.SizeLimitExceeded;
    }

    const crc = computeCrc32(page_bytes);
    if (policy.expected_crc32) |exp_crc| {
        if (crc != exp_crc) return error.Crc32Mismatch;
    }

    const sha_hex = computeSha256Hex(page_bytes);
    if (policy.expected_sha256_hex) |exp_sha| {
        if (!try ctEqHex32(&sha_hex, exp_sha)) return error.PageSha256Mismatch;
    }

    const needs_hmac = policy.require_hmac or policy.hmac_key != null;
    const needs_sys_prov = policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256 != null;
    const needs_base_prov = policy.require_base_fingerprint or policy.expected_base_fingerprint != null or policy.expected_is_oscar_rv_folded != null;
    const needs_manifest = needs_hmac or needs_sys_prov or needs_base_prov or
        policy.expected_model_fingerprint != null or policy.expected_tokenizer_fingerprint != null or
        policy.expected_adapter_fingerprint != null or policy.expected_prefix_token_sha256 != null;

    var out: VerifiedPage = .{
        .bytes = page_bytes,
        .crc32 = crc,
        .sha256_hex = sha_hex,
    };

    const mjson = manifest_json orelse {
        if (needs_manifest) return error.MissingManifestProvenance;
        return out;
    };

    if (mjson.len > policy.max_manifest_bytes) return error.SizeLimitExceeded;
    out.has_manifest = true;
    out.manifest_sha256 = computeSha256Hex(mjson);
    if (raw_bytes) |rb| out.raw_sha256 = computeSha256Hex(rb);

    if (policy.hmac_key) |key| {
        try verifyManifestHmac(mjson, key);
    } else if (policy.require_hmac) {
        return error.InvalidHmacKey;
    }

    const parsed_m = try parseManifestJson(allocator, mjson);
    defer parsed_m.parsed.deinit();
    const info = parsed_m.info;

    out.captured_token_origin = info.captured_token_origin orelse 0;
    out.valid_from_ts = info.valid_from_ts;
    out.valid_to_ts = info.valid_to_ts;
    try enforceValidityWindow(out.valid_from_ts, out.valid_to_ts, policy.current_unix_ts);

    // Verify `.raw` sidecar `content_hash` + combined `checksum` whenever declared or HMAC-authenticated (`spec/SECURITY.md` §1.2).
    const has_content_hash = info.content_hash != null and info.content_hash.?.len > 0;
    const has_checksum = info.checksum != null and info.checksum.?.len > 0;
    if (needs_hmac and !(has_content_hash and has_checksum)) {
        return error.MissingManifestProvenance;
    }
    if (has_content_hash or has_checksum) {
        if (!(has_content_hash and has_checksum)) return error.CombinedChecksumMismatch;
        const raw = raw_bytes orelse return error.MissingRawSidecar;
        const actual_raw_sha = computeSha256Hex(raw);
        if (!try ctEqHex32(&actual_raw_sha, info.content_hash.?)) return error.ContentHashMismatch;
        const combined = try computeCombinedChecksumHex(raw, page_bytes);
        if (!try ctEqHex32(&combined, info.checksum.?)) return error.CombinedChecksumMismatch;
    }

    // `system_prompt_sha256` provenance (`spec/SECURITY.md` §2.1).
    if (info.system_prompt_sha256) |sys_sha| {
        out.system_prompt_sha256 = try normalizeHex64(sys_sha);
    }
    if (needs_sys_prov) {
        const obs = out.system_prompt_sha256 orelse return error.MissingManifestProvenance;
        if (policy.expected_system_prompt_sha256) |exp| {
            if (!try ctEqHex32(&obs, exp)) return error.SystemPromptSha256Mismatch;
        }
    }

    // `base_fingerprint` / `vo_basis_sha256` & `is_oscar_rv_folded` (`spec/SECURITY.md` §2.2).
    if (info.base_fingerprint) |bf| {
        if (bf.vo_basis_sha256) |vo| out.vo_basis_sha256 = try normalizeHex64(vo);
        out.is_oscar_rv_folded = bf.is_oscar_rv_folded;
    }
    if (needs_base_prov) {
        if (policy.expected_base_fingerprint != null or policy.require_base_fingerprint) {
            const obs_vo = out.vo_basis_sha256 orelse return error.MissingManifestProvenance;
            if (policy.expected_base_fingerprint) |exp_vo| {
                if (!try ctEqHex32(&obs_vo, exp_vo)) return error.BaseFingerprintMismatch;
            }
        }
        if (policy.expected_is_oscar_rv_folded) |exp_folded| {
            const obs_folded = out.is_oscar_rv_folded orelse return error.MissingManifestProvenance;
            if (obs_folded != exp_folded) return error.OscarFoldedMismatch;
        }
    }

    // Optional manifest-level model/tokenizer/adapter/prefix fingerprints.
    if (policy.expected_model_fingerprint) |exp| {
        const obs = info.model_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_tokenizer_fingerprint) |exp| {
        const obs = info.tokenizer_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_adapter_fingerprint) |exp| {
        const obs = info.adapter_fingerprint orelse return error.MissingManifestProvenance;
        if (obs.len == 0 or !ctEqBytes(obs, exp)) return error.HybridFingerprintMismatch;
    }
    if (policy.expected_prefix_token_sha256) |exp| {
        const obs = info.prefix_token_sha256 orelse return error.MissingManifestProvenance;
        if (!try ctEqHex32(obs, exp)) return error.HybridFingerprintMismatch;
    }

    return out;
}

fn ctEqBytes(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    return mk.mk_ct_eq(if (a.len == 0) null else a.ptr, if (b.len == 0) null else b.ptr, a.len) != 0;
}

/// Confine, open (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`), and fstat a MongrelKV
/// page bundle (`page`, optional `.raw`, optional `.manifest.json`) via a single pinned parent
/// `dir_fd`, enforcing `S_ISREG` and blob ceiling WITHOUT reading page bytes.
pub fn statConfinedBundle(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!BundleStatIdentity {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_page = try resolveMaxBlobBytes(policy.max_page_bytes);
    const max_manifest = @min(policy.max_manifest_bytes, MAX_MANIFEST_BYTES);

    var last_err: SecurityError = error.PathEscapesAllowlist;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;

        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.PathEscapesAllowlist => last_err = error.PathEscapesAllowlist,
                error.FileReadFailed => {
                    if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
                },
                else => last_err = err,
            }
            continue;
        };
        defer parent.close();

        const page_id = (statConfinedLeafFd(parent.dir_fd, parent.leafZ(), max_page, false, true, ceiling_out) catch |err| {
            switch (err) {
                error.SizeLimitExceeded, error.OutOfMemory, error.PathEscapesAllowlist => return err,
                error.FileReadFailed => {
                    if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
                },
                else => last_err = err,
            }
            continue;
        }) orelse continue;
        if (page_id.size == 0) return error.SizeLimitExceeded;

        var out: BundleStatIdentity = .{ .page = page_id };
        const leaf = parent.leafSlice();
        const dot_opt = std.mem.lastIndexOfScalar(u8, leaf, '.');
        const stem = if (dot_opt) |d| (if (d > 0) leaf[0..d] else leaf) else leaf;
        var sidecar_buf: [300]u8 = undefined;

        if (stem.len + 4 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem.len], stem);
            @memcpy(sidecar_buf[stem.len .. stem.len + 4], ".raw");
            sidecar_buf[stem.len + 4] = 0;
            const raw_z: [*:0]const u8 = @ptrCast(sidecar_buf[0 .. stem.len + 4 :0].ptr);
            if (try statConfinedLeafFd(parent.dir_fd, raw_z, max_page, true, true, ceiling_out)) |rid| {
                out.has_raw = true;
                out.raw = rid;
            }
        }

        const mf_read_cap = if (max_manifest == 0) MAX_MANIFEST_BYTES else max_manifest;
        if (stem.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem.len], stem);
            @memcpy(sidecar_buf[stem.len .. stem.len + 14], ".manifest.json");
            sidecar_buf[stem.len + 14] = 0;
            const mf_z: [*:0]const u8 = @ptrCast(sidecar_buf[0 .. stem.len + 14 :0].ptr);
            if (try statConfinedLeafFd(parent.dir_fd, mf_z, mf_read_cap, true, false, null)) |mid| {
                out.has_manifest = true;
                out.manifest = mid;
            }
        }
        if (!out.has_manifest and stem.len != leaf.len and leaf.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..leaf.len], leaf);
            @memcpy(sidecar_buf[leaf.len .. leaf.len + 14], ".manifest.json");
            sidecar_buf[leaf.len + 14] = 0;
            const mf_z: [*:0]const u8 = @ptrCast(sidecar_buf[0 .. leaf.len + 14 :0].ptr);
            if (try statConfinedLeafFd(parent.dir_fd, mf_z, mf_read_cap, true, false, null)) |mid| {
                out.has_manifest = true;
                out.manifest = mid;
            }
        }
        return out;
    }
    return last_err;
}

/// Load a MongrelKV page from an allowlisted directory using a single pinned parent `dir_fd`
/// with pre/post `fstat(fd)` stability checks (`spec/SECURITY.md` §4).
pub fn loadConfinedPage(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    return loadConfinedPageWithCeiling(allocator, req_path, policy, null);
}

pub fn loadConfinedPageWithCeiling(
    allocator: std.mem.Allocator,
    req_path: []const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!VerifiedPage {
    if (policy.allowed_dirs.len == 0) return error.DiskLoadingDisabled;
    try validatePathSyntax(req_path);
    const max_page = try resolveMaxBlobBytes(policy.max_page_bytes);
    const max_manifest = @min(policy.max_manifest_bytes, MAX_MANIFEST_BYTES);

    var last_err: SecurityError = error.PathEscapesAllowlist;
    for (policy.allowed_dirs) |root| {
        if (root.len == 0 or std.mem.indexOfScalar(u8, root, 0) != null) continue;

        var parent = openConfinedParentDirFd(allocator, root, req_path) catch |err| {
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.PathEscapesAllowlist => last_err = error.PathEscapesAllowlist,
                error.FileReadFailed => {
                    if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
                },
                else => last_err = err,
            }
            continue;
        };
        defer parent.close();

        const page_res = (readConfinedLeafFdWithId(allocator, parent.dir_fd, parent.leafZ(), max_page, false, true, ceiling_out) catch |err| {
            switch (err) {
                error.SizeLimitExceeded, error.OutOfMemory, error.PathEscapesAllowlist => return err,
                error.FileReadFailed => {
                    if (last_err != error.PathEscapesAllowlist) last_err = error.FileReadFailed;
                },
                else => last_err = err,
            }
            continue;
        }) orelse continue;
        const page_bytes = page_res.bytes;
        errdefer allocator.free(page_bytes);

        var all_stable = page_res.stable_id != null;
        var bundle_id: BundleStatIdentity = .{
            .page = page_res.stable_id orelse .{},
        };

        const leaf = parent.leafSlice();
        const dot_opt = std.mem.lastIndexOfScalar(u8, leaf, '.');
        const stem = if (dot_opt) |d| (if (d > 0) leaf[0..d] else leaf) else leaf;

        var sidecar_buf: [300]u8 = undefined;
        var raw_bytes: ?[]u8 = null;
        defer if (raw_bytes) |r| allocator.free(r);
        if (stem.len + 4 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem.len], stem);
            @memcpy(sidecar_buf[stem.len .. stem.len + 4], ".raw");
            sidecar_buf[stem.len + 4] = 0;
            const raw_z: [*:0]const u8 = @ptrCast(sidecar_buf[0 .. stem.len + 4 :0].ptr);
            if (try readConfinedLeafFdWithId(allocator, parent.dir_fd, raw_z, max_page, true, true, ceiling_out)) |rres| {
                raw_bytes = rres.bytes;
                if (rres.stable_id) |rid| {
                    bundle_id.has_raw = true;
                    bundle_id.raw = rid;
                } else {
                    all_stable = false;
                }
            }
        }

        const mf_read_cap = if (max_manifest == 0) MAX_MANIFEST_BYTES else max_manifest;
        var manifest_bytes: ?[]u8 = null;
        defer if (manifest_bytes) |m| allocator.free(m);
        if (stem.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..stem.len], stem);
            @memcpy(sidecar_buf[stem.len .. stem.len + 14], ".manifest.json");
            sidecar_buf[stem.len + 14] = 0;
            const mf_z: [*:0]const u8 = @ptrCast(sidecar_buf[0 .. stem.len + 14 :0].ptr);
            if (try readConfinedLeafFdWithId(allocator, parent.dir_fd, mf_z, mf_read_cap, true, false, null)) |mres| {
                manifest_bytes = mres.bytes;
                if (mres.stable_id) |mid| {
                    bundle_id.has_manifest = true;
                    bundle_id.manifest = mid;
                } else {
                    all_stable = false;
                }
            }
        }
        if (manifest_bytes == null and stem.len != leaf.len and leaf.len + 14 < sidecar_buf.len) {
            @memcpy(sidecar_buf[0..leaf.len], leaf);
            @memcpy(sidecar_buf[leaf.len .. leaf.len + 14], ".manifest.json");
            sidecar_buf[leaf.len + 14] = 0;
            const mf_z: [*:0]const u8 = @ptrCast(sidecar_buf[0 .. leaf.len + 14 :0].ptr);
            if (try readConfinedLeafFdWithId(allocator, parent.dir_fd, mf_z, mf_read_cap, true, false, null)) |mres| {
                manifest_bytes = mres.bytes;
                if (mres.stable_id) |mid| {
                    bundle_id.has_manifest = true;
                    bundle_id.manifest = mid;
                } else {
                    all_stable = false;
                }
            }
        }

        var verified = try verifyPageAndManifestWithCeiling(allocator, page_bytes, manifest_bytes, raw_bytes, policy, ceiling_out);
        verified.stable_bundle_id = if (all_stable) bundle_id else null;
        return verified;
    }
    return last_err;
}

/// Decode and verify an opt-in inline base64 MongrelKV payload (`spec/SECURITY.md` §4).
/// Client-supplied `manifest_json` requires `policy.hmac_key != null` so unsigned caller JSON
/// can never satisfy provenance requirements (`spec/SECURITY.md` §2.1-2.2).
pub fn loadInlinePageBase64(
    allocator: std.mem.Allocator,
    b64_payload: []const u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
) SecurityError!VerifiedPage {
    return loadInlinePageBase64WithCeiling(allocator, b64_payload, manifest_json, raw_bytes, policy, null);
}

pub fn loadInlinePageBase64WithCeiling(
    allocator: std.mem.Allocator,
    b64_payload: []const u8,
    manifest_json: ?[]const u8,
    raw_bytes: ?[]const u8,
    policy: Policy,
    ceiling_out: ?*ByteCeilingExceeded,
) SecurityError!VerifiedPage {
    if (!policy.allow_inline_pages) return error.InlineLoadingDisabled;
    const eff_max_page = try resolveMaxBlobBytes(policy.max_page_bytes);
    const eff_max_inline = try resolveMaxBlobBytes(policy.max_inline_bytes);
    const max_blob = @min(eff_max_page, eff_max_inline);
    if (manifest_json) |mjson| {
        if (mjson.len > policy.max_manifest_bytes or mjson.len > MAX_MANIFEST_BYTES) {
            return error.SizeLimitExceeded;
        }
        if (policy.hmac_key == null) return error.UnsignedClientManifest;
    }
    const trimmed = std.mem.trim(u8, b64_payload, " \t\r\n");
    const decoder = std.base64.standard.Decoder;
    const dec_len = decoder.calcSizeForSlice(trimmed) catch return error.InvalidBase64;
    if (dec_len == 0) return error.SizeLimitExceeded;
    if (dec_len > max_blob) {
        if (ceiling_out) |ce| {
            const exceeds_inline = dec_len > eff_max_inline;
            const exceeds_page = dec_len > eff_max_page;
            const inline_explicit = policy.max_inline_bytes != null;
            const page_explicit = policy.max_page_bytes != null;
            const source: BlobCeilingSource = if (exceeds_inline and exceeds_page) blk: {
                if (inline_explicit and page_explicit) break :blk .inline_explicit_and_page_explicit_limits;
                if (inline_explicit) break :blk .inline_explicit_and_page_env_limits;
                if (page_explicit) break :blk .inline_env_and_page_explicit_limits;
                break :blk .inline_env_and_page_env_limits;
            } else if (exceeds_inline) blk: {
                break :blk if (inline_explicit) .inline_explicit_limit else .inline_env_limit;
            } else blk: {
                break :blk if (page_explicit) .page_explicit_limit else .page_limit;
            };
            ce.* = .{
                .kind = .blob,
                .required_bytes = dec_len,
                .limit_bytes = max_blob,
                .hard_max_bytes = HARD_MAX_PAGE_BYTES,
                .blob_source = source,
            };
        }
        return error.SizeLimitExceeded;
    }
    const buf = allocator.alloc(u8, dec_len) catch return error.OutOfMemory;
    errdefer allocator.free(buf);
    decoder.decode(buf, trimmed) catch return error.InvalidBase64;
    return verifyPageAndManifestWithCeiling(allocator, buf, manifest_json, raw_bytes, policy, ceiling_out);
}

/// Compute normative multi-tenant prefix-cache isolation salt (`spec/SECURITY.md` §5):
/// `mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" || system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>`
/// Fails closed if any input contains an embedded NUL byte.
pub fn computePrefixCacheIsolationSalt(
    tenant_id: []const u8,
    page_sha256s: []const []const u8,
    system_prompt_sha256: ?[]const u8,
    base_fingerprint: ?[]const u8,
    pos_offset: u32,
) SecurityError![MONGRELKV_SALT_PREFIX.len + 64]u8 {
    if (std.mem.indexOfScalar(u8, tenant_id, 0) != null) return error.InvalidPath;
    if (system_prompt_sha256) |s| if (std.mem.indexOfScalar(u8, s, 0) != null) return error.InvalidPath;
    if (base_fingerprint) |b| if (std.mem.indexOfScalar(u8, b, 0) != null) return error.InvalidPath;
    for (page_sha256s) |p| {
        if (std.mem.indexOfScalar(u8, p, 0) != null) return error.InvalidPath;
    }
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("mongrelkv:salt_v1:");
    if (tenant_id.len > 0) hasher.update(tenant_id);
    const nul = [_]u8{0};
    hasher.update(&nul);
    var le_off: [4]u8 = undefined;
    std.mem.writeInt(u32, &le_off, pos_offset, .little);
    hasher.update(&le_off);
    hasher.update(&nul);
    if (system_prompt_sha256) |s| {
        const t = std.mem.trim(u8, s, " \t\r\n");
        updateLowerAscii(&hasher, t);
    }
    hasher.update(&nul);
    if (base_fingerprint) |b| {
        const t = std.mem.trim(u8, b, " \t\r\n");
        updateLowerAscii(&hasher, t);
    }
    for (page_sha256s) |p| {
        hasher.update(&nul);
        const t = std.mem.trim(u8, p, " \t\r\n");
        updateLowerAscii(&hasher, t);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex_buf = std.fmt.bytesToHex(digest, .lower);

    var out: [MONGRELKV_SALT_PREFIX.len + 64]u8 = undefined;
    @memcpy(out[0..MONGRELKV_SALT_PREFIX.len], MONGRELKV_SALT_PREFIX);
    @memcpy(out[MONGRELKV_SALT_PREFIX.len..], &hex_buf);
    return out;
}

fn updateLowerAscii(hasher: *std.crypto.hash.sha2.Sha256, s: []const u8) void {
    var buf: [128]u8 = undefined;
    var off: usize = 0;
    while (off < s.len) {
        const take = @min(buf.len, s.len - off);
        for (0..take) |i| buf[i] = std.ascii.toLower(s[off + i]);
        hasher.update(buf[0..take]);
        off += take;
    }
}

/// Escape standard-request caller `cache_salt` beginning with `"mongrelkv:"` (`spec/SECURITY.md` §5).
pub fn escapeStandardCacheSalt(allocator: std.mem.Allocator, salt: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, salt, MONGRELKV_SALT_PREFIX)) {
        return std.fmt.allocPrint(allocator, "{s}{s}", .{ STANDARD_ESCAPE_PREFIX, salt });
    }
    return allocator.dupe(u8, salt);
}

/// Allocation-free Wyhash of a standard-request `cache_salt` / `prompt_cache_key` with `"mongrelkv:"` escaping.
pub fn hashEscapedStandardCacheSalt(seed: u64, salt: []const u8) u64 {
    var h = std.hash.Wyhash.init(seed);
    if (std.mem.startsWith(u8, salt, MONGRELKV_SALT_PREFIX)) {
        h.update(STANDARD_ESCAPE_PREFIX);
    }
    h.update(salt);
    return h.final();
}

/// Fold a MongrelKV isolation salt into a non-zero 64-bit cache isolation variant.
pub fn variantFromIsolationSalt(salt: []const u8) u64 {
    const h = std.hash.Wyhash.hash(0x4d4b4b56_53414c54, salt);
    return if (h == 0) 1 else h;
}
