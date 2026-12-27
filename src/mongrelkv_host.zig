//! Pure host-side MongrelKV CLI launch config (`--enable-mongrel-kv-dir`,
//! `--mongrel-kv-hmac-key-file`, `--mongrel-kv-system-prompt-sha256`,
//! `--mongrel-kv-base-fingerprint`, `--enable-mongrel-kv-inline`) for Sushi.
//! Zero Metal, tensor, or model-config dependencies.

const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const mongrelkv = @import("mongrelkv/root.zig");

pub const LaunchConfig = mongrelkv.LaunchConfig;
pub const Rejection = mongrelkv.Rejection;
pub const PreparedRequest = mongrelkv.PreparedRequest;

pub const LaunchFlags = struct {
    dirs: []const []const u8 = &.{},
    hmac_key_file: ?[]const u8 = null,
    system_prompt_sha256: ?[]const u8 = null,
    base_fingerprint: ?[]const u8 = null,
    allow_inline: bool = false,
};

const max_key_file_bytes: usize = 4096;

pub const KeyReadError = error{ NotRegular, NotOwner, GroupOrOtherAccess, TooLong, Empty, Unreadable, Unsupported, OutOfMemory };

pub fn keyReadReason(err: KeyReadError) []const u8 {
    return switch (err) {
        error.NotRegular => "not a regular file (symlinks are not followed)",
        error.NotOwner => "not owned by the server user",
        error.GroupOrOtherAccess => "mode must be 0600 (no group or other access)",
        error.TooLong => "key file exceeds 4095 bytes",
        error.Empty => "key file is empty after trimming",
        error.Unreadable => "unreadable",
        error.Unsupported => "requires a POSIX host",
        error.OutOfMemory => "out of memory",
    };
}

/// Read raw trimmed HMAC key bytes via one `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` open,
/// verifying `S_ISREG`, current user ownership, and `0600` permissions on the open fd.
pub fn readHmacKeyFile(allocator: std.mem.Allocator, path: []const u8) KeyReadError![]u8 {
    if (builtin.os.tag == .windows) return error.Unsupported;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len == 0 or path.len >= path_buf.len or std.mem.indexOfScalar(u8, path, 0) != null) return error.Unreadable;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);

    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return if (std.c._errno().* == @backingInt(std.c.E.LOOP)) error.NotRegular else error.Unreadable;
    defer _ = std.c.close(fd);

    var mode: u32 = 0;
    var uid: u32 = 0;
    var size: u64 = 0;
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true, .UID = true, .SIZE = true }, &stx) != 0) {
            return error.Unreadable;
        }
        mode = @intCast(stx.mode);
        uid = @intCast(stx.uid);
        size = stx.size;
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.Unreadable;
        if (st.size < 0) return error.Unreadable;
        mode = @intCast(st.mode);
        uid = @intCast(st.uid);
        size = @intCast(st.size);
    }
    if (mode & std.posix.S.IFMT != std.posix.S.IFREG) return error.NotRegular;
    if (uid != std.c.getuid()) return error.NotOwner;
    if (mode & 0o7777 != 0o600) return error.GroupOrOtherAccess;
    if (size >= max_key_file_bytes) return error.TooLong;

    var buf: [max_key_file_bytes]u8 = undefined;
    defer std.crypto.secureZero(u8, &buf);
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.Unreadable;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return error.TooLong;
    const trimmed = std.mem.trim(u8, buf[0..len], " \t\r\n");
    if (trimmed.len == 0) return error.Empty;
    return try allocator.dupe(u8, trimmed);
}

/// Resolve CLI flags into an immutable launch-time `LaunchConfig`.
/// Matches Sushi's `adaptive_config.Config.load` fail-closed disable convention (`[MONGRELKV-OFF]`):
/// returns `null` when disabled (zero overhead on standard serving paths) or when any explicit
/// `--enable-mongrel-kv-*` / `--mongrel-kv-*` flag fails validation so misconfigured credentials
/// never fall back to weaker policy.
pub fn launch(gpa: std.mem.Allocator, flags: LaunchFlags) ?LaunchConfig {
    const any_set = flags.dirs.len > 0 or flags.hmac_key_file != null or
        flags.system_prompt_sha256 != null or flags.base_fingerprint != null or flags.allow_inline;
    if (!any_set) return null;

    var cfg: LaunchConfig = .{
        .arena = .init(gpa),
        .allow_inline_pages = flags.allow_inline,
    };
    const a = cfg.arena.allocator();

    if (flags.dirs.len > 0) {
        const duped = a.alloc([]const u8, flags.dirs.len) catch {
            cfg.deinit();
            return null;
        };
        for (flags.dirs, 0..) |d, i| {
            if (d.len == 0 or std.mem.indexOfScalar(u8, d, 0) != null) {
                log.err("[MONGRELKV-OFF] --enable-mongrel-kv-dir path must be non-empty without NUL bytes\n", .{});
                cfg.deinit();
                return null;
            }
            duped[i] = a.dupe(u8, d) catch {
                cfg.deinit();
                return null;
            };
        }
        cfg.allowed_dirs = duped;
    }

    if (flags.hmac_key_file) |kf| {
        cfg.hmac_key = readHmacKeyFile(a, kf) catch |err| {
            log.err("[MONGRELKV-OFF] --mongrel-kv-hmac-key-file {s} refused: {s}\n", .{ kf, keyReadReason(err) });
            cfg.deinit();
            return null;
        };
    }

    if (flags.system_prompt_sha256) |s| {
        const norm = mongrelkv.security.normalizeHex64(s) catch {
            log.err("[MONGRELKV-OFF] --mongrel-kv-system-prompt-sha256 must be 64 hex chars\n", .{});
            cfg.deinit();
            return null;
        };
        cfg.expected_system_prompt_sha256 = a.dupe(u8, &norm) catch {
            cfg.deinit();
            return null;
        };
    }

    if (flags.base_fingerprint) |b| {
        const norm = mongrelkv.security.normalizeHex64(b) catch {
            log.err("[MONGRELKV-OFF] --mongrel-kv-base-fingerprint must be 64 hex chars\n", .{});
            cfg.deinit();
            return null;
        };
        cfg.expected_base_fingerprint = a.dupe(u8, &norm) catch {
            cfg.deinit();
            return null;
        };
    }

    log.info(
        "[mongrelkv] enabled: {d} allowed dir(s), inline={}, hmac={}\n",
        .{ cfg.allowed_dirs.len, cfg.allow_inline_pages, cfg.hmac_key != null },
    );
    return cfg;
}
