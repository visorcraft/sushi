//! Hermetic MongrelKV conformance, security, RoPE, sparse-SWA, and hybrid-state
//! test suite for Sushi, exercising the canonical `mongrelkv.h` C11 library through Zig.

const std = @import("std");
const testing = std.testing;
const mk = @import("mongrelkv_c");
const mongrelkv = @import("root.zig");
const security = mongrelkv.security;
const page_mod = mongrelkv.page;

/// Local error-equality helper (matches Sushi's `test_expect.expectError` without cross-root imports).
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}

fn findConformanceDir(allocator: std.mem.Allocator) !?[]u8 {
    if (std.c.getenv("MONGRELKV_CONFORMANCE_DIR")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return try allocator.dupe(u8, s);
    }
    const candidates = [_][]const u8{
        "../mongrelkv/conformance",
        "../../mongrelkv/conformance",
    };
    for (candidates) |cand| {
        const vec = try std.fmt.allocPrint(allocator, "{s}/vectors.json", .{cand});
        defer allocator.free(vec);
        const vec_z = try allocator.dupeSentinel(u8, vec, 0);
        defer allocator.free(vec_z);
        if (std.c.access(vec_z.ptr, 0) == 0) {
            return try allocator.dupe(u8, cand);
        }
    }
    return null;
}

fn readLocalFile(allocator: std.mem.Allocator, base: []const u8, rel: []const u8) ![]u8 {
    const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, rel });
    defer allocator.free(full);
    const full_z = try allocator.dupeSentinel(u8, full, 0);
    defer allocator.free(full_z);
    const fd = std.c.open(full_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &chunk, chunk.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..@intCast(n)]);
    }
    return out.toOwnedSlice(allocator);
}

fn jsonFloat(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidJson,
    };
}

fn boltE4bGeometry() mongrelkv.ModelGeometry {
    return .{
        .arch = .standard_or_gemma,
        .model_type = "gemma4",
        .num_hidden_layers = 24,
        .hidden_size = 2560,
        .max_context = 131072,
        .n_kv_heads = 2,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .sliding_window_pattern = 6,
        .rope_proportional = true,
        .rope_theta = 1_000_000.0,
        .rope_local_base = 10_000.0,
        .partial_rotary_factor_global = 0.25,
    };
}

fn sha256UpdateF32Le(ctx: *mk.mk_sha256_ctx_t, vals: []const f32) void {
    for (vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(v), .little);
        mk.mk_sha256_update(ctx, &b, 4);
    }
}

fn sha256FinalHex(ctx: *mk.mk_sha256_ctx_t) [64]u8 {
    var digest: [32]u8 = undefined;
    mk.mk_sha256_final(ctx, &digest);
    var buf: [65]u8 = undefined;
    mk.mk_hex_encode(&digest, 32, &buf);
    var out: [64]u8 = undefined;
    @memcpy(&out, buf[0..64]);
    return out;
}

fn hashF32LeHex(vals: []const f32) [64]u8 {
    var ctx: mk.mk_sha256_ctx_t = undefined;
    mk.mk_sha256_init(&ctx);
    sha256UpdateF32Le(&ctx, vals);
    return sha256FinalHex(&ctx);
}

test "mongrelkv conformance: all 15 positive MKKV/MHSP/CHSP v1/v2 fixtures decode via mongrelkv.h" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const pos_arr = parsed.value.object.get("positive").?.array.items;
    try testing.expectEqual(@as(usize, 15), pos_arr.len);

    for (pos_arr) |entry| {
        const obj = entry.object;
        const rel = obj.get("path").?.string;
        const fmt_str = obj.get("format").?.string;
        const expected_len: usize = std.math.cast(usize, obj.get("byte_len").?.integer) orelse return error.InvalidJson;
        const expected_crc: u32 = std.math.cast(u32, obj.get("crc32").?.integer) orelse return error.InvalidJson;
        const expected_sha = obj.get("sha256").?.string;

        const bytes = try readLocalFile(a, dir, rel);
        defer a.free(bytes);

        try testing.expectEqual(expected_len, bytes.len);
        try testing.expectEqual(expected_crc, security.computeCrc32(bytes));
        const actual_sha = security.computeSha256Hex(bytes);
        try testing.expectEqualStrings(expected_sha, &actual_sha);

        if (std.mem.eql(u8, fmt_str, "MKKV")) {
            try testing.expectEqual(page_mod.PageFormat.mkkv, page_mod.detectFormat(bytes).?);
            const strict_bolt: c_int = if (obj.get("strict_bolt_geometry")) |sb|
                (if (sb.bool) @as(c_int, 1) else @as(c_int, 0))
            else
                @as(c_int, 1);
            var page: mk.mk_mkkv_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(bytes.ptr, bytes.len, strict_bolt, &page));
            defer mk.mk_mkkv_page_free(&page);

            const is_mla = (page.scope == mk.MK_SCOPE_GENERIC_MLA);
            var hctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&hctx);
            for (0..page.n_layers) |li| {
                const lv = page.layers[li];
                const elems: usize = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads) * @as(usize, lv.head_dim);
                const k = try a.alloc(f32, elems);
                defer a.free(k);
                if (is_mla) {
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&page, li, k.ptr, null, elems));
                    sha256UpdateF32Le(&hctx, k);
                } else {
                    const v = try a.alloc(f32, elems);
                    defer a.free(v);
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&page, li, k.ptr, v.ptr, elems));
                    sha256UpdateF32Le(&hctx, k);
                    sha256UpdateF32Le(&hctx, v);
                }
                if (li == 0) {
                    const first8 = obj.get("dequant_f32_first8").?.array.items;
                    for (first8, 0..) |ev, fi| {
                        const expected_f: f32 = @floatCast(try jsonFloat(ev));
                        try testing.expectEqual(expected_f, k[fi]);
                    }
                }
            }
            const dq_sha = sha256FinalHex(&hctx);
            try testing.expectEqualStrings(obj.get("dequant_f32_le_sha256").?.string, &dq_sha);
        } else if (std.mem.eql(u8, fmt_str, "MHSP")) {
            try testing.expectEqual(page_mod.PageFormat.mhsp, page_mod.detectFormat(bytes).?);
            var page: mk.mk_mhsp_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_decode(bytes.ptr, bytes.len, &page));
            defer mk.mk_mhsp_page_free(&page);

            var kv_ctx: mk.mk_sha256_ctx_t = undefined;
            var st_ctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&kv_ctx);
            mk.mk_sha256_init(&st_ctx);
            const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, page.header.n_kv_heads) * @as(usize, page.header.head_dim);
            for (0..page.n_layer_rows) |i| {
                const l = page.layers[i];
                if ((l.row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                    const kf = try a.alloc(f32, kv_elems);
                    defer a.free(kf);
                    const vf = try a.alloc(f32, kv_elems);
                    defer a.free(vf);
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, kf.ptr, kv_elems));
                    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, vf.ptr, kv_elems));
                    sha256UpdateF32Le(&kv_ctx, kf);
                    sha256UpdateF32Le(&kv_ctx, vf);
                }
                if ((l.row.presence & mk.MK_MHSP_PRESENCE_GDN) != 0) {
                    sha256UpdateF32Le(&st_ctx, l.gdn_state[0..l.gdn_state_len]);
                }
            }
            const kv_sha = sha256FinalHex(&kv_ctx);
            const st_sha = sha256FinalHex(&st_ctx);
            const ple_sha = hashF32LeHex(page.ple_conv[0..page.ple_conv_len]);
            try testing.expectEqualStrings(obj.get("decoded_kv_f32_le_sha256").?.string, &kv_sha);
            try testing.expectEqualStrings(obj.get("decoded_state_f32_le_sha256").?.string, &st_sha);
            try testing.expectEqualStrings(obj.get("ple_conv_f32_le_sha256").?.string, &ple_sha);
        } else if (std.mem.eql(u8, fmt_str, "CHSP")) {
            try testing.expectEqual(page_mod.PageFormat.chsp, page_mod.detectFormat(bytes).?);
            var page: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_chsp_decode(bytes.ptr, bytes.len, &page));
            defer mk.mk_chsp_page_free(&page);
            try testing.expectEqual(@as(u32, 0), page.header.rope_dim);

            var kv_ctx: mk.mk_sha256_ctx_t = undefined;
            var ssm_ctx: mk.mk_sha256_ctx_t = undefined;
            mk.mk_sha256_init(&kv_ctx);
            mk.mk_sha256_init(&ssm_ctx);
            for (0..page.n_mamba_layers) |i| {
                const ml = page.mamba_layers[i];
                sha256UpdateF32Le(&ssm_ctx, ml.ssm_state[0..ml.ssm_len]);
            }
            const kv_elems: usize = @as(usize, page.envelope.n_pos) * @as(usize, page.header.n_kv_heads) * @as(usize, page.header.head_dim);
            for (0..page.n_attn_layers) |i| {
                const al = page.attn_layers[i];
                const kf = try a.alloc(f32, kv_elems);
                defer a.free(kf);
                const vf = try a.alloc(f32, kv_elems);
                defer a.free(vf);
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(al.k_bytes, al.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, kf.ptr, kv_elems));
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(al.v_bytes, al.kv_bytes_len, page.header.kv_type, page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim, vf.ptr, kv_elems));
                sha256UpdateF32Le(&kv_ctx, kf);
                sha256UpdateF32Le(&kv_ctx, vf);
            }
            const kv_sha = sha256FinalHex(&kv_ctx);
            const ssm_sha = sha256FinalHex(&ssm_ctx);
            const lh_sha = hashF32LeHex(page.last_hidden[0..page.last_hidden_len]);
            try testing.expectEqualStrings(obj.get("decoded_kv_f32_le_sha256").?.string, &kv_sha);
            try testing.expectEqualStrings(obj.get("decoded_ssm_f32_le_sha256").?.string, &ssm_sha);
            try testing.expectEqualStrings(obj.get("last_hidden_f32_le_sha256").?.string, &lh_sha);
        } else {
            return error.UnexpectedFormat;
        }
    }
}

fn expectedCStatusForError(exp_err: []const u8) !c_int {
    if (std.mem.eql(u8, exp_err, "bad_magic")) return mk.MK_ERR_BAD_MAGIC;
    if (std.mem.eql(u8, exp_err, "bad_version")) return mk.MK_ERR_UNSUPPORTED_VERSION;
    if (std.mem.eql(u8, exp_err, "truncated")) return mk.MK_ERR_TRUNCATED;
    if (std.mem.eql(u8, exp_err, "trailing_bytes")) return mk.MK_ERR_TRAILING_BYTES;
    if (std.mem.eql(u8, exp_err, "nonzero_flags") or std.mem.eql(u8, exp_err, "enable_thinking_forbidden")) return mk.MK_ERR_BAD_FLAGS;
    if (std.mem.eql(u8, exp_err, "invalid_quant_id") or
        std.mem.eql(u8, exp_err, "unsupported_kv_type") or
        std.mem.eql(u8, exp_err, "non_canonical_int8") or
        std.mem.eql(u8, exp_err, "negative_scale") or
        std.mem.eql(u8, exp_err, "non_canonical_zero_scale")) return mk.MK_ERR_BAD_QUANT;
    if (std.mem.eql(u8, exp_err, "non_finite")) return mk.MK_ERR_NON_FINITE;
    if (std.mem.eql(u8, exp_err, "prefix_sha_mismatch")) return mk.MK_ERR_DIGEST_MISMATCH;
    if (std.mem.eql(u8, exp_err, "invalid_layer_id") or
        std.mem.eql(u8, exp_err, "n_pos_exceeds_tmax") or
        std.mem.eql(u8, exp_err, "invalid_header")) return mk.MK_ERR_BAD_HEADER;
    return error.InvalidJson;
}

test "mongrelkv conformance: all 38 negative adversarial fixtures fail closed" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const neg_arr = parsed.value.object.get("negative").?.array.items;
    try testing.expectEqual(@as(usize, 38), neg_arr.len);

    for (neg_arr) |entry| {
        const obj = entry.object;
        const rel = obj.get("path").?.string;
        const fmt_s = obj.get("format").?.string;
        const exp_err = obj.get("expected_error").?.string;
        const want_st = try expectedCStatusForError(exp_err);
        const bytes = try readLocalFile(a, dir, rel);
        defer a.free(bytes);

        const strict_bolt_bool: bool = if (obj.get("strict_bolt_geometry")) |sb| sb.bool else true;
        if (std.mem.eql(u8, fmt_s, "MKKV")) {
            var p: mk.mk_mkkv_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_mkkv_parse(bytes.ptr, bytes.len, if (strict_bolt_bool) 1 else 0, &p));
        } else if (std.mem.eql(u8, fmt_s, "MHSP")) {
            var hp: mk.mk_mhsp_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_mhsp_decode(bytes.ptr, bytes.len, &hp));
        } else if (std.mem.eql(u8, fmt_s, "CHSP")) {
            var cp: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_chsp_decode(bytes.ptr, bytes.len, &cp));
        } else {
            try testing.expectEqual(@as(?page_mod.PageFormat, null), page_mod.detectFormat(bytes));
            var p: mk.mk_mkkv_page_t = undefined;
            var hp: mk.mk_mhsp_page_t = undefined;
            var cp: mk.mk_chsp_page_t = undefined;
            try testing.expectEqual(want_st, mk.mk_mkkv_parse(bytes.ptr, bytes.len, 1, &p));
            try testing.expectEqual(want_st, mk.mk_mhsp_decode(bytes.ptr, bytes.len, &hp));
            try testing.expectEqual(want_st, mk.mk_chsp_decode(bytes.ptr, bytes.len, &cp));
        }

        const fmt = page_mod.detectFormat(bytes);
        if (fmt == null) continue; // bad_magic fails closed on detectFormat

        var vp: security.VerifiedPage = .{
            .bytes = bytes,
            .crc32 = security.computeCrc32(bytes),
            .sha256_hex = security.computeSha256Hex(bytes),
        };
        const geo: mongrelkv.ModelGeometry = switch (fmt.?) {
            .mkkv => boltE4bGeometry(),
            .mhsp => .{ .arch = .hybrid_mhsp },
            .chsp => .{ .arch = .nemotron_h_cascade },
        };
        try expectError(
            error.DecodeFailed,
            page_mod.stageVerifiedPage(a, &vp, &geo, .{ .strict_bolt_geometry = strict_bolt_bool }) catch |err| switch (err) {
                error.NonFiniteValue, error.DecodeFailed, error.UnknownMagic, error.GeometryMismatch, error.HybridFingerprintMismatch, error.UnsupportedArchitecture => error.DecodeFailed,
                else => err,
            },
        );
    }

    // Numeric parity vector (68th vector in v1.2.0 suite: direct FP32 division boundary).
    const q8_obj = parsed.value.object.get("numeric_parity").?.object.get("q8_0_direct_division_boundary").?.object;
    const inp_arr = q8_obj.get("input_f32_32").?.array.items;
    var inp_f32: [32]f32 = undefined;
    for (inp_arr, 0..) |iv, idx| {
        inp_f32[idx] = @floatCast(try jsonFloat(iv));
    }
    var q8_ptr: ?[*]u8 = null;
    var q8_len: usize = 0;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_quantize_q8_0(&inp_f32, inp_f32.len, &q8_ptr, &q8_len));
    defer mk.mk_free(q8_ptr);
    try testing.expectEqual(@as(usize, 34), q8_len);
    var q8_hex: [69]u8 = undefined;
    mk.mk_hex_encode(q8_ptr.?, 34, &q8_hex);
    try testing.expectEqualStrings(q8_obj.get("expected_q8_0_hex").?.string, q8_hex[0..68]);
}

test "mongrelkv conformance: FP64 RoPE rebasing matches all 3 vectors within 1e-6 and preserves unrotated dims bit-exact" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const rope_arr = parsed.value.object.get("rope").?.array.items;
    try testing.expect(rope_arr.len >= 3);

    for (rope_arr) |entry| {
        const obj = entry.object;
        const in_bytes = try readLocalFile(a, dir, obj.get("input_f32_path").?.string);
        defer a.free(in_bytes);
        const exp_bytes = try readLocalFile(a, dir, obj.get("expected_f32_path").?.string);
        defer a.free(exp_bytes);
        try testing.expectEqual(in_bytes.len, exp_bytes.len);

        const n_f32 = in_bytes.len / 4;
        const work = try a.alloc(f32, n_f32);
        defer a.free(work);
        const orig = try a.alloc(f32, n_f32);
        defer a.free(orig);
        const exp = try a.alloc(f32, n_f32);
        defer a.free(exp);
        for (0..n_f32) |i| {
            work[i] = @bitCast(std.mem.readInt(u32, in_bytes[i * 4 ..][0..4], .little));
            orig[i] = work[i];
            exp[i] = @bitCast(std.mem.readInt(u32, exp_bytes[i * 4 ..][0..4], .little));
        }

        const style_s = obj.get("style").?.string;
        const style: page_mod.RopeStyle = if (std.mem.eql(u8, style_s, "gemma4_proportional"))
            .proportional
        else if (std.mem.eql(u8, style_s, "neox"))
            .neox
        else if (std.mem.eql(u8, style_s, "norm"))
            .norm
        else
            return error.UnexpectedRopeStyle;

        const head_dim: usize = std.math.cast(usize, obj.get("head_dim").?.integer) orelse return error.InvalidJson;
        const rope_dim: usize = std.math.cast(usize, obj.get("rope_dim").?.integer) orelse return error.InvalidJson;
        const n_vecs: usize = std.math.cast(usize, obj.get("n_vectors").?.integer) orelse return error.InvalidJson;
        const rope_base: f64 = try jsonFloat(obj.get("rope_base").?);
        const freq_scale: f64 = try jsonFloat(obj.get("freq_scale").?);
        const delta_pos: i64 = obj.get("delta_pos").?.integer;
        const tol: f64 = try jsonFloat(obj.get("max_abs_tol").?);

        try page_mod.rebaseRopeKeysF32(work, n_vecs, delta_pos, style, head_dim, rope_dim, rope_base, freq_scale, false, 0.0);

        for (0..n_f32) |i| {
            const diff = @abs(@as(f64, work[i]) - @as(f64, exp[i]));
            try testing.expect(diff <= tol);
        }
        const ranges = obj.get("unrotated_exact_ranges").?.array.items;
        for (0..n_vecs) |v| {
            for (ranges) |rng| {
                const lo: usize = std.math.cast(usize, rng.array.items[0].integer) orelse return error.InvalidJson;
                const hi: usize = std.math.cast(usize, rng.array.items[1].integer) orelse return error.InvalidJson;
                for (lo..hi) |d| {
                    const idx = v * head_dim + d;
                    try testing.expectEqual(@as(u32, @bitCast(orig[idx])), @as(u32, @bitCast(work[idx])));
                }
            }
        }
    }

    var dummy = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try expectError(error.UnsupportedRopeRebase, page_mod.rebaseRopeKeysF32(&dummy, 1, 8, .neox, 4, 4, 10000.0, 1.0, true, 0.0));
    try expectError(error.UnsupportedRopeRebase, page_mod.rebaseRopeKeysF32(&dummy, 1, 8, .neox, 4, 4, 10000.0, 1.0, false, 1.0));
}

test "mongrelkv conformance: golden HMAC, bound provenance bundle, and all 8 negative security cases" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const vec_bytes = try readLocalFile(a, dir, "vectors.json");
    defer a.free(vec_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, vec_bytes, .{});
    defer parsed.deinit();

    const golden_json = try readLocalFile(a, dir, "security/golden_manifest.json");
    defer a.free(golden_json);
    try security.verifyManifestHmac(golden_json, "mindfall-hmac-golden-key");
    try expectError(error.ManifestHmacMismatch, security.verifyManifestHmac(golden_json, "wrong-hmac-key"));
    try expectError(error.InvalidHmacKey, security.verifyManifestHmac(golden_json, ""));

    const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
    defer a.free(sec_dir);
    const dirs = [_][]const u8{sec_dir};
    const bb = parsed.value.object.get("security").?.object.get("bound_bundle").?.object;

    var loaded = try security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .hmac_key = bb.get("hmac_key_utf8").?.string,
        .expected_crc32 = std.math.cast(u32, bb.get("expected_crc32").?.integer) orelse return error.InvalidJson,
        .expected_sha256_hex = bb.get("expected_page_sha256").?.string,
        .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
        .expected_base_fingerprint = bb.get("expected_vo_basis_sha256").?.string,
        .expected_is_oscar_rv_folded = bb.get("expected_is_oscar_rv_folded").?.bool,
    });
    defer loaded.deinit(a);
    try testing.expect(loaded.has_manifest);
    try testing.expectEqual(@as(?bool, true), loaded.is_oscar_rv_folded);

    const local_fp = (try security.readBaseFingerprintFromDir(a, sec_dir)).?;
    try testing.expectEqualStrings(bb.get("expected_vo_basis_sha256").?.string, &local_fp.vo_basis_sha256.?);
    try testing.expectEqual(@as(?bool, true), local_fp.is_oscar_rv_folded);

    const neg_dir = try std.fmt.allocPrint(a, "{s}/negative", .{dir});
    defer a.free(neg_dir);
    const neg_dirs = [_][]const u8{neg_dir};
    try expectError(error.Crc32Mismatch, security.loadConfinedPage(a, "mkkv_corrupt_crc32.mkkv", .{
        .allowed_dirs = &neg_dirs,
        .expected_crc32 = 1280629799,
    }));

    try expectError(error.SystemPromptSha256Mismatch, security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .expected_system_prompt_sha256 = "0000000000000000000000000000000000000000000000000000000000000000",
    }));

    try expectError(error.BaseFingerprintMismatch, security.loadConfinedPage(a, "bound_page.mkkv", .{
        .allowed_dirs = &dirs,
        .expected_base_fingerprint = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    }));

    // Manifest-less provenance bypass MUST fail closed for all provenance/fingerprint flags.
    const raw_copy = try a.dupe(u8, loaded.bytes);
    defer a.free(raw_copy);
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_base_fingerprint = bb.get("expected_vo_basis_sha256").?.string,
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_model_fingerprint = "model-fp-expected",
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_tokenizer_fingerprint = "tok-fp-expected",
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_adapter_fingerprint = "adapter-fp-expected",
    }));
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, raw_copy, null, null, .{
        .expected_prefix_token_sha256 = bb.get("expected_page_sha256").?.string,
    }));

    // Strict boolean checks, closed manifest schema, duplicate keys, unbound HMAC, pretty HMAC, and golden cache salt.
    try expectError(
        error.InvalidBaseFingerprint,
        security.parseManifestJson(a, "{\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"is_oscar_rv_folded\":\"false\"}}"),
    );
    try expectError(
        error.EnableThinkingForbidden,
        security.parseManifestJson(a, "{\"enable_thinking\":\"false\"}"),
    );
    try expectError(
        error.EnableThinkingForbidden,
        security.parseManifestJson(a, "{\"enable_thinking\":true}"),
    );

    // Pretty-printed golden manifest HMAC MUST verify cleanly via canonical signing JSON.
    const pretty_manifest = try readLocalFile(a, dir, "security/golden_manifest_pretty.json");
    defer a.free(pretty_manifest);
    try security.verifyManifestHmac(pretty_manifest, "mindfall-hmac-golden-key");

    // Unknown field, duplicate key, and unbound HMAC manifests MUST all fail closed.
    const unk_manifest = try readLocalFile(a, dir, "security/unknown_field_manifest.json");
    defer a.free(unk_manifest);
    try expectError(error.InvalidManifestJson, security.parseManifestJson(a, unk_manifest));

    const dup_manifest = try readLocalFile(a, dir, "security/duplicate_key_manifest.json");
    defer a.free(dup_manifest);
    try expectError(error.InvalidManifestJson, security.parseManifestJson(a, dup_manifest));

    const unbound_manifest = try readLocalFile(a, dir, "security/unbound_hmac_manifest.json");
    defer a.free(unbound_manifest);
    const unbound_page_copy = try a.dupe(u8, loaded.bytes);
    defer a.free(unbound_page_copy);
    const bound_raw = try readLocalFile(a, dir, "security/bound_page.raw");
    defer a.free(bound_raw);
    try expectError(error.MissingManifestProvenance, security.verifyPageAndManifest(a, unbound_page_copy, unbound_manifest, bound_raw, .{
        .hmac_key = bb.get("hmac_key_utf8").?.string,
    }));

    // Normative `spec/SECURITY.md` §5 `cache_salt_golden` exact match.
    const csg = parsed.value.object.get("security").?.object.get("cache_salt_golden").?.object;
    const csg_pages_json = csg.get("page_sha256s").?.array.items;
    const csg_pages = try a.alloc([]const u8, csg_pages_json.len);
    defer a.free(csg_pages);
    for (csg_pages_json, 0..) |pv, idx| csg_pages[idx] = pv.string;
    const computed_salt = try security.computePrefixCacheIsolationSalt(
        csg.get("tenant_id").?.string,
        csg_pages,
        csg.get("system_prompt_sha256").?.string,
        csg.get("base_fingerprint").?.string,
        @intCast(csg.get("pos_offset").?.integer),
    );
    try testing.expectEqualStrings(csg.get("expected_salt").?.string, &computed_salt);

    // Closed-schema check on nested `base_fingerprint` + canonical `manifest_schema`/`ordered_revisions`.
    try expectError(error.InvalidBaseFingerprint, security.parseManifestJson(a,
        \\{"base_fingerprint":{"schema":"mindfall.base_vo_fingerprint.v1","extra_bad":true}}
    ));
    {
        const ok_m = try security.parseManifestJson(a,
            \\{"manifest_schema":2,"family":"qwen4_moe","n_pos":8,"tmax":4096,"ordered_revisions":[{"memory_id":1,"revision_id":1,"lineage_id":1,"content_hash":"","valid_from_ts":0,"valid_to_ts":0,"repo_id":"r"}],"chunk_spans":[{"id":"c0","start":0,"end":4}]}
        );
        defer ok_m.parsed.deinit();
    }
    try expectError(error.InvalidManifestJson, security.parseManifestJson(a,
        \\{"chunk_spans":[{"id":"c0","start":0,"end":4,"evil":1}]}
    ));
}

test "mongrelkv security: confined POSIX loader rejects empty allowlist, traversal, NUL, symlinks, and FIFOs" {
    const a = testing.allocator;
    try expectError(error.DiskLoadingDisabled, security.readFileConfined(a, &.{}, "foo.mkkv", 1024));

    var pid_buf: [64]u8 = undefined;
    const base_dir = try std.fmt.bufPrint(&pid_buf, "/tmp/sushi_mk_sec_{d}", .{std.c.getpid()});
    const base_z = try a.dupeSentinel(u8, base_dir, 0);
    defer a.free(base_z);
    _ = std.c.mkdir(base_z.ptr, 0o700);
    defer {
        const files = [_][]const u8{ "ok.mkkv", "leaf_link.mkkv", "sub_link", "sub/nested.mkkv", "pipe.fifo" };
        for (files) |f| {
            if (std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ base_dir, f }, 0)) |p| {
                _ = std.c.unlink(p.ptr);
                a.free(p);
            } else |_| {}
        }
        if (std.fmt.allocPrintSentinel(a, "{s}/sub", .{base_dir}, 0)) |p| {
            _ = std.c.rmdir(p.ptr);
            a.free(p);
        } else |_| {}
        _ = std.c.rmdir(base_z.ptr);
    }

    const ok_path = try std.fmt.allocPrintSentinel(a, "{s}/ok.mkkv", .{base_dir}, 0);
    defer a.free(ok_path);
    {
        const fd = std.c.open(ok_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const payload = "MKKV-TEST-BYTES";
        try testing.expectEqual(@as(isize, payload.len), std.c.write(fd, payload.ptr, payload.len));
    }

    const sub_dir = try std.fmt.allocPrintSentinel(a, "{s}/sub", .{base_dir}, 0);
    defer a.free(sub_dir);
    _ = std.c.mkdir(sub_dir.ptr, 0o700);

    const nested_path = try std.fmt.allocPrintSentinel(a, "{s}/sub/nested.mkkv", .{base_dir}, 0);
    defer a.free(nested_path);
    {
        const fd = std.c.open(nested_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        const payload = "NESTED";
        try testing.expectEqual(@as(isize, payload.len), std.c.write(fd, payload.ptr, payload.len));
    }

    const leaf_link = try std.fmt.allocPrintSentinel(a, "{s}/leaf_link.mkkv", .{base_dir}, 0);
    defer a.free(leaf_link);
    _ = std.c.unlink(leaf_link.ptr);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(ok_path.ptr, leaf_link.ptr));

    const sub_link = try std.fmt.allocPrintSentinel(a, "{s}/sub_link", .{base_dir}, 0);
    defer a.free(sub_link);
    _ = std.c.unlink(sub_link.ptr);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(sub_dir.ptr, sub_link.ptr));

    const fifo_path = try std.fmt.allocPrintSentinel(a, "{s}/pipe.fifo", .{base_dir}, 0);
    defer a.free(fifo_path);
    _ = std.c.unlink(fifo_path.ptr);
    const mkfifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    }.mkfifo;
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_path.ptr, 0o600));

    const dirs = [_][]const u8{base_dir};
    const r = try security.readFileConfined(a, &dirs, "ok.mkkv", 1024);
    defer a.free(r.bytes);
    try testing.expectEqualStrings("MKKV-TEST-BYTES", r.bytes);

    try expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "", 1024));
    try expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "ok\x00.mkkv", 1024));
    try expectError(error.InvalidPath, security.readFileConfined(a, &dirs, "~/ok.mkkv", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "../etc/passwd", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "/etc/passwd", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "leaf_link.mkkv", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "sub_link/nested.mkkv", 1024));
    try expectError(error.PathEscapesAllowlist, security.readFileConfined(a, &dirs, "pipe.fifo", 1024));
    try expectError(error.SizeLimitExceeded, security.readFileConfined(a, &dirs, "ok.mkkv", 4));
}

test "mongrelkv security: prefix-cache isolation salt and standard spoofing escape" {
    const a = testing.allocator;
    const pages_a = [_][]const u8{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"};
    const pages_b = [_][]const u8{"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"};

    const s1 = try security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys1", "fp1", 0);
    const s2 = try security.computePrefixCacheIsolationSalt("tenant-b", &pages_a, "sys1", "fp1", 0);
    const s3 = try security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys1", "fp1", 64);
    const s4 = try security.computePrefixCacheIsolationSalt("tenant-a", &pages_b, "sys1", "fp1", 0);
    try expectError(error.InvalidPath, security.computePrefixCacheIsolationSalt("bad\x00tenant", &pages_a, "sys1", "fp1", 0));
    try expectError(error.InvalidPath, security.computePrefixCacheIsolationSalt("tenant-a", &pages_a, "sys\x00bad", "fp1", 0));
    try testing.expect(std.mem.startsWith(u8, &s1, "mongrelkv:"));
    try testing.expect(!std.mem.eql(u8, &s1, &s2));
    try testing.expect(!std.mem.eql(u8, &s1, &s3));
    try testing.expect(!std.mem.eql(u8, &s1, &s4));
    try testing.expect(security.variantFromIsolationSalt(&s1) != 0);
    try testing.expect(security.variantFromIsolationSalt(&s1) != security.variantFromIsolationSalt(&s2));

    const escaped = try security.escapeStandardCacheSalt(a, "mongrelkv:deadbeef");
    defer a.free(escaped);
    try testing.expectEqualStrings("standard:mongrelkv:deadbeef", escaped);

    const normal = try security.escapeStandardCacheSalt(a, "my-tenant-salt");
    defer a.free(normal);
    try testing.expectEqualStrings("my-tenant-salt", normal);

    try testing.expect(security.hashEscapedStandardCacheSalt(1, "mongrelkv:abc") != std.hash.Wyhash.hash(1, "mongrelkv:abc"));
    try testing.expectEqual(security.hashEscapedStandardCacheSalt(1, "plain"), std.hash.Wyhash.hash(1, "plain"));
}

test "mongrelkv hydration: sparse global-only MKKV v2 leaves SWA empty, supports RoPE/P_orig, and blocks TOCTOU" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const raw = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    defer a.free(raw);
    const sha = security.computeSha256Hex(raw);
    const crc = security.computeCrc32(raw);

    var vp: security.VerifiedPage = .{
        .bytes = raw,
        .crc32 = crc,
        .sha256_hex = sha,
        .captured_token_origin = 0,
    };
    const geo = boltE4bGeometry();

    var staged = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
        .pos_offset = 64,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged.deinit();
    try testing.expectEqual(page_mod.PageFormat.mkkv, staged.format);
    try testing.expectEqual(@as(u16, 2), staged.version);
    try testing.expectEqual(@as(u32, 4), staged.n_tokens);
    try testing.expectEqual(@as(u32, 64), staged.pos_offset);
    try testing.expect(staged.sparse_swa_compacted);
    try testing.expectEqual(@as(usize, 4), staged.kv_layers.len);

    var staged0 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
        .pos_offset = 0,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged0.deinit();

    var cache = try mongrelkv.CpuReferenceCache.init(a, 24);
    defer cache.deinit();

    try expectError(error.ToctouMismatch, cache.hydrateAtomic(&staged0, &sha, crc ^ 1));
    try testing.expectEqual(@as(u32, 0), cache.step);
    try testing.expect(!cache.layers[5].initialized);

    try cache.hydrateAtomic(&staged0, &sha, crc);
    try testing.expectEqual(@as(u32, 4), cache.step);
    const globals = [_]usize{ 5, 11, 17, 23 };
    for (0..24) |li| {
        const is_g = for (globals) |g| {
            if (g == li) break true;
        } else false;
        if (is_g) {
            try testing.expect(cache.layers[li].initialized);
            try testing.expectEqual(@as(u32, 4), cache.layers[li].offset);
        } else {
            try testing.expect(!cache.layers[li].initialized);
            try testing.expectEqual(@as(u32, 0), cache.layers[li].offset);
            try testing.expectEqual(@as(usize, 0), cache.layers[li].k_bhtd_bf16.items.len);
        }
    }

    // Incomplete global coverage (4-global-layer page on 42-layer / 7-global geometry) MUST fail closed.
    var geo_42 = geo;
    geo_42.num_hidden_layers = 42;
    try expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp, &geo_42, .{}));

    // Partial SWA coverage (4 globals + 1 SWA layer) MUST fail closed.
    const raw_partial_swa = try readLocalFile(a, dir, "positive/mkkv_v1_fa_plus_22_int4.mkkv");
    defer a.free(raw_partial_swa);
    var vp_partial_swa: security.VerifiedPage = .{
        .bytes = raw_partial_swa,
        .crc32 = security.computeCrc32(raw_partial_swa),
        .sha256_hex = security.computeSha256Hex(raw_partial_swa),
    };
    try expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp_partial_swa, &geo, .{}));

    // Full 24-layer page (all 4 globals + all 20 SWA) stages cleanly at pos_offset=0, P_orig=0,
    // and fails closed with UnsupportedRopeRebase on non-zero delta_pos.
    {
        const k0 = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
        const v0 = [_]f32{ 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1 };
        var layers_in: [24]mk.mk_mkkv_layer_input_t = undefined;
        for (0..24) |li| {
            const is_g: u8 = if ((li % 6) == 5) 1 else 0;
            layers_in[li] = .{
                .layer_id = @intCast(li),
                .is_global = is_g,
                .head_dim = 4,
                .quant = mk.MK_MKKV_QUANT_BF16,
                .k_f32 = &k0,
                .v_f32 = &v0,
            };
        }
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v1(mk.MK_SCOPE_FULL_0_23, mk.MK_MKKV_QUANT_BF16, 1, 2, &layers_in, layers_in.len, 0, &raw_ptr, &raw_len));
        defer mk.mk_free(raw_ptr);
        const raw_full = raw_ptr.?[0..raw_len];
        var geo_24_tiny = geo;
        geo_24_tiny.head_dim = 4;
        geo_24_tiny.global_head_dim = 4;
        var vp_full: security.VerifiedPage = .{
            .bytes = raw_full,
            .crc32 = security.computeCrc32(raw_full),
            .sha256_hex = security.computeSha256Hex(raw_full),
        };
        var staged_full = try page_mod.stageVerifiedPage(a, &vp_full, &geo_24_tiny, .{});
        defer staged_full.deinit();
        try testing.expect(!staged_full.sparse_swa_compacted);
        try testing.expectEqual(@as(usize, 24), staged_full.kv_layers.len);
        try expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_full, &geo_24_tiny, .{ .pos_offset = 16 }));
        vp_full.captured_token_origin = 64;
        try expectError(error.UnsupportedRopeRebase, page_mod.stageVerifiedPage(a, &vp_full, &geo_24_tiny, .{ .pos_offset = 0 }));
    }

    // P_orig = 64: pos_offset = 64 => delta_pos = 0 (bit-exact unrotated); pos_offset = 0 => delta_pos = -64 (rotated).
    var vp_orig64 = vp;
    vp_orig64.captured_token_origin = 64;
    var staged_same = try page_mod.stageVerifiedPage(a, &vp_orig64, &geo, .{
        .pos_offset = 64,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged_same.deinit();
    try testing.expectEqualSlices(u16, staged0.kv_layers[0].k_bhtd_bf16, staged_same.kv_layers[0].k_bhtd_bf16);

    var staged_neg = try page_mod.stageVerifiedPage(a, &vp_orig64, &geo, .{
        .pos_offset = 0,
        .tenant_id = "tenant-1",
        .strict_bolt_geometry = true,
    });
    defer staged_neg.deinit();
    try testing.expect(!std.mem.eql(u16, staged0.kv_layers[0].k_bhtd_bf16, staged_neg.kv_layers[0].k_bhtd_bf16));
}

test "mongrelkv hydration: circular QSA ring linearization and exact PLE ngram tail extraction" {
    const a = testing.allocator;
    var ring: [64 * 2]f32 = undefined;
    for (0..64) |s| {
        ring[s * 2] = @floatFromInt(s);
        ring[s * 2 + 1] = @as(f32, @floatFromInt(s)) + 0.5;
    }

    const lin10 = try page_mod.linearizeCircularQsaRing(a, &ring, 2, 10, 32);
    defer a.free(lin10.data);
    try testing.expectEqual(@as(u32, 10), lin10.rows);
    try testing.expectEqual(@as(f32, 8.0), lin10.data[8 * 2]);
    try testing.expectEqual(@as(f32, 9.0), lin10.data[9 * 2]);

    const lin65 = try page_mod.linearizeCircularQsaRing(a, &ring, 2, 65, 32);
    defer a.free(lin65.data);
    try testing.expectEqual(@as(u32, 32), lin65.rows);
    try testing.expectEqual(@as(f32, 33.0), lin65.data[0]);
    try testing.expectEqual(@as(f32, 63.0), lin65.data[30 * 2]);
    try testing.expectEqual(@as(f32, 0.0), lin65.data[31 * 2]);
    try testing.expectEqual(@as(f32, 0.5), lin65.data[31 * 2 + 1]);

    const short_hist = [_]i32{42};
    const p_short = page_mod.extractPlePrevTail(&short_hist, 3, 248044);
    try testing.expectEqualSlices(u32, &.{ 248044, 42 }, p_short[0..2]);

    var long_hist: [100]i32 = undefined;
    for (0..100) |idx| long_hist[idx] = @intCast(idx);
    const p_long = page_mod.extractPlePrevTail(&long_hist, 3, 248044);
    try testing.expectEqualSlices(u32, &.{ 98, 99 }, p_long[0..2]);
}

test "mongrelkv hydration: MHSP v2 hydrates on hybrid GDN+QSA architecture and CHSP v2 fails closed on unsupported architectures" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const gemma_geo = boltE4bGeometry();
    const hybrid_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "hybrid_mhsp" };
    const other_geo: mongrelkv.ModelGeometry = .{ .arch = .other, .model_type = "other_arch" };

    // 1. MHSP v2 Int8Group32: succeeds on hybrid_mhsp, fails closed on non-hybrid architectures.
    const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
    defer a.free(mhsp_raw);
    const mhsp_sha = security.computeSha256Hex(mhsp_raw);
    const mhsp_crc = security.computeCrc32(mhsp_raw);
    var mhsp_vp: security.VerifiedPage = .{ .bytes = mhsp_raw, .crc32 = mhsp_crc, .sha256_hex = mhsp_sha };

    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &mhsp_vp, &gemma_geo, .{}));
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &mhsp_vp, &other_geo, .{}));
    try expectError(error.UnsupportedPosOffset, page_mod.stageVerifiedPage(a, &mhsp_vp, &hybrid_geo, .{ .pos_offset = 4 }));

    var mhsp_staged = try page_mod.stageVerifiedPage(a, &mhsp_vp, &hybrid_geo, .{});
    defer mhsp_staged.deinit();
    try testing.expectEqual(page_mod.PageFormat.mhsp, mhsp_staged.format);
    try testing.expectEqual(@as(u16, 2), mhsp_staged.version);
    try testing.expectEqual(@as(u32, 4), mhsp_staged.n_tokens);
    try testing.expectEqual(@as(usize, 1), mhsp_staged.kv_layers.len);
    try testing.expectEqual(@as(usize, 1), mhsp_staged.recurrent_layers.len);
    try testing.expect(mhsp_staged.ple_conv_f32.len > 0);

    var qcache = try mongrelkv.CpuReferenceCache.init(a, 4);
    defer qcache.deinit();
    try qcache.hydrateAtomic(&mhsp_staged, &mhsp_sha, mhsp_crc);
    try testing.expectEqual(@as(u32, 4), qcache.step);

    // 2. CHSP v2 Int8Group32: validated via mongrelkv.h and fails closed with UnsupportedArchitecture on Sushi models.
    const chsp_raw = try readLocalFile(a, dir, "positive/chsp_v2_int8_g32.chsp");
    defer a.free(chsp_raw);
    var chsp_vp: security.VerifiedPage = .{
        .bytes = chsp_raw,
        .crc32 = security.computeCrc32(chsp_raw),
        .sha256_hex = security.computeSha256Hex(chsp_raw),
    };
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &gemma_geo, .{}));
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &hybrid_geo, .{}));
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &chsp_vp, &other_geo, .{}));
}

test "mongrelkv server API validation: fail-closed HTTP 400 on disabled dir, invalid pages, provenance/thinking, and zero overhead when disabled" {
    const a = testing.allocator;
    const dir = (try findConformanceDir(a)) orelse return error.SkipZigTest;
    defer a.free(dir);

    const geo = boltE4bGeometry();
    const req_mod = mongrelkv.request;

    // 1. Standard request: zero-overhead bypass (`hasAnyField == false`).
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer p.deinit();
        try testing.expect(!req_mod.hasAnyField(p.value.object));
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p.value.object, null, &geo, null, false, false, &prep) == null);
        try testing.expect(prep == null);
    }

    // 2. Disk loading disabled by default -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\"}", .{});
        defer p.deinit();
        try testing.expect(req_mod.hasAnyField(p.value.object));
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, null, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }

    const sec_dir = try std.fmt.allocPrint(a, "{s}/security", .{dir});
    defer a.free(sec_dir);
    const neg_dir = try std.fmt.allocPrint(a, "{s}/negative", .{dir});
    defer a.free(neg_dir);
    const pos_dir = try std.fmt.allocPrint(a, "{s}/positive", .{dir});
    defer a.free(pos_dir);
    const allowed = [_][]const u8{ sec_dir, pos_dir, neg_dir };
    const key_copy = try a.dupe(u8, "mongrelkv-conformance-bundle-key");
    defer a.free(key_copy);
    const lcfg: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .hmac_key = key_copy,
        .allow_inline_pages = false,
    };

    // 3. Inline base64 disabled by default -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page_b64\":\"TUtLVg==\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // 4. Path traversal, multimodal + offset, corrupt page, mismatched arch, mismatched system prompt,
    // and ALL active/malformed thinking/reasoning/effort/budget controls -> HTTP 400.
    const no_hmac_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &allowed };
    const bad_bodies = [_][]const u8{
        "{\"mongrel_kv_page\":\"../negative/bad_magic.bin\"}",
        "{\"mongrel_kv_page\":\"mkkv_nan_bf16.mkkv\"}",
        "{\"mongrel_kv_page\":\"mhsp_v2_int8_g32.mhsp\"}",
        "{\"mongrel_kv_page\":\"chsp_v2_int8_g32.chsp\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"enable_thinking\":true}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"enable_thinking\":\"false\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"enable_thinking\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"preserve_thinking\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"thinking\":{\"type\":\"enabled\"}}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"effort\":\"high\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"thinking_budget\":128}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":{\"reasoning_budget_tokens\":128}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"chat_template_kwargs\":\"bad\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":\"enabled\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"enabled\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"adaptive\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":2048}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking\":{\"type\":\"disabled\",\"enabled\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"output_config\":{\"effort\":\"high\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"output_config\":\"bad\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_effort\":\"high\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"effort\":\"high\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"enabled\":true}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"effort\":\"medium\"}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"budget_tokens\":256}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":{\"max_tokens\":256}}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning\":\"bad\"}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_budget_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"reasoning_budget\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking_budget\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"thinking_budget_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"max_thinking_tokens\":128}",
        "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_manifest_json\":\"{}\"}",
    };
    for (bad_bodies) |body| {
        const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }

    // Multimodal + non-zero offset -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":16}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, true, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // Bound bundle with wrong chat system prompt -> HTTP 400.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\",\"messages\":[{\"role\":\"system\",\"content\":\"wrong\"},{\"role\":\"user\",\"content\":\"q\"}]}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, sec_dir, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
    }

    // `/v1/completions` (`is_completions = true`) MUST fail closed unconditionally whenever
    // `system_prompt_sha256` is bound by policy OR by the verified manifest — even when equal to `sha256("")`.
    {
        const empty_sha = security.computeSha256Hex("");
        const comp_pol_body = try std.fmt.allocPrint(
            a,
            "{{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"prompt\":\"hello\",\"mongrel_kv_system_prompt_sha256\":\"{s}\"}}",
            .{empty_sha},
        );
        defer a.free(comp_pol_body);
        const p = try std.json.parseFromSlice(std.json.Value, a, comp_pol_body, .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, true, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"bound_page.mkkv\",\"prompt\":\"hello\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p.value.object, &lcfg, &geo, sec_dir, false, true, &prep) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep == null);
    }
    {
        // Even a companion manifest binding `system_prompt_sha256 == sha256("")` passes on chat
        // with empty system prompt, yet MUST fail closed HTTP 400 on `/v1/completions` (`is_completions = true`).
        var pid_buf: [64]u8 = undefined;
        const comp_dir = try std.fmt.bufPrint(&pid_buf, "/tmp/sushi_mk_comp_{d}", .{std.c.getpid()});
        const comp_dir_z = try a.dupeSentinel(u8, comp_dir, 0);
        defer a.free(comp_dir_z);
        _ = std.c.mkdir(comp_dir_z.ptr, 0o700);
        const page_dst = try std.fmt.allocPrintSentinel(a, "{s}/empty_sys.mkkv", .{comp_dir}, 0);
        defer a.free(page_dst);
        const mf_dst = try std.fmt.allocPrintSentinel(a, "{s}/empty_sys.manifest.json", .{comp_dir}, 0);
        defer a.free(mf_dst);
        defer {
            _ = std.c.unlink(page_dst.ptr);
            _ = std.c.unlink(mf_dst.ptr);
            _ = std.c.rmdir(comp_dir_z.ptr);
        }

        const page_bytes = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(page_bytes);
        {
            const fd = std.c.open(page_dst.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try testing.expectEqual(@as(isize, @intCast(page_bytes.len)), std.c.write(fd, page_bytes.ptr, page_bytes.len));
        }
        const empty_sha = security.computeSha256Hex("");
        const mf_json = try std.fmt.allocPrint(a, "{{\"system_prompt_sha256\":\"{s}\"}}", .{empty_sha});
        defer a.free(mf_json);
        {
            const fd = std.c.open(mf_dst.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
            try testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try testing.expectEqual(@as(isize, @intCast(mf_json.len)), std.c.write(fd, mf_json.ptr, mf_json.len));
        }

        const comp_dirs = [_][]const u8{comp_dir};
        const comp_cfg: mongrelkv.LaunchConfig = .{ .arena = .init(a), .allowed_dirs = &comp_dirs };
        const p_chat = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"empty_sys.mkkv\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer p_chat.deinit();
        var prep_chat: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p_chat.value.object, &comp_cfg, &geo, null, false, false, &prep_chat) == null);
        try testing.expect(prep_chat != null);
        prep_chat.?.deinit();

        const p_comp = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"empty_sys.mkkv\",\"prompt\":\"arbitrary attacker prefix\"}", .{});
        defer p_comp.deinit();
        var prep_comp: ?*mongrelkv.PreparedRequest = null;
        const rej = req_mod.prepareForRequest(a, p_comp.value.object, &comp_cfg, &geo, null, false, true, &prep_comp) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep_comp == null);
    }

    // Unsigned inline manifest rejected when server has no HMAC key; oversized inline manifest rejected.
    {
        const page_bytes = try readLocalFile(a, dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        defer a.free(page_bytes);
        const enc_len = std.base64.standard.Encoder.calcSize(page_bytes.len);
        const b64_buf = try a.alloc(u8, enc_len);
        defer a.free(b64_buf);
        _ = std.base64.standard.Encoder.encode(b64_buf, page_bytes);
        const forged_sys_sha = security.computeSha256Hex("trusted system");
        const forged_manifest = try std.fmt.allocPrint(a, "{{\"system_prompt_sha256\":\"{s}\"}}", .{forged_sys_sha});
        defer a.free(forged_manifest);

        try expectError(error.UnsignedClientManifest, security.loadInlinePageBase64(a, b64_buf, forged_manifest, null, .{
            .allow_inline_pages = true,
            .expected_system_prompt_sha256 = &forged_sys_sha,
        }));
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64(a, b64_buf, forged_manifest, null, .{
            .allow_inline_pages = true,
            .max_manifest_bytes = 8,
            .hmac_key = "some-key",
        }));
    }

    // Malformed / non-text system prompt blocks fail closed.
    {
        const malformed_bodies = [_][]const u8{
            "{\"system\":[{\"type\":\"text\",\"text\":\"ok\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}",
            "{\"system\":123}",
            "{\"instructions\":[\"bad\"]}",
            "{\"messages\":[{\"role\":\"system\",\"content\":[{\"type\":\"input_file\",\"file_id\":\"f1\"}]}]}",
        };
        for (malformed_bodies) |body| {
            const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
            defer p.deinit();
            try expectError(error.MalformedSystemPrompt, req_mod.extractEffectiveSystemPrompt(a, p.value.object));
        }
    }

    // Hybrid envelope fingerprint verification (positive + negative via mongrelkv.h).
    {
        const mhsp_raw = try readLocalFile(a, dir, "positive/mhsp_v2_int8_g32.mhsp");
        defer a.free(mhsp_raw);
        var env: mk.mk_hybrid_envelope_t = undefined;
        try testing.expectEqual(mk.MK_OK, mk.mk_hybrid_envelope_decode(mhsp_raw.ptr, mhsp_raw.len, &env));

        var vp: security.VerifiedPage = .{
            .bytes = mhsp_raw,
            .crc32 = security.computeCrc32(mhsp_raw),
            .sha256_hex = security.computeSha256Hex(mhsp_raw),
        };
        const hybrid_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "hybrid_mhsp" };

        var ok_staged = try page_mod.stageVerifiedPage(a, &vp, &hybrid_geo, .{
            .expected_model_fp = env.model_fingerprint,
            .expected_tokenizer_fp = env.tokenizer_fingerprint,
            .expected_adapter_fp = env.adapter_fingerprint,
            .expected_prefix_token_sha256 = env.prefix_token_sha256,
        });
        defer ok_staged.deinit();

        var bad_model = env.model_fingerprint;
        bad_model[0] ^= 0xff;
        try expectError(error.HybridFingerprintMismatch, page_mod.stageVerifiedPage(a, &vp, &hybrid_geo, .{
            .expected_model_fp = bad_model,
            .expected_tokenizer_fp = env.tokenizer_fingerprint,
        }));
    }

    // Valid sparse global-only MKKV v2 page with pos_offset = 64 stages cleanly with non-zero isolation salt.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"mkkv_v2_mixed_l23q8_restq4.mkkv\",\"mongrel_kv_pos_offset\":64,\"mongrel_kv_tenant_id\":\"tenant-a\"}", .{});
        defer p.deinit();
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(req_mod.prepareForRequest(a, p.value.object, &no_hmac_cfg, &geo, null, false, false, &prep) == null);
        try testing.expect(prep != null);
        defer prep.?.deinit();
        try testing.expectEqual(@as(u32, 64), prep.?.staged.pos_offset);
        try testing.expectEqual(@as(u32, 4), prep.?.staged.n_tokens);
        try testing.expect(prep.?.staged.sparse_swa_compacted);
        try testing.expect(prep.?.staged.cache_variant != 0);
        try testing.expect(std.mem.startsWith(u8, &prep.?.staged.isolation_salt, "mongrelkv:"));
    }
}

test "mongrelkv perf parity: stdlib SHA-256, CRC32, and combined checksum match canonical mongrelkv.h bit-for-bit" {
    const a = testing.allocator;
    const sizes = [_]usize{ 0, 1, 7, 31, 63, 64, 65, 1024, 65537 };
    for (sizes) |sz| {
        const buf = try a.alloc(u8, sz);
        defer a.free(buf);
        for (buf, 0..) |*b, idx| b.* = @truncate((idx *% 131) +% 17);

        const c_crc = mk.mk_crc32(if (buf.len == 0) null else buf.ptr, buf.len);
        try testing.expectEqual(c_crc, security.computeCrc32(buf));

        var c_dig: [32]u8 = undefined;
        mk.mk_sha256(if (buf.len == 0) null else buf.ptr, buf.len, &c_dig);
        var c_hex: [65]u8 = undefined;
        mk.mk_hex_encode(&c_dig, 32, &c_hex);
        const zig_hex = security.computeSha256Hex(buf);
        try testing.expectEqualStrings(c_hex[0..64], &zig_hex);

        const raw = "raw-sidecar-bytes-123";
        var c_comb: [32]u8 = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_combined_page_checksum(
            raw.ptr,
            raw.len,
            if (buf.len == 0) null else buf.ptr,
            buf.len,
            &c_comb,
        ));
        mk.mk_hex_encode(&c_comb, 32, &c_hex);
        const zig_comb = try security.computeCombinedChecksumHex(raw, if (buf.len == 0) null else buf);
        try testing.expectEqualStrings(c_hex[0..64], &zig_comb);
    }
}

test "mongrelkv perf parity: fused parallel BF16 staging matches C dequant + RoPE + transpose bit-exact across all MKKV quants & MHSP" {
    const a = testing.allocator;
    const geo = boltE4bGeometry();

    // Test multi-layer (4 global layers -> parallel std.Thread path, total_elems > 4096) across:
    // 1. v1 BF16, 2. v1 INT8_G32, 3. v1 INT4_G32, 4. v2 mixed (l23q8_restq4), both delta_pos=0 and delta_pos=+64/-32!
    const n_tokens: u32 = 32;
    const n_kv_heads: u16 = 2;
    const head_dim: u16 = 512;
    const elems: usize = @as(usize, n_tokens) * @as(usize, n_kv_heads) * @as(usize, head_dim);
    const layer_ids = [_]u16{ 5, 11, 17, 23 };

    var k_src: [4][]f32 = undefined;
    var v_src: [4][]f32 = undefined;
    for (0..4) |li| {
        k_src[li] = try a.alloc(f32, elems);
        v_src[li] = try a.alloc(f32, elems);
        for (0..elems) |idx| {
            const x: f32 = @floatFromInt(@as(i32, @intCast((idx *% 37 +% li *% 97) % 1021)) - 510);
            k_src[li][idx] = x * 0.0045;
            v_src[li][idx] = -x * 0.0038 + 0.07;
        }
    }
    defer for (0..4) |li| {
        a.free(k_src[li]);
        a.free(v_src[li]);
    };

    const Case = struct {
        is_v2: bool,
        quants: [4]mk.mk_mkkv_quant_t,
        pos_offset: u32,
        origin: u32,
    };
    const cases = [_]Case{
        .{ .is_v2 = false, .quants = .{ mk.MK_MKKV_QUANT_BF16, mk.MK_MKKV_QUANT_BF16, mk.MK_MKKV_QUANT_BF16, mk.MK_MKKV_QUANT_BF16 }, .pos_offset = 0, .origin = 0 },
        .{ .is_v2 = false, .quants = .{ mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_INT8_G32 }, .pos_offset = 0, .origin = 0 },
        .{ .is_v2 = false, .quants = .{ mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT4_G32 }, .pos_offset = 0, .origin = 0 },
        .{ .is_v2 = true, .quants = .{ mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT8_G32 }, .pos_offset = 0, .origin = 0 },
        .{ .is_v2 = true, .quants = .{ mk.MK_MKKV_QUANT_BF16, mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT8_G32 }, .pos_offset = 64, .origin = 0 },
        .{ .is_v2 = true, .quants = .{ mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT4_G32, mk.MK_MKKV_QUANT_INT8_G32, mk.MK_MKKV_QUANT_BF16 }, .pos_offset = 16, .origin = 48 },
        .{ .is_v2 = true, .quants = .{ mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, mk.MK_MKKV_QUANT_INT8_G32 }, .pos_offset = 0, .origin = 0 },
        .{ .is_v2 = true, .quants = .{ mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT, mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT, mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT, mk.MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT }, .pos_offset = 64, .origin = 0 },
    };

    const ref_k_thd = try a.alloc(f32, elems);
    defer a.free(ref_k_thd);
    const ref_v_thd = try a.alloc(f32, elems);
    defer a.free(ref_v_thd);
    const ref_k_bhtd = try a.alloc(f32, elems);
    defer a.free(ref_k_bhtd);
    const ref_v_bhtd = try a.alloc(f32, elems);
    defer a.free(ref_v_bhtd);
    const ref_k_bf16 = try a.alloc(u16, elems);
    defer a.free(ref_k_bf16);
    const ref_v_bf16 = try a.alloc(u16, elems);
    defer a.free(ref_v_bf16);

    for (cases) |tc| {
        var layers_in: [4]mk.mk_mkkv_layer_input_t = undefined;
        for (0..4) |li| {
            layers_in[li] = .{
                .layer_id = layer_ids[li],
                .is_global = 1,
                .head_dim = head_dim,
                .quant = tc.quants[li],
                .k_f32 = k_src[li].ptr,
                .v_f32 = v_src[li].ptr,
            };
        }
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const enc_st = if (tc.is_v2)
            mk.mk_mkkv_encode_v2(mk.MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads, &layers_in, layers_in.len, 1, &raw_ptr, &raw_len)
        else
            mk.mk_mkkv_encode_v1(mk.MK_SCOPE_FA_5_11_17_23, tc.quants[0], n_tokens, n_kv_heads, &layers_in, layers_in.len, 1, &raw_ptr, &raw_len);
        try testing.expectEqual(@as(c_int, mk.MK_OK), enc_st);
        defer mk.mk_free(raw_ptr);

        const blob = raw_ptr.?[0..raw_len];
        const sha = security.computeSha256Hex(blob);
        const crc = security.computeCrc32(blob);
        var vp: security.VerifiedPage = .{
            .bytes = blob,
            .crc32 = crc,
            .sha256_hex = sha,
            .captured_token_origin = tc.origin,
        };

        var staged = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
            .pos_offset = tc.pos_offset,
            .tenant_id = "parity-tenant",
            .strict_bolt_geometry = true,
        });
        defer staged.deinit();

        // Verify pinned wire TOCTOU integrity check (O(1))
        try staged.verifyStagedIntegrity(&sha, crc);
        try expectError(error.ToctouMismatch, staged.verifyStagedIntegrity(&sha, crc ^ 1));
        var bad_sha = sha;
        bad_sha[0] = if (bad_sha[0] == 'a') 'b' else 'a';
        try expectError(error.ToctouMismatch, staged.verifyStagedIntegrity(&bad_sha, crc));

        // Compare bit-for-bit against reference C dequant + RoPE + transpose + RNE BF16!
        var c_page: mk.mk_mkkv_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(blob.ptr, blob.len, 1, &c_page));
        defer mk.mk_mkkv_page_free(&c_page);

        const delta_pos: i64 = @as(i64, tc.pos_offset) - @as(i64, tc.origin);
        for (0..4) |li| {
            try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&c_page, li, ref_k_thd.ptr, ref_v_thd.ptr, elems));
            if (delta_pos != 0) {
                const lspec = geo.layerSpec(layer_ids[li]);
                try page_mod.rebaseRopeKeysF32(
                    ref_k_thd,
                    @as(usize, n_tokens) * @as(usize, n_kv_heads),
                    delta_pos,
                    lspec.rope_style,
                    head_dim,
                    lspec.rope_dim,
                    lspec.rope_base,
                    lspec.freq_scale,
                    lspec.has_k_norm_after_rope,
                    lspec.yarn_ext_factor,
                );
            }
            try page_mod.transposeThdToBhtdChecked(ref_k_thd, ref_k_bhtd, n_tokens, n_kv_heads, head_dim);
            try page_mod.transposeThdToBhtdChecked(ref_v_thd, ref_v_bhtd, n_tokens, n_kv_heads, head_dim);
            try page_mod.f32SliceToBf16Checked(ref_k_bhtd, ref_k_bf16);
            try page_mod.f32SliceToBf16Checked(ref_v_bhtd, ref_v_bf16);

            try testing.expectEqualSlices(u16, ref_k_bf16, staged.kv_layers[li].k_bhtd_bf16);
            try testing.expectEqualSlices(u16, ref_v_bf16, staged.kv_layers[li].v_bhtd_bf16);
        }
    }

    // Also verify MHSP Q8_0 and F16 fixtures match C dequant + transpose + RNE BF16 bit-exact!
    const dir = (try findConformanceDir(a)) orelse return;
    defer a.free(dir);
    const mhsp_paths = [_][]const u8{
        "positive/mhsp_v1.mhsp",
        "positive/mhsp_v2_int8_g32.mhsp",
        "positive/mhsp_v2_bf16.mhsp",
    };
    const hybrid_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp, .model_type = "hybrid_mhsp" };
    for (mhsp_paths) |rel| {
        const raw = try readLocalFile(a, dir, rel);
        defer a.free(raw);
        var vp: security.VerifiedPage = .{
            .bytes = raw,
            .crc32 = security.computeCrc32(raw),
            .sha256_hex = security.computeSha256Hex(raw),
        };
        var staged = try page_mod.stageVerifiedPage(a, &vp, &hybrid_geo, .{});
        defer staged.deinit();

        var c_mhsp: mk.mk_mhsp_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_decode(raw.ptr, raw.len, &c_mhsp));
        defer mk.mk_mhsp_page_free(&c_mhsp);

        const kv_elems: usize = @as(usize, c_mhsp.envelope.n_pos) * @as(usize, c_mhsp.header.n_kv_heads) * @as(usize, c_mhsp.header.head_dim);
        const rk_thd = try a.alloc(f32, kv_elems);
        defer a.free(rk_thd);
        const rv_thd = try a.alloc(f32, kv_elems);
        defer a.free(rv_thd);
        const rk_bhtd = try a.alloc(f32, kv_elems);
        defer a.free(rk_bhtd);
        const rv_bhtd = try a.alloc(f32, kv_elems);
        defer a.free(rv_bhtd);
        const rk_bf16 = try a.alloc(u16, kv_elems);
        defer a.free(rk_bf16);
        const rv_bf16 = try a.alloc(u16, kv_elems);
        defer a.free(rv_bf16);

        var kv_idx: usize = 0;
        for (0..c_mhsp.n_layer_rows) |ri| {
            const layer = c_mhsp.layers[ri];
            if (layer.row.layer_type == mk.MK_MHSP_LAYER_TYPE_QSA and (layer.row.presence & mk.MK_MHSP_PRESENCE_KV) != 0) {
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(layer.k_bytes, layer.kv_bytes_len, c_mhsp.header.kv_type, c_mhsp.envelope.n_pos, c_mhsp.header.n_kv_heads, c_mhsp.header.head_dim, rk_thd.ptr, kv_elems));
                try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_hybrid_kv_dequantize(layer.v_bytes, layer.kv_bytes_len, c_mhsp.header.kv_type, c_mhsp.envelope.n_pos, c_mhsp.header.n_kv_heads, c_mhsp.header.head_dim, rv_thd.ptr, kv_elems));
                try page_mod.transposeThdToBhtdChecked(rk_thd, rk_bhtd, c_mhsp.envelope.n_pos, c_mhsp.header.n_kv_heads, c_mhsp.header.head_dim);
                try page_mod.transposeThdToBhtdChecked(rv_thd, rv_bhtd, c_mhsp.envelope.n_pos, c_mhsp.header.n_kv_heads, c_mhsp.header.head_dim);
                try page_mod.f32SliceToBf16Checked(rk_bhtd, rk_bf16);
                try page_mod.f32SliceToBf16Checked(rv_bhtd, rv_bf16);
                try testing.expectEqualSlices(u16, rk_bf16, staged.kv_layers[kv_idx].k_bhtd_bf16);
                try testing.expectEqualSlices(u16, rv_bf16, staged.kv_layers[kv_idx].v_bhtd_bf16);
                kv_idx += 1;
            }
        }
        try testing.expectEqual(kv_idx, staged.kv_layers.len);
    }
}

test "mongrelkv perf negative: BF16 overflow, NaN/Inf, non-canonical INT8, and direct confined bundle sidecars fail closed" {
    const a = testing.allocator;

    // 1. BF16 conversion rejects NaN, Inf, and finite f32 values that round-overflow to BF16 Inf.
    try expectError(error.NonFiniteValue, page_mod.f32ToBf16RneFinite(std.math.nan(f32)));
    try expectError(error.NonFiniteValue, page_mod.f32ToBf16RneFinite(std.math.inf(f32)));
    try expectError(error.NonFiniteValue, page_mod.f32ToBf16RneFinite(-std.math.inf(f32)));
    try expectError(error.NonFiniteValue, page_mod.f32ToBf16RneFinite(@bitCast(@as(u32, 0x7F7F_8000))));
    try expectError(error.NonFiniteValue, page_mod.f16ToF32Finite(0x7C00)); // +Inf
    try expectError(error.NonFiniteValue, page_mod.f16ToF32Finite(0x7E00)); // NaN
    try testing.expect(!page_mod.bf16IsFinite(0x7F80));
    try testing.expect(!page_mod.bf16IsFinite(0xFF80));
    try testing.expect(!page_mod.bf16IsFinite(0x7FC0));
    try testing.expect(page_mod.bf16IsFinite(0x7F7F));

    // 2. Direct confined bundle loader: absolute path inside allowlist, symlinked sidecar rejected fail-closed!
    var pid_buf: [64]u8 = undefined;
    const base_dir = try std.fmt.bufPrint(&pid_buf, "/tmp/sushi_mk_direct_{d}", .{std.c.getpid()});
    const base_z = try a.dupeSentinel(u8, base_dir, 0);
    defer a.free(base_z);
    _ = std.c.mkdir(base_z.ptr, 0o700);
    defer {
        const files = [_][]const u8{ "p.mkkv", "p.manifest.json", "evil_target.json", "leaf.mkkv", "leaf.mkkv.manifest.json" };
        for (files) |f| {
            if (std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ base_dir, f }, 0)) |p| {
                _ = std.c.unlink(p.ptr);
                a.free(p);
            } else |_| {}
        }
        _ = std.c.rmdir(base_z.ptr);
    }

    const p_path = try std.fmt.allocPrintSentinel(a, "{s}/p.mkkv", .{base_dir}, 0);
    defer a.free(p_path);
    const evil_path = try std.fmt.allocPrintSentinel(a, "{s}/evil_target.json", .{base_dir}, 0);
    defer a.free(evil_path);
    const sym_mf = try std.fmt.allocPrintSentinel(a, "{s}/p.manifest.json", .{base_dir}, 0);
    defer a.free(sym_mf);
    {
        const fd = std.c.open(p_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.write(fd, "MKKV-DATA", 9);
    }
    {
        const fd = std.c.open(evil_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.write(fd, "{}", 2);
    }
    // Load via absolute path inside allowlist succeeds cleanly without sidecar symlink.
    const dirs = [_][]const u8{base_dir};
    {
        var loaded = try security.loadConfinedPage(a, p_path, .{ .allowed_dirs = &dirs });
        defer loaded.deinit(a);
        try testing.expectEqualStrings("MKKV-DATA", loaded.bytes);
        try testing.expect(!loaded.has_manifest);
    }
    // Symlinked sidecar manifest MUST fail closed!
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(evil_path.ptr, sym_mf.ptr));
    try expectError(error.PathEscapesAllowlist, security.loadConfinedPage(a, "p.mkkv", .{ .allowed_dirs = &dirs }));

    // Fallback `<leaf>.manifest.json` discovery works cleanly on direct confined loader.
    const leaf_path = try std.fmt.allocPrintSentinel(a, "{s}/leaf.mkkv", .{base_dir}, 0);
    defer a.free(leaf_path);
    const leaf_mf = try std.fmt.allocPrintSentinel(a, "{s}/leaf.mkkv.manifest.json", .{base_dir}, 0);
    defer a.free(leaf_mf);
    {
        const fd = std.c.open(leaf_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.write(fd, "MKKV-LEAF", 9);
    }
    {
        const fd = std.c.open(leaf_mf.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.write(fd, "{\"captured_token_origin\":12}", 28);
    }
    {
        var loaded = try security.loadConfinedPage(a, "leaf.mkkv", .{ .allowed_dirs = &dirs });
        defer loaded.deinit(a);
        try testing.expect(loaded.has_manifest);
        try testing.expectEqual(@as(u32, 12), loaded.captured_token_origin);
    }
}

fn buildScope8Bf16TestWire(
    a: std.mem.Allocator,
    ver: u16,
    nkv: u16,
    ntok: u32,
    lids: []const u16,
    hd: u16,
    v1_is_glob: u8,
) ![]u8 {
    const dlen: u32 = ntok * @as(u32, nkv) * @as(u32, hd) * 2;
    const desc_len: usize = if (ver == 1) 22 else 24;
    const total = 20 + lids.len * (desc_len + 2 * @as(usize, dlen));
    const buf = try a.alloc(u8, total);
    var p: usize = 0;
    @memcpy(buf[p .. p + 4], "MKKV");
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], ver, .little);
    p += 2;
    buf[p] = 8;
    p += 1;
    buf[p] = if (ver == 1) 0 else 0xFF;
    p += 1;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], nkv, .little);
    p += 2;
    std.mem.writeInt(u32, buf[p..][0..4], ntok, .little);
    p += 4;
    std.mem.writeInt(u16, buf[p..][0..2], @intCast(lids.len), .little);
    p += 2;
    std.mem.writeInt(u16, buf[p..][0..2], 0, .little);
    p += 2;
    for (lids) |lid| {
        std.mem.writeInt(u16, buf[p..][0..2], lid, .little);
        p += 2;
        std.mem.writeInt(u16, buf[p..][0..2], hd, .little);
        p += 2;
        if (ver == 1) {
            buf[p] = v1_is_glob;
            buf[p + 1] = 0;
            p += 2;
        } else {
            buf[p] = 1;
            buf[p + 1] = 0;
            buf[p + 2] = 0;
            buf[p + 3] = 0;
            p += 4;
        }
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], dlen, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        std.mem.writeInt(u32, buf[p..][0..4], 0, .little);
        p += 4;
        var bi: usize = 0;
        while (bi < 2 * @as(usize, dlen)) : (bi += 2) {
            buf[p + bi] = 0x80;
            buf[p + bi + 1] = 0x3F;
        }
        p += 2 * @as(usize, dlen);
    }
    return buf;
}

test "gemma4 30L/60L/E2B scope_id=8 generic_global asymmetric kv_heads and 24L fail-closed" {
    const a = testing.allocator;

    // 1. Gemma 4 30L (global [5,11,17,23,29] with 2 KV heads, SWA with 8 KV heads)
    var layers30: [30]mongrelkv.LayerSpec = undefined;
    for (0..30) |i| {
        const is_g = (i == 5 or i == 11 or i == 17 or i == 23 or i == 29);
        layers30[i] = .{
            .kind = if (is_g) .full else .sliding,
            .head_dim = if (is_g) 512 else 256,
            .n_kv_heads = if (is_g) 2 else 8,
            .rope_dim = 128,
            .rope_base = 1_000_000.0,
            .rope_style = .proportional,
        };
    }
    const geo30: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 30,
        .max_context = 131072,
        .n_kv_heads = 8, // SWA head count != global (2)
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .layers = &layers30,
    };
    const w30 = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 5, 11, 17, 23, 29 }, 512, 1);
    defer a.free(w30);
    var vp30: security.VerifiedPage = .{ .bytes = w30, .crc32 = security.computeCrc32(w30), .sha256_hex = security.computeSha256Hex(w30) };
    var st30 = try page_mod.stageVerifiedPage(a, &vp30, &geo30, .{ .pos_offset = 16 });
    defer st30.deinit();
    try testing.expectEqual(@as(usize, 5), st30.kv_layers.len);
    try expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp30, &geo30, .{ .strict_bolt_geometry = true }));

    // 2. 24L page missing layer 29 MUST fail closed on 30L!
    const w24 = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 5, 11, 17, 23 }, 512, 1);
    defer a.free(w24);
    var vp24: security.VerifiedPage = .{ .bytes = w24, .crc32 = security.computeCrc32(w24), .sha256_hex = security.computeSha256Hex(w24) };
    try expectError(error.GeometryMismatch, page_mod.stageVerifiedPage(a, &vp24, &geo30, .{}));

    // 3. Gemma 4 60L (4 global / 16 SWA KV heads) v1
    var layers60: [60]mongrelkv.LayerSpec = undefined;
    for (0..60) |i| {
        const is_g = ((i + 1) % 6 == 0);
        layers60[i] = .{
            .kind = if (is_g) .full else .sliding,
            .head_dim = if (is_g) 512 else 256,
            .n_kv_heads = if (is_g) 4 else 16,
            .rope_dim = 128,
            .rope_base = 1_000_000.0,
            .rope_style = .proportional,
        };
    }
    const geo60: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 60,
        .max_context = 131072,
        .n_kv_heads = 16,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .layers = &layers60,
    };
    const w60 = try buildScope8Bf16TestWire(a, 1, 4, 2, &.{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 }, 512, 1);
    defer a.free(w60);
    var vp60: security.VerifiedPage = .{ .bytes = w60, .crc32 = security.computeCrc32(w60), .sha256_hex = security.computeSha256Hex(w60) };
    var st60 = try page_mod.stageVerifiedPage(a, &vp60, &geo60, .{});
    defer st60.deinit();
    try testing.expectEqual(@as(usize, 10), st60.kv_layers.len);

    // 4. Gemma 4 E2B ([4,9,14], 1 global / 4 SWA KV heads)
    var layers15: [15]mongrelkv.LayerSpec = undefined;
    for (0..15) |i| {
        const is_g = (i == 4 or i == 9 or i == 14);
        layers15[i] = .{
            .kind = if (is_g) .full else .sliding,
            .head_dim = if (is_g) 512 else 256,
            .n_kv_heads = if (is_g) 1 else 4,
            .rope_dim = 128,
            .rope_base = 1_000_000.0,
            .rope_style = .proportional,
        };
    }
    const geo15: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 15,
        .max_context = 131072,
        .n_kv_heads = 4,
        .head_dim = 256,
        .global_head_dim = 512,
        .has_sliding_window = true,
        .sliding_window = 512,
        .layers = &layers15,
    };
    const w15 = try buildScope8Bf16TestWire(a, 2, 1, 3, &.{ 4, 9, 14 }, 512, 1);
    defer a.free(w15);
    var vp15: security.VerifiedPage = .{ .bytes = w15, .crc32 = security.computeCrc32(w15), .sha256_hex = security.computeSha256Hex(w15) };
    var st15 = try page_mod.stageVerifiedPage(a, &vp15, &geo15, .{});
    defer st15.deinit();
    try testing.expectEqual(@as(usize, 3), st15.kv_layers.len);

    // 5. Negatives
    const bad_nonasc = try buildScope8Bf16TestWire(a, 2, 2, 1, &.{ 11, 5 }, 64, 1);
    defer a.free(bad_nonasc);
    const bad_v1loc = try buildScope8Bf16TestWire(a, 1, 2, 1, &.{ 5, 11 }, 64, 0);
    defer a.free(bad_v1loc);
    const bad_empty = try buildScope8Bf16TestWire(a, 2, 2, 1, &.{}, 64, 1);
    defer a.free(bad_empty);
    var lids65: [65]u16 = undefined;
    for (0..65) |i| lids65[i] = @intCast(i);
    const bad_65 = try buildScope8Bf16TestWire(a, 2, 1, 1, &lids65, 32, 1);
    defer a.free(bad_65);
    for ([_][]u8{ bad_nonasc, bad_v1loc, bad_empty, bad_65 }) |bad| {
        var vp_bad: security.VerifiedPage = .{ .bytes = bad, .crc32 = security.computeCrc32(bad), .sha256_hex = security.computeSha256Hex(bad) };
        try testing.expect(if (page_mod.stageVerifiedPage(a, &vp_bad, &geo30, .{})) |_| false else |_| true);
    }
}

test "mongrelkv temporal validity: valid_from_ts and valid_to_ts bounds fail closed" {
    const a = testing.allocator;
    const raw = try buildScope8Bf16TestWire(a, 2, 2, 2, &.{ 0, 1 }, 32, 1);
    defer a.free(raw);

    const m_window =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[0,0]," ++
        "\"policy_generation\":0,\"transaction_generation\":0,\"valid_from_ts\":1700000000,\"valid_to_ts\":1700003600," ++
        "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[]," ++
        "\"byte_token_map\":[],\"embedder_fingerprint\":\"\",\"representation_kind\":\"\",\"model_fingerprint\":\"\"," ++
        "\"adapter_fingerprint\":null,\"layer_set\":[],\"shape\":[],\"dtype\":\"\",\"quantization\":\"\"," ++
        "\"position_contract\":\"\",\"payload_reference\":\"\",\"checksum\":\"\"}";

    try expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_window, null, .{ .current_unix_ts = 1699999999 }),
    );
    try expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_window, null, .{ .current_unix_ts = 1700003601 }),
    );
    {
        var vp_lo = try security.verifyPageAndManifest(a, try a.dupe(u8, raw), m_window, null, .{ .current_unix_ts = 1700000000 });
        defer vp_lo.deinit(a);
        try testing.expectEqual(@as(i64, 1700000000), vp_lo.valid_from_ts);
        try testing.expectEqual(@as(i64, 1700003600), vp_lo.valid_to_ts);
    }
    {
        var vp_hi = try security.verifyPageAndManifest(a, try a.dupe(u8, raw), m_window, null, .{ .current_unix_ts = 1700003600 });
        defer vp_hi.deinit(a);
    }
    const m_inv =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[0,0]," ++
        "\"policy_generation\":0,\"transaction_generation\":0,\"valid_from_ts\":2000,\"valid_to_ts\":1000," ++
        "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[]," ++
        "\"byte_token_map\":[],\"embedder_fingerprint\":\"\",\"representation_kind\":\"\",\"model_fingerprint\":\"\"," ++
        "\"adapter_fingerprint\":null,\"layer_set\":[],\"shape\":[],\"dtype\":\"\",\"quantization\":\"\"," ++
        "\"position_contract\":\"\",\"payload_reference\":\"\",\"checksum\":\"\"}";
    try expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_inv, null, .{ .current_unix_ts = 1500 }),
    );
    // Wall clock check when current_unix_ts is omitted rejects expired 2023 window.
    try expectError(
        error.ExpiredOrNotYetValid,
        security.verifyPageAndManifest(a, raw, m_window, null, .{}),
    );
}

test "mongrelkv arch-before-decode: mismatched geo.arch rejects MHSP and CHSP before wire decoding" {
    const a = testing.allocator;
    // Truncated / malformed MHSP and CHSP headers that would fail with DecodeFailed if mk_*_decode ran first.
    const bad_mhsp = try a.dupe(u8, "MHSP\x02\x00\x00\x00BAD");
    defer a.free(bad_mhsp);
    var vp_m: security.VerifiedPage = .{
        .bytes = bad_mhsp,
        .crc32 = security.computeCrc32(bad_mhsp),
        .sha256_hex = security.computeSha256Hex(bad_mhsp),
    };
    const gemma_geo = boltE4bGeometry();
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &vp_m, &gemma_geo, .{}));

    const bad_chsp = try a.dupe(u8, "CHSP\x02\x00\x00\x00BAD");
    defer a.free(bad_chsp);
    var vp_c: security.VerifiedPage = .{
        .bytes = bad_chsp,
        .crc32 = security.computeCrc32(bad_chsp),
        .sha256_hex = security.computeSha256Hex(bad_chsp),
    };
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &vp_c, &gemma_geo, .{}));
    const qwen_geo: mongrelkv.ModelGeometry = .{ .arch = .hybrid_mhsp };
    try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &vp_c, &qwen_geo, .{}));
}

test "mongrelkv transactional rollback: mid-loop KV failure leaves CpuReferenceCache intact" {
    const a = testing.allocator;
    var layers = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 3,
        .max_context = 4096,
        .n_kv_heads = 2,
        .head_dim = 32,
        .layers = &layers,
    };
    const raw = try buildScope8Bf16TestWire(a, 2, 2, 4, &.{ 0, 1, 2 }, 32, 1);
    defer a.free(raw);
    const sha = security.computeSha256Hex(raw);
    const crc = security.computeCrc32(raw);
    var vp: security.VerifiedPage = .{ .bytes = raw, .crc32 = crc, .sha256_hex = sha };

    // From empty cache (pos_offset == 0): failure at layer 2 scrubs layers 0 and 1.
    var st0 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{ .pos_offset = 0 });
    defer st0.deinit();
    var c0 = try mongrelkv.CpuReferenceCache.init(a, 3);
    defer c0.deinit();
    c0.fail_kv_layer_index = 2;
    try expectError(error.OutOfMemory, c0.hydrateAtomic(&st0, &sha, crc));
    try testing.expectEqual(@as(u32, 0), c0.step);
    for (0..3) |li| {
        try testing.expect(!c0.layers[li].initialized);
        try testing.expectEqual(@as(u32, 0), c0.layers[li].offset);
        try testing.expectEqual(@as(usize, 0), c0.layers[li].k_bhtd_bf16.items.len);
    }

    // From pre-populated prefix (pos_offset == 2): failure at layer 2 preserves [0..2) bit-identically.
    var st2 = try page_mod.stageVerifiedPage(a, &vp, &geo, .{ .pos_offset = 2 });
    defer st2.deinit();
    var c2 = try mongrelkv.CpuReferenceCache.init(a, 3);
    defer c2.deinit();
    var pk: [2 * 2 * 32]u16 = undefined;
    var pv: [2 * 2 * 32]u16 = undefined;
    for (0..pk.len) |i| {
        pk[i] = try page_mod.f32ToBf16RneFinite(@as(f32, @floatFromInt(i % 13)) * 0.25);
        pv[i] = try page_mod.f32ToBf16RneFinite(@as(f32, @floatFromInt((i + 3) % 11)) * -0.125);
    }
    for (0..3) |li| try c2.layers[li].appendBhtdBf16(a, 2, 2, 32, &pk, &pv);
    c2.step = 2;
    c2.fail_kv_layer_index = 2;
    try expectError(error.OutOfMemory, c2.hydrateAtomic(&st2, &sha, crc));
    try testing.expectEqual(@as(u32, 2), c2.step);
    for (0..3) |li| {
        try testing.expectEqual(@as(u32, 2), c2.layers[li].offset);
        try testing.expectEqualSlices(u16, &pk, c2.layers[li].k_bhtd_bf16.items);
        try testing.expectEqualSlices(u16, &pv, c2.layers[li].v_bhtd_bf16.items);
    }
}

test "mongrelkv pure-GQA partial-overlap slice-injection preserves RoPE delta_pos and salted prefix isolation" {
    const a = testing.allocator;
    var layers = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
    };
    const pure_geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 2,
        .max_context = 4096,
        .n_kv_heads = 2,
        .head_dim = 32,
        .layers = &layers,
    };
    const nh: usize = 2;
    const nt: usize = 6;
    const hd: usize = 32;
    const wire = try buildScope8Bf16TestWire(a, 2, nh, nt, &.{ 0, 1 }, hd, 1);
    defer a.free(wire);
    const dlen: usize = nt * nh * hd * 2;
    for (0..2) |li| {
        const base = 20 + li * (24 + 2 * dlen) + 24;
        for (0..(2 * nt * nh * hd)) |idx| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx + li * 7) % 29)) - 14)) * 0.125;
            const bits = try page_mod.f32ToBf16RneFinite(val);
            std.mem.writeInt(u16, wire[base + idx * 2 ..][0..2], bits, .little);
        }
    }
    const sha = security.computeSha256Hex(wire);
    const crc = security.computeCrc32(wire);
    var vp: security.VerifiedPage = .{ .bytes = wire, .crc32 = crc, .sha256_hex = sha, .captured_token_origin = 4 };

    var staged = try page_mod.stageVerifiedPage(a, &vp, &pure_geo, .{ .pos_offset = 10, .tenant_id = "tenant-a" });
    defer staged.deinit();
    try testing.expect(staged.isCompletePureAttentionMkkv());

    var full_cache = try mongrelkv.CpuReferenceCache.init(a, 2);
    defer full_cache.deinit();
    const pref_k = try a.alloc(u16, nh * 10 * hd);
    defer a.free(pref_k);
    const pref_v = try a.alloc(u16, nh * 10 * hd);
    defer a.free(pref_v);
    @memset(pref_k, try page_mod.f32ToBf16RneFinite(0.5));
    @memset(pref_v, try page_mod.f32ToBf16RneFinite(-0.25));
    for (0..2) |li| try full_cache.layers[li].appendBhtdBf16(a, nh, 10, hd, pref_k, pref_v);
    full_cache.step = 10;
    try full_cache.hydrateAtomic(&staged, &sha, crc);
    try testing.expectEqual(@as(u32, 16), full_cache.step);

    // Partial-overlap cache holds [0..13) (10 prefix + first 3 rebased page tokens).
    var partial_cache = try mongrelkv.CpuReferenceCache.init(a, 2);
    defer partial_cache.deinit();
    for (0..2) |li| {
        const sub_k = try a.alloc(u16, nh * 13 * hd);
        defer a.free(sub_k);
        const sub_v = try a.alloc(u16, nh * 13 * hd);
        defer a.free(sub_v);
        for (0..nh) |h| {
            @memcpy(sub_k[h * 13 * hd .. (h + 1) * 13 * hd], full_cache.layers[li].k_bhtd_bf16.items[h * 16 * hd .. h * 16 * hd + 13 * hd]);
            @memcpy(sub_v[h * 13 * hd .. (h + 1) * 13 * hd], full_cache.layers[li].v_bhtd_bf16.items[h * 16 * hd .. h * 16 * hd + 13 * hd]);
        }
        try partial_cache.layers[li].appendBhtdBf16(a, nh, 13, hd, sub_k, sub_v);
    }
    partial_cache.step = 13;

    const written = try partial_cache.hydrateSliceAtomic(&staged, &sha, crc);
    try testing.expectEqual(@as(u32, 3), written);
    try testing.expectEqual(@as(u32, 16), partial_cache.step);
    for (0..2) |li| {
        try testing.expectEqualSlices(u16, full_cache.layers[li].k_bhtd_bf16.items, partial_cache.layers[li].k_bhtd_bf16.items);
        try testing.expectEqualSlices(u16, full_cache.layers[li].v_bhtd_bf16.items, partial_cache.layers[li].v_bhtd_bf16.items);
    }
    // Already covered skips all writes.
    try testing.expectEqual(@as(u32, 0), try partial_cache.hydrateSliceAtomic(&staged, &sha, crc));

    // Salted prefix key preserves alignment & isolates distinct page digests.
    const prompt = [_]u32{ 10, 20, 30, 40, 50 };
    const k1 = try mongrelkv.buildSaltedPrefixKey(a, &prompt, 2, 3, &sha);
    defer a.free(k1);
    try testing.expectEqual(@as(usize, 8), k1.len);
    try testing.expectEqualSlices(u32, &.{ 10, 20 }, k1[0..2]);
    try testing.expectEqualSlices(u32, &.{ 30, 40, 50 }, k1[5..8]);
    var sha2 = sha;
    sha2[0] = if (sha2[0] == 'a') 'b' else 'a';
    const k2 = try mongrelkv.buildSaltedPrefixKey(a, &prompt, 2, 3, &sha2);
    defer a.free(k2);
    try testing.expect(k1[2] != k2[2]);
}

test "mongrelkv admission cache: TOCTOU-safe digest cache default and opt-in immutable path cache" {
    const a = testing.allocator;
    mongrelkv.clearAdmissionCaches();
    defer mongrelkv.clearAdmissionCaches();

    const tmp_dir = "/tmp/sushi_mk_cache_test";
    _ = std.c.mkdir(tmp_dir, 0o755);
    const page_path = "/tmp/sushi_mk_cache_test/page.mkkv";
    const man_path = "/tmp/sushi_mk_cache_test/page.mkkv.manifest.json";
    defer {
        _ = std.c.unlink(page_path);
        _ = std.c.unlink(man_path);
        _ = std.c.rmdir(tmp_dir);
    }

    const w1 = try buildScope8Bf16TestWire(a, 2, 2, 2, &.{ 0, 1 }, 32, 1);
    defer a.free(w1);
    {
        const fd = std.c.open(page_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        try testing.expectEqual(@as(isize, @intCast(w1.len)), std.c.write(fd, w1.ptr, w1.len));
    }
    const m_body =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[0,0]," ++
        "\"policy_generation\":0,\"transaction_generation\":0,\"valid_from_ts\":100,\"valid_to_ts\":200," ++
        "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[]," ++
        "\"byte_token_map\":[],\"embedder_fingerprint\":\"\",\"representation_kind\":\"\",\"model_fingerprint\":\"\"," ++
        "\"adapter_fingerprint\":null,\"layer_set\":[],\"shape\":[],\"dtype\":\"\",\"quantization\":\"\"," ++
        "\"position_contract\":\"\",\"payload_reference\":\"\",\"checksum\":\"\"}";
    {
        const fd = std.c.open(man_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        try testing.expectEqual(@as(isize, @intCast(m_body.len)), std.c.write(fd, m_body.ptr, m_body.len));
    }

    var layers = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 32, .n_kv_heads = 2, .rope_dim = 32, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 2,
        .max_context = 4096,
        .n_kv_heads = 2,
        .head_dim = 32,
        .layers = &layers,
    };
    const allowed = [_][]const u8{tmp_dir};
    const p = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"page.mkkv\"}", .{});
    defer p.deinit();

    // 1. Default (`immutable_page_cache = false`): reads disk EVERY request (TOCTOU-safe) and hits digest cache on unchanged digest.
    const cfg_default: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .current_unix_ts = 150,
    };
    try testing.expect(!cfg_default.immutable_page_cache);
    {
        var prep1: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_default, &geo, null, false, false, &prep1) == null);
        prep1.?.deinit();
        const s1 = mongrelkv.admissionCacheStats();
        try testing.expectEqual(@as(u64, 1), s1.disk_reads);
        try testing.expectEqual(@as(u64, 1), s1.stage_misses);
        try testing.expectEqual(@as(u64, 0), s1.digest_hits);

        var prep2: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_default, &geo, null, false, false, &prep2) == null);
        prep2.?.deinit();
        const s2 = mongrelkv.admissionCacheStats();
        try testing.expectEqual(@as(u64, 2), s2.disk_reads);
        try testing.expectEqual(@as(u64, 1), s2.stage_misses);
        try testing.expectEqual(@as(u64, 1), s2.digest_hits);
    }

    // Mutate the on-disk file: default mode MUST detect the new bytes & new SHA-256!
    const w2 = try a.dupe(u8, w1);
    defer a.free(w2);
    w2[w2.len - 2] = 0x00;
    w2[w2.len - 1] = 0x40; // 2.0 in BF16
    {
        const fd = std.c.open(page_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        try testing.expectEqual(@as(isize, @intCast(w2.len)), std.c.write(fd, w2.ptr, w2.len));
    }
    const sha2 = security.computeSha256Hex(w2);
    {
        var prep3: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_default, &geo, null, false, false, &prep3) == null);
        defer prep3.?.deinit();
        try testing.expectEqualStrings(&sha2, &prep3.?.pinned_sha256);
    }

    // 2. Opt-in `immutable_page_cache = true`: warm hit skips disk read AND still enforces temporal expiry & CRC32!
    mongrelkv.clearAdmissionCaches();
    const cfg_imm: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .immutable_page_cache = true,
        .current_unix_ts = 150,
    };
    {
        var prep1: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_imm, &geo, null, false, false, &prep1) == null);
        prep1.?.deinit();
        const s1 = mongrelkv.admissionCacheStats();
        try testing.expectEqual(@as(u64, 1), s1.disk_reads);
        try testing.expectEqual(@as(u64, 0), s1.immutable_hits);

        var prep2: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_imm, &geo, null, false, false, &prep2) == null);
        prep2.?.deinit();
        const s2 = mongrelkv.admissionCacheStats();
        try testing.expectEqual(@as(u64, 1), s2.disk_reads);
        try testing.expectEqual(@as(u64, 1), s2.immutable_hits);
    }
    // Even on immutable cache hit, expired timestamp MUST fail closed!
    const cfg_imm_expired: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .immutable_page_cache = true,
        .current_unix_ts = 250,
    };
    {
        var prep_exp: ?*mongrelkv.PreparedRequest = null;
        const rej = mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_imm_expired, &geo, null, false, false, &prep_exp) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 400), rej.code);
        try testing.expect(prep_exp == null);
    }
    // Explicit invalidation forces a fresh disk read.
    mongrelkv.invalidateImmutableCache();
    {
        var prep_re: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, p.value.object, &cfg_imm, &geo, null, false, false, &prep_re) == null);
        prep_re.?.deinit();
        const s3 = mongrelkv.admissionCacheStats();
        try testing.expectEqual(@as(u64, 2), s3.disk_reads);
    }
}

test "mongrelkv v1.2.0: scope_id=9 generic_mla (layer_quant_id 6/7) parses K-only via mongrelkv.h and fails closed on stageMkkv" {
    const a = testing.allocator;
    const geo = boltE4bGeometry();
    const specs = [_]struct { quant: mk.mk_mkkv_quant_t, hd: u16 }{
        .{ .quant = mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT, .hd = 512 },
        .{ .quant = mk.MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512, .hd = 576 },
    };
    for (specs) |sp| {
        const n_tokens: u32 = 2;
        const elems: usize = @as(usize, n_tokens) * @as(usize, sp.hd);
        const k_src = try a.alloc(f32, elems);
        defer a.free(k_src);
        for (0..elems) |i| {
            k_src[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
        }
        var layers_in = [_]mk.mk_mkkv_layer_input_t{.{
            .layer_id = 0,
            .is_global = 1,
            .head_dim = sp.hd,
            .quant = sp.quant,
            .k_f32 = k_src.ptr,
            .v_f32 = null,
        }};
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(
            @as(c_int, mk.MK_OK),
            mk.mk_mkkv_encode_v2(mk.MK_SCOPE_GENERIC_MLA, n_tokens, 1, &layers_in, layers_in.len, 0, &raw_ptr, &raw_len),
        );
        defer mk.mk_free(raw_ptr);
        const blob = raw_ptr.?[0..raw_len];

        // strict_bolt_geometry=1 must fail closed on scope_id=9
        var strict_page: mk.mk_mkkv_page_t = undefined;
        try testing.expect(mk.mk_mkkv_parse(blob.ptr, blob.len, 1, &strict_page) != mk.MK_OK);

        // Relaxed parse + K-only dequantize (v=NULL) succeeds
        var mla_page: mk.mk_mkkv_page_t = undefined;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_parse(blob.ptr, blob.len, 0, &mla_page));
        defer mk.mk_mkkv_page_free(&mla_page);
        try testing.expectEqual(@as(mk.mk_mkkv_scope_t, mk.MK_SCOPE_GENERIC_MLA), mla_page.scope);
        const k_out = try a.alloc(f32, elems);
        defer a.free(k_out);
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_dequantize_layer(&mla_page, 0, k_out.ptr, null, elems));

        // Staging K-only MLA into standard attention geometry fails closed with UnsupportedArchitecture
        var vp: security.VerifiedPage = .{
            .bytes = blob,
            .crc32 = security.computeCrc32(blob),
            .sha256_hex = security.computeSha256Hex(blob),
        };
        try expectError(error.UnsupportedArchitecture, page_mod.stageVerifiedPage(a, &vp, &geo, .{ .strict_bolt_geometry = false }));
    }

    // Verify StageOptions.max_decoded_bytes admission ceiling fails closed before allocating KV buffers.
    const small_elems: usize = 2 * 2 * 512;
    const small_k = try a.alloc(f32, small_elems);
    defer a.free(small_k);
    const small_v = try a.alloc(f32, small_elems);
    defer a.free(small_v);
    @memset(small_k, 0.25);
    @memset(small_v, -0.25);
    var small_layers = [_]mk.mk_mkkv_layer_input_t{
        .{ .layer_id = 5, .is_global = 1, .head_dim = 512, .quant = mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, .k_f32 = small_k.ptr, .v_f32 = small_v.ptr },
        .{ .layer_id = 11, .is_global = 1, .head_dim = 512, .quant = mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, .k_f32 = small_k.ptr, .v_f32 = small_v.ptr },
        .{ .layer_id = 17, .is_global = 1, .head_dim = 512, .quant = mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, .k_f32 = small_k.ptr, .v_f32 = small_v.ptr },
        .{ .layer_id = 23, .is_global = 1, .head_dim = 512, .quant = mk.MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, .k_f32 = small_k.ptr, .v_f32 = small_v.ptr },
    };
    var small_ptr: ?[*]u8 = null;
    var small_len: usize = 0;
    try testing.expectEqual(
        @as(c_int, mk.MK_OK),
        mk.mk_mkkv_encode_v2(mk.MK_SCOPE_FA_5_11_17_23, 2, 2, &small_layers, small_layers.len, 1, &small_ptr, &small_len),
    );
    defer mk.mk_free(small_ptr);
    const small_blob = small_ptr.?[0..small_len];
    var small_vp: security.VerifiedPage = .{
        .bytes = small_blob,
        .crc32 = security.computeCrc32(small_blob),
        .sha256_hex = security.computeSha256Hex(small_blob),
    };
    var small_ceiling: security.ByteCeilingExceeded = .{
        .kind = .decoded,
        .required_bytes = 0,
        .limit_bytes = 0,
        .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
    };
    try expectError(error.DecodedSizeLimitExceeded, page_mod.stageVerifiedPage(a, &small_vp, &geo, .{
        .strict_bolt_geometry = true,
        .max_decoded_bytes = 1024,
        .ceiling_error = &small_ceiling,
    }));
    const expected_small_decoded: u64 = 4 * 2 * 2 * 512 * 8;
    try testing.expectEqual(security.ByteCeilingKind.decoded, small_ceiling.kind);
    try testing.expectEqual(expected_small_decoded, small_ceiling.required_bytes);
    try testing.expectEqual(@as(usize, 1024), small_ceiling.limit_bytes);
}

test "mongrelkv ceilings: 4 GiB decoded default, 2 GiB GPU cache default, env overrides, fail-closed invalid env, and exact-minimum hints" {
    const c_env = struct {
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
        extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
        extern "c" fn unlink([*:0]const u8) c_int;
        extern "c" fn rmdir([*:0]const u8) c_int;
    };
    defer _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");
    defer _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");
    _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");
    _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");
    mongrelkv.clearAdmissionCaches();
    defer mongrelkv.clearAdmissionCaches();

    const a = testing.allocator;

    // 1. Verify defaults: 1 GiB blob, 4 GiB decoded (64-bit), 4 GiB / 16 GiB hard caps, 2 GiB GPU hydrated cache.
    const one_gib: usize = 1024 * 1024 * 1024;
    const two_gib: usize = 2 * 1024 * 1024 * 1024;
    const four_gib: usize = if (@sizeOf(usize) > 4) 4 * 1024 * 1024 * 1024 else one_gib;
    const sixteen_gib: usize = if (@sizeOf(usize) > 4) 16 * 1024 * 1024 * 1024 else one_gib;

    try testing.expectEqual(one_gib, security.MAX_PAGE_BYTES);
    try testing.expectEqual(four_gib, security.MAX_DECODED_BYTES);
    try testing.expectEqual(four_gib, page_mod.DEFAULT_MAX_DECODED_BYTES);
    try testing.expectEqual(four_gib, security.HARD_MAX_PAGE_BYTES);
    try testing.expectEqual(sixteen_gib, security.HARD_MAX_DECODED_BYTES);
    try testing.expectEqual(two_gib, mongrelkv.DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES);
    try testing.expectEqual(@as(usize, 16), mongrelkv.DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES);
    try testing.expectEqual(one_gib, try security.resolveMaxBlobBytes(null));
    try testing.expectEqual(four_gib, try security.resolveMaxDecodedBytes(null));

    // 2. Valid env overrides (tightening and raising up to hard cap).
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", "268435456", 1));
    try testing.expectEqual(@as(usize, 268435456), try security.resolveMaxBlobBytes(null));
    if (@sizeOf(usize) > 4) {
        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", "2147483648", 1));
        try testing.expectEqual(two_gib, try security.resolveMaxBlobBytes(null));
        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_DECODED_BYTES", "8589934592", 1));
        try testing.expectEqual(@as(usize, 8 * 1024 * 1024 * 1024), try security.resolveMaxDecodedBytes(null));
    }
    _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");
    _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");

    // 3. Fail-closed on invalid env values.
    const bad_vals = [_][*:0]const u8{ "", "0", "-1", "100MB", " 1024", "+1024", "99999999999999999999" };
    for (bad_vals) |bad| {
        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", bad, 1));
        try expectError(error.InvalidByteLimitEnv, security.resolveMaxBlobBytes(null));
        _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");

        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_DECODED_BYTES", bad, 1));
        try expectError(error.InvalidByteLimitEnv, security.resolveMaxDecodedBytes(null));
        _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");
    }

    // 4. Hard-maximum hint formatting.
    {
        const over_hard: security.ByteCeilingExceeded = .{
            .kind = .decoded,
            .required_bytes = @as(u64, security.HARD_MAX_DECODED_BYTES) + 1,
            .limit_bytes = security.MAX_DECODED_BYTES,
            .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
        };
        var msg_buf: [384]u8 = undefined;
        const msg = over_hard.formatMessage(&msg_buf);
        try testing.expect(std.mem.indexOf(u8, msg, "exceeds hard maximum") != null);
    }

    // 5. Build a 4-layer MKKV v2 page and verify exact-minimum decoded & blob ceiling hints end-to-end.
    var lspecs = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 4,
        .max_context = 512,
        .n_kv_heads = 2,
        .head_dim = 64,
        .layers = &lspecs,
    };
    const n_tokens: u32 = 4;
    const elems: usize = @as(usize, n_tokens) * 2 * 64;
    const kbuf = try a.alloc(f32, elems);
    defer a.free(kbuf);
    const vbuf = try a.alloc(f32, elems);
    defer a.free(vbuf);
    @memset(kbuf, 0.25);
    @memset(vbuf, -0.25);

    var inputs: [4]mk.mk_mkkv_layer_input_t = undefined;
    for (0..4) |li| {
        inputs[li] = .{
            .layer_id = @intCast(li),
            .head_dim = 64,
            .is_global = 1,
            .quant = mk.MK_MKKV_QUANT_BF16,
            .k_f32 = kbuf.ptr,
            .v_f32 = vbuf.ptr,
        };
    }
    var enc_ptr: ?[*]u8 = null;
    var enc_len: usize = 0;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v2(mk.MK_SCOPE_GENERIC_GLOBAL, n_tokens, 2, &inputs, inputs.len, 0, &enc_ptr, &enc_len));
    defer mk.mk_free(enc_ptr);
    const wire = enc_ptr.?[0..enc_len];
    const exact_decoded: u64 = 4 * @as(u64, n_tokens) * 2 * 64 * 8;
    const exact_blob: u64 = wire.len;

    var tmpl = "/tmp/sushi-mk-ceil-XXXXXX".*;
    const tmp_dir = std.mem.span(c_env.mkdtemp(&tmpl) orelse return error.TempDirectoryFailed);
    defer _ = c_env.rmdir(tmp_dir);
    const page_path = try std.fmt.allocPrintSentinel(a, "{s}/page.mkkv", .{tmp_dir}, 0);
    defer a.free(page_path);
    defer _ = c_env.unlink(page_path);
    {
        const fd = std.c.open(page_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        try testing.expectEqual(@as(isize, @intCast(wire.len)), std.c.write(fd, wire.ptr, wire.len));
    }

    const allowed = [_][]const u8{tmp_dir};
    var lcfg: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
    };
    defer lcfg.deinit();
    const req_parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"page.mkkv\"}", .{});
    defer req_parsed.deinit();

    // 5a. MONGRELKV_MAX_DECODED_BYTES = exact_decoded - 1 -> fails with exact full-page minimum hint.
    const dec_minus1_z = try std.fmt.allocPrintSentinel(a, "{d}", .{exact_decoded - 1}, 0);
    defer a.free(dec_minus1_z);
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_DECODED_BYTES", dec_minus1_z.ptr, 1));
    {
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = mongrelkv.request.prepareForRequest(a, req_parsed.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expect(prep == null);
        try testing.expect(rej.ceiling != null);
        try testing.expectEqual(security.ByteCeilingKind.decoded, rej.ceiling.?.kind);
        try testing.expectEqual(exact_decoded, rej.ceiling.?.required_bytes);
        var exp_hint_buf: [128]u8 = undefined;
        const exp_hint = try std.fmt.bufPrint(&exp_hint_buf, "set MONGRELKV_MAX_DECODED_BYTES to at least {d}", .{exact_decoded});
        try testing.expect(std.mem.indexOf(u8, rej.message(), exp_hint) != null);
    }
    const dec_exact_z = try std.fmt.allocPrintSentinel(a, "{d}", .{exact_decoded}, 0);
    defer a.free(dec_exact_z);
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_DECODED_BYTES", dec_exact_z.ptr, 1));
    {
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, req_parsed.value.object, &lcfg, &geo, null, false, false, &prep) == null);
        defer prep.?.deinit();
    }
    _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");
    mongrelkv.clearAdmissionCaches();

    // 5b. MONGRELKV_MAX_BLOB_BYTES = exact_blob - 1 -> fails with exact blob minimum hint.
    const blob_minus1_z = try std.fmt.allocPrintSentinel(a, "{d}", .{exact_blob - 1}, 0);
    defer a.free(blob_minus1_z);
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", blob_minus1_z.ptr, 1));
    {
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = mongrelkv.request.prepareForRequest(a, req_parsed.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expect(prep == null);
        try testing.expect(rej.ceiling != null);
        try testing.expectEqual(security.ByteCeilingKind.blob, rej.ceiling.?.kind);
        try testing.expectEqual(exact_blob, rej.ceiling.?.required_bytes);
        var exp_hint_buf: [128]u8 = undefined;
        const exp_hint = try std.fmt.bufPrint(&exp_hint_buf, "set MONGRELKV_MAX_BLOB_BYTES to at least {d}", .{exact_blob});
        try testing.expect(std.mem.indexOf(u8, rej.message(), exp_hint) != null);
    }
    const blob_exact_z = try std.fmt.allocPrintSentinel(a, "{d}", .{exact_blob}, 0);
    defer a.free(blob_exact_z);
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", blob_exact_z.ptr, 1));
    {
        var prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequest(a, req_parsed.value.object, &lcfg, &geo, null, false, false, &prep) == null);
        defer prep.?.deinit();
    }

    // 5c. Invalid env fails closed in prepareForRequest.
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", "not_a_number", 1));
    {
        var prep: ?*mongrelkv.PreparedRequest = null;
        const rej = mongrelkv.request.prepareForRequest(a, req_parsed.value.object, &lcfg, &geo, null, false, false, &prep) orelse return error.TestUnexpectedResult;
        try testing.expect(prep == null);
        try testing.expect(std.mem.indexOf(u8, rej.message(), "MONGRELKV_MAX_BLOB_BYTES") != null);
    }
    _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");

    // 5d. Explicit MKKV max_blob_bytes / max_decoded_bytes override env BOTH upward AND downward.
    {
        const vp: security.VerifiedPage = .{
            .bytes = @constCast(wire),
            .crc32 = security.computeCrc32(wire),
            .sha256_hex = security.computeSha256Hex(wire),
        };
        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", blob_minus1_z.ptr, 1));
        defer _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");
        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_DECODED_BYTES", dec_minus1_z.ptr, 1));
        defer _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");
        try expectError(error.BlobSizeLimitExceeded, page_mod.stageVerifiedPage(a, &vp, &geo, .{}));
        var up = try page_mod.stageVerifiedPage(a, &vp, &geo, .{
            .max_blob_bytes = @intCast(exact_blob),
            .max_decoded_bytes = @intCast(exact_decoded),
        });
        defer up.deinit();
        var ce: security.ByteCeilingExceeded = .{
            .kind = .decoded,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
        };
        try expectError(error.DecodedSizeLimitExceeded, page_mod.stageVerifiedPage(a, &vp, &geo, .{
            .max_blob_bytes = @intCast(exact_blob),
            .max_decoded_bytes = @intCast(exact_decoded - 1),
            .ceiling_error = &ce,
        }));
        try testing.expectEqual(exact_decoded, ce.required_bytes);
    }

    // 5f. Inline blob ceiling hints accurately identify max_inline_bytes when it is the limiting bound.
    {
        const b64_len = std.base64.standard.Encoder.calcSize(wire.len);
        const b64_buf = try a.alloc(u8, b64_len);
        defer a.free(b64_buf);
        const b64 = std.base64.standard.Encoder.encode(b64_buf, wire);

        // Case 1: explicit max_inline_bytes < wire.len <= eff_max_page -> recommends max_inline_bytes only.
        var ce_inline: security.ByteCeilingExceeded = .{
            .kind = .blob,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
        };
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64WithCeiling(a, b64, null, null, .{
            .allow_inline_pages = true,
            .max_inline_bytes = wire.len - 1,
        }, &ce_inline));
        try testing.expectEqual(security.BlobCeilingSource.inline_explicit_limit, ce_inline.blob_source);
        try testing.expectEqual(@as(u64, wire.len), ce_inline.required_bytes);
        var msg_buf: [384]u8 = undefined;
        const msg = ce_inline.formatMessage(&msg_buf);
        var exp_inline_buf: [96]u8 = undefined;
        const exp_inline = try std.fmt.bufPrint(&exp_inline_buf, "pass max_inline_bytes={d} to override", .{wire.len});
        try testing.expect(std.mem.indexOf(u8, msg, exp_inline) != null);
        try testing.expect(std.mem.indexOf(u8, msg, "MONGRELKV_MAX_BLOB_BYTES") == null);

        // Following the hint (passing max_inline_bytes=wire.len) succeeds!
        var ok_inline = try security.loadInlinePageBase64WithCeiling(a, b64, null, null, .{
            .allow_inline_pages = true,
            .max_inline_bytes = wire.len,
        }, null);
        defer ok_inline.deinit(a);

        // Case 2: explicit max_inline_bytes + env MONGRELKV_MAX_BLOB_BYTES both below wire.len.
        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_BLOB_BYTES", blob_minus1_z.ptr, 1));
        defer _ = c_env.unsetenv("MONGRELKV_MAX_BLOB_BYTES");
        var ce_both: security.ByteCeilingExceeded = .{
            .kind = .blob,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
        };
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64WithCeiling(a, b64, null, null, .{
            .allow_inline_pages = true,
            .max_inline_bytes = wire.len - 2,
        }, &ce_both));
        try testing.expectEqual(security.BlobCeilingSource.inline_explicit_and_page_env_limits, ce_both.blob_source);
        const msg_both = ce_both.formatMessage(&msg_buf);
        var exp_both_buf: [224]u8 = undefined;
        const exp_both = try std.fmt.bufPrint(&exp_both_buf, "pass max_inline_bytes={d} and either set MONGRELKV_MAX_BLOB_BYTES to at least {d}", .{ wire.len, wire.len });
        try testing.expect(std.mem.indexOf(u8, msg_both, exp_both) != null);

        // Case 3: env-derived inline + explicit max_page_bytes both below wire.len -> MUST require raising max_page_bytes (never env-only!).
        var ce_env_inline_exp_page: security.ByteCeilingExceeded = .{
            .kind = .blob,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
        };
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64WithCeiling(a, b64, null, null, .{
            .allow_inline_pages = true,
            .max_page_bytes = wire.len - 1,
        }, &ce_env_inline_exp_page));
        try testing.expectEqual(security.BlobCeilingSource.inline_env_and_page_explicit_limits, ce_env_inline_exp_page.blob_source);
        const msg_ei_ep = ce_env_inline_exp_page.formatMessage(&msg_buf);
        const exp_ei_ep = try std.fmt.bufPrint(&exp_both_buf, "pass max_page_bytes={d} and either set MONGRELKV_MAX_BLOB_BYTES to at least {d}", .{ wire.len, wire.len });
        try testing.expect(std.mem.indexOf(u8, msg_ei_ep, exp_ei_ep) != null);

        // Case 4: BOTH explicit max_inline_bytes AND explicit max_page_bytes below wire.len -> requires BOTH explicit knobs (no env mention).
        var ce_exp_both: security.ByteCeilingExceeded = .{
            .kind = .blob,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
        };
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64WithCeiling(a, b64, null, null, .{
            .allow_inline_pages = true,
            .max_inline_bytes = wire.len - 1,
            .max_page_bytes = wire.len - 1,
        }, &ce_exp_both));
        try testing.expectEqual(security.BlobCeilingSource.inline_explicit_and_page_explicit_limits, ce_exp_both.blob_source);
        const msg_exp_both = ce_exp_both.formatMessage(&msg_buf);
        const exp_eb = try std.fmt.bufPrint(&exp_both_buf, "pass max_inline_bytes={d} and max_page_bytes={d} to override", .{ wire.len, wire.len });
        try testing.expect(std.mem.indexOf(u8, msg_exp_both, exp_eb) != null);
        try testing.expect(std.mem.indexOf(u8, msg_exp_both, "MONGRELKV_MAX_BLOB_BYTES") == null);

        // Case 5: both max_inline_bytes and max_page_bytes null with env < wire.len -> env OR both explicit knobs.
        var ce_env_both: security.ByteCeilingExceeded = .{
            .kind = .blob,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_PAGE_BYTES,
        };
        try expectError(error.SizeLimitExceeded, security.loadInlinePageBase64WithCeiling(a, b64, null, null, .{
            .allow_inline_pages = true,
        }, &ce_env_both));
        try testing.expectEqual(security.BlobCeilingSource.inline_env_and_page_env_limits, ce_env_both.blob_source);
        const msg_env_both = ce_env_both.formatMessage(&msg_buf);
        try testing.expect(std.mem.indexOf(u8, msg_env_both, "max_inline_bytes=") != null);
        try testing.expect(std.mem.indexOf(u8, msg_env_both, "max_page_bytes=") != null);
    }

    // 5e. Digest cache keys effective max_decoded_bytes: lowering env after warming digest cache MUST reject.
    {
        var dcache: mongrelkv.PageAdmissionCache = .{};
        defer dcache.clearAll();
        var p_warm: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&dcache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, null, &p_warm) == null);
        defer p_warm.?.deinit();

        try testing.expectEqual(@as(c_int, 0), c_env.setenv("MONGRELKV_MAX_DECODED_BYTES", dec_minus1_z.ptr, 1));
        defer _ = c_env.unsetenv("MONGRELKV_MAX_DECODED_BYTES");
        var p_low: ?*mongrelkv.PreparedRequest = null;
        const rej = mongrelkv.request.prepareForRequestWithCacheAndProbe(&dcache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, null, &p_low) orelse return error.TestUnexpectedResult;
        try testing.expect(p_low == null);
        try testing.expect(rej.ceiling != null);
        try testing.expectEqual(exact_decoded, rej.ceiling.?.required_bytes);
    }
}

test "mongrelkv stat-verified hydrated-first fast path: hit, eviction, pin reject, strict_disk_reverify, symlink/FIFO/chmod reject, sidecar & ctime tamper guard" {
    const builtin = @import("builtin");
    const c_fs = struct {
        extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
        extern "c" fn unlink([*:0]const u8) c_int;
        extern "c" fn rmdir([*:0]const u8) c_int;
        extern "c" fn symlink([*:0]const u8, [*:0]const u8) c_int;
        extern "c" fn mkfifo([*:0]const u8, std.c.mode_t) c_int;
        extern "c" fn chmod([*:0]const u8, std.c.mode_t) c_int;
        extern "c" fn utimensat(c_int, [*:0]const u8, *const [2]std.c.timespec, c_int) c_int;
        extern "c" fn nanosleep(*const std.c.timespec, ?*std.c.timespec) c_int;
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    defer _ = c_fs.unsetenv("MONGRELKV_STRICT_DISK_REVERIFY");
    _ = c_fs.unsetenv("MONGRELKV_STRICT_DISK_REVERIFY");
    mongrelkv.clearAdmissionCaches();
    mongrelkv.clearHydratedRegistry();
    defer mongrelkv.clearAdmissionCaches();
    defer mongrelkv.clearHydratedRegistry();

    const a = testing.allocator;
    try testing.expectEqual(@as(usize, 1024), mongrelkv.request.DEFAULT_PATH_META_MAX_ENTRIES);

    var lspecs = [_]mongrelkv.LayerSpec{
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
        .{ .kind = .full, .head_dim = 64, .n_kv_heads = 2, .rope_dim = 64, .rope_base = 10000.0, .rope_style = .neox },
    };
    const geo: mongrelkv.ModelGeometry = .{
        .arch = .standard_or_gemma,
        .num_hidden_layers = 2,
        .max_context = 512,
        .n_kv_heads = 2,
        .head_dim = 64,
        .layers = &lspecs,
    };

    const n_tokens: u32 = 4;
    const elems: usize = @as(usize, n_tokens) * 2 * 64;
    const kbuf = try a.alloc(f32, elems);
    defer a.free(kbuf);
    const vbuf = try a.alloc(f32, elems);
    defer a.free(vbuf);
    for (0..elems) |i| {
        kbuf[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.0625;
        vbuf[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 17)) - 8)) * 0.0625;
    }
    var inputs = [_]mk.mk_mkkv_layer_input_t{
        .{ .layer_id = 0, .head_dim = 64, .is_global = 1, .quant = mk.MK_MKKV_QUANT_BF16, .k_f32 = kbuf.ptr, .v_f32 = vbuf.ptr },
        .{ .layer_id = 1, .head_dim = 64, .is_global = 1, .quant = mk.MK_MKKV_QUANT_BF16, .k_f32 = kbuf.ptr, .v_f32 = vbuf.ptr },
    };
    var enc_ptr: ?[*]u8 = null;
    var enc_len: usize = 0;
    try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mkkv_encode_v2(mk.MK_SCOPE_GENERIC_GLOBAL, n_tokens, 2, &inputs, inputs.len, 0, &enc_ptr, &enc_len));
    defer mk.mk_free(enc_ptr);
    const wire = enc_ptr.?[0..enc_len];
    const good_sha = security.computeSha256Hex(wire);
    const good_crc = security.computeCrc32(wire);

    var tmpl = "/tmp/sushi-mk-stat-XXXXXX".*;
    const tmp_dir = std.mem.span(c_fs.mkdtemp(&tmpl) orelse return error.TempDirectoryFailed);
    defer _ = c_fs.rmdir(tmp_dir);

    const page_path = try std.fmt.allocPrintSentinel(a, "{s}/page.mkkv", .{tmp_dir}, 0);
    defer a.free(page_path);
    defer _ = c_fs.unlink(page_path);
    {
        const fd = std.c.open(page_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        try testing.expectEqual(@as(isize, @intCast(wire.len)), std.c.write(fd, wire.ptr, wire.len));
    }

    var req_cache: mongrelkv.PageAdmissionCache = .{};
    defer req_cache.clearAll();
    var registry: mongrelkv.HydratedResidencyRegistry = .{};

    const allowed = [_][]const u8{tmp_dir};
    var lcfg: mongrelkv.LaunchConfig = .{
        .arena = .init(a),
        .allowed_dirs = &allowed,
        .immutable_page_cache = false,
        .strict_disk_reverify = false,
    };
    defer lcfg.deinit();

    const ProbeCtx = struct {
        reg: *mongrelkv.HydratedResidencyRegistry,
        model_ptr: usize,

        fn makeKey(self: *const @This(), target: *const mongrelkv.HydratedProbeTarget) mongrelkv.HydratedResidencyKey {
            return .{
                .model_ptr = self.model_ptr,
                .isolation_salt = target.isolation_salt,
                .page_sha256 = target.page_sha256,
                .page_crc32 = target.page_crc32,
                .pos_offset = target.pos_offset,
                .captured_token_origin = target.captured_token_origin,
                .kv_dtype_id = 12,
                .ssm_dtype_id = 10,
            };
        }

        fn isResident(raw: *const anyopaque, target: *const mongrelkv.HydratedProbeTarget) bool {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const key = self.makeKey(target);
            return self.reg.contains(&key);
        }

        fn releaseLease(raw_reg: *anyopaque, key: *const mongrelkv.HydratedResidencyKey, generation: u64) void {
            const reg: *mongrelkv.HydratedResidencyRegistry = @ptrCast(@alignCast(raw_reg));
            reg.releasePin(key, generation);
        }

        fn acquireLease(raw: *const anyopaque, target: *const mongrelkv.HydratedProbeTarget) ?mongrelkv.HydratedResidencyLease {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const key = self.makeKey(target);
            const gen = self.reg.tryPin(&key) orelse return null;
            return .{
                .ctx = self.reg,
                .release_fn = releaseLease,
                .key = key,
                .generation = gen,
            };
        }
    };
    const probe_ctx: ProbeCtx = .{ .reg = &registry, .model_ptr = 0x5678 };
    const probe: mongrelkv.HydratedResidencyProbe = .{
        .ctx = &probe_ctx,
        .is_resident_fn = ProbeCtx.isResident,
        .acquire_lease_fn = ProbeCtx.acquireLease,
    };

    const req_json = try std.fmt.allocPrint(
        a,
        "{{\"mongrel_kv_page\":\"page.mkkv\",\"mongrel_kv_tenant_id\":\"tenant-a\",\"mongrel_kv_expected_crc32\":{d},\"mongrel_kv_expected_sha256\":\"{s}\"}}",
        .{ good_crc, good_sha },
    );
    defer a.free(req_json);
    const req_parsed = try std.json.parseFromSlice(std.json.Value, a, req_json, .{});
    defer req_parsed.deinit();

    // 1. Cold admission: hydrated miss -> 1 disk read, populates lightweight path_meta_lru.
    var prep1: ?*mongrelkv.PreparedRequest = null;
    try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep1) == null);
    defer prep1.?.deinit();
    try testing.expect(!prep1.?.stat_path_hit);
    try testing.expect(!prep1.?.staged.metadata_only);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_reads);
    try testing.expectEqual(@as(usize, 1), req_cache.snapshotStats().path_meta_entries);

    // Record entry resident in hydrated registry -> warm hit skips disk read & SHA-256 completely!
    const resident_key: mongrelkv.HydratedResidencyKey = .{
        .model_ptr = 0x5678,
        .isolation_salt = prep1.?.staged.isolation_salt,
        .page_sha256 = prep1.?.pinned_sha256,
        .page_crc32 = prep1.?.pinned_crc32,
        .pos_offset = prep1.?.staged.pos_offset,
        .captured_token_origin = prep1.?.staged.captured_token_origin,
        .kv_dtype_id = 12,
        .ssm_dtype_id = 10,
    };
    registry.record(resident_key);

    var prep2: ?*mongrelkv.PreparedRequest = null;
    try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep2) == null);
    try testing.expect(prep2.?.stat_path_hit);
    try testing.expect(prep2.?.staged.metadata_only);
    try testing.expectEqual(@as(usize, 2), prep2.?.staged.kv_layers.len);
    try testing.expectEqual(@as(usize, 0), prep2.?.staged.kv_layers[0].k_bhtd_bf16.len);
    try testing.expectEqualStrings(&prep1.?.pinned_sha256, &prep2.?.pinned_sha256);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().disk_reads);
    try testing.expectEqual(@as(u64, 1), req_cache.snapshotStats().stat_path_hits);

    // Active lease pins the resident entry so LRU eviction cannot drop it while prep2 is in flight!
    try testing.expect(!registry.tryRemoveIfUnpinned(&resident_key));
    try testing.expect(registry.contains(&resident_key));

    // CpuReferenceCache fails closed if given a metadata-only StagedHydration.
    {
        var cpu = try mongrelkv.CpuReferenceCache.init(a, 2);
        defer cpu.deinit();
        try expectError(error.ToctouMismatch, cpu.hydrateSliceAtomic(&prep2.?.staged, &prep2.?.pinned_sha256, prep2.?.pinned_crc32));
    }
    // Releasing prep2 releases its lease, allowing subsequent unpinned eviction.
    prep2.?.deinit();
    prep2 = null;
    try testing.expect(registry.tryRemoveIfUnpinned(&resident_key));
    try testing.expect(!registry.contains(&resident_key));
    registry.record(resident_key);

    // Stale lease ABA test: invalidating & reinserting the same key assigns a fresh generation,
    // so releasing an old in-flight lease MUST NOT decrement the newer entry's pin count!
    {
        var stale_prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &stale_prep) == null);
        try testing.expect(stale_prep.?.stat_path_hit);

        // Simulate model invalidation + reinsertion of the exact same key, then a new request pins it.
        registry.invalidateModel(0x5678);
        registry.record(resident_key);
        var fresh_prep: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &fresh_prep) == null);
        try testing.expect(fresh_prep.?.stat_path_hit);
        try testing.expect(stale_prep.?.staged.residency_lease.?.generation != fresh_prep.?.staged.residency_lease.?.generation);

        // Release the stale lease first: the fresh lease MUST keep resident_key pinned!
        stale_prep.?.deinit();
        try testing.expect(!registry.tryRemoveIfUnpinned(&resident_key));
        try testing.expect(registry.contains(&resident_key));

        // Releasing the fresh lease now unpins resident_key cleanly.
        fresh_prep.?.deinit();
        try testing.expect(registry.tryRemoveIfUnpinned(&resident_key));
        registry.record(resident_key);
    }

    // A probe without acquire_lease_fn MUST fail closed to the confined full-disk path (never metadata_only).
    {
        const unpinned_probe: mongrelkv.HydratedResidencyProbe = .{
            .ctx = &probe_ctx,
            .is_resident_fn = ProbeCtx.isResident,
            .acquire_lease_fn = null,
        };
        const reads_before_unpinned = req_cache.snapshotStats().disk_reads;
        var prep_unpinned: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, unpinned_probe, &prep_unpinned) == null);
        defer prep_unpinned.?.deinit();
        try testing.expect(!prep_unpinned.?.stat_path_hit);
        try testing.expect(!prep_unpinned.?.staged.metadata_only);
        try testing.expectEqual(reads_before_unpinned + 1, req_cache.snapshotStats().disk_reads);
    }

    // 2. Fail-closed digest-pin mismatch on warm stat-verified hit (ZERO disk read!).
    {
        const reads_before_bad = req_cache.snapshotStats().disk_reads;
        var bad_sha = good_sha;
        bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
        const bad_json = try std.fmt.allocPrint(a, "{{\"mongrel_kv_page\":\"page.mkkv\",\"mongrel_kv_tenant_id\":\"tenant-a\",\"mongrel_kv_expected_sha256\":\"{s}\"}}", .{bad_sha});
        defer a.free(bad_json);
        const bad_parsed = try std.json.parseFromSlice(std.json.Value, a, bad_json, .{});
        defer bad_parsed.deinit();
        var prep_bad: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, bad_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_bad) != null);
        try testing.expect(prep_bad == null);
        try testing.expectEqual(reads_before_bad, req_cache.snapshotStats().disk_reads);
    }

    // 3. Hydrated cache eviction -> evicts unbacked path_meta and falls back to full disk read.
    {
        const reads_before_ev = req_cache.snapshotStats().disk_reads;
        registry.invalidateModel(0x5678);
        var prep_ev: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_ev) == null);
        defer prep_ev.?.deinit();
        try testing.expect(!prep_ev.?.stat_path_hit);
        try testing.expect(!prep_ev.?.staged.metadata_only);
        try testing.expectEqual(reads_before_ev + 1, req_cache.snapshotStats().disk_reads);
        registry.record(resident_key);
    }

    // 4. strict_disk_reverify (config flag and env var) forces full disk re-read even if immutable_page_cache is enabled.
    {
        const reads_before_s = req_cache.snapshotStats().disk_reads;
        lcfg.strict_disk_reverify = true;
        lcfg.immutable_page_cache = true;
        defer {
            lcfg.strict_disk_reverify = false;
            lcfg.immutable_page_cache = false;
        }
        var prep_s: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_s) == null);
        defer prep_s.?.deinit();
        try testing.expect(!prep_s.?.stat_path_hit);
        try testing.expect(!prep_s.?.immutable_cache_hit);
        try testing.expectEqual(reads_before_s + 1, req_cache.snapshotStats().disk_reads);
    }
    {
        const reads_before_e = req_cache.snapshotStats().disk_reads;
        lcfg.immutable_page_cache = true;
        defer lcfg.immutable_page_cache = false;
        try testing.expectEqual(@as(c_int, 0), c_fs.setenv("MONGRELKV_STRICT_DISK_REVERIFY", "1", 1));
        defer _ = c_fs.unsetenv("MONGRELKV_STRICT_DISK_REVERIFY");
        var prep_e: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_e) == null);
        defer prep_e.?.deinit();
        try testing.expect(!prep_e.?.stat_path_hit);
        try testing.expect(!prep_e.?.immutable_cache_hit);
        try testing.expectEqual(reads_before_e + 1, req_cache.snapshotStats().disk_reads);
    }

    // 5. Symlink and FIFO rejection fail closed without touching cache.
    {
        const sym_path = try std.fmt.allocPrintSentinel(a, "{s}/page_sym.mkkv", .{tmp_dir}, 0);
        defer a.free(sym_path);
        try testing.expectEqual(@as(c_int, 0), c_fs.symlink(page_path.ptr, sym_path.ptr));
        defer _ = c_fs.unlink(sym_path.ptr);
        const sym_parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"page_sym.mkkv\",\"mongrel_kv_tenant_id\":\"tenant-a\"}", .{});
        defer sym_parsed.deinit();
        var prep_sym: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, sym_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_sym) != null);
        try testing.expect(prep_sym == null);

        const fifo_path = try std.fmt.allocPrintSentinel(a, "{s}/page_fifo.mkkv", .{tmp_dir}, 0);
        defer a.free(fifo_path);
        try testing.expectEqual(@as(c_int, 0), c_fs.mkfifo(fifo_path.ptr, 0o600));
        defer _ = c_fs.unlink(fifo_path.ptr);
        const fifo_parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"page_fifo.mkkv\",\"mongrel_kv_tenant_id\":\"tenant-a\"}", .{});
        defer fifo_parsed.deinit();
        var prep_fifo: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, fifo_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_fifo) != null);
        try testing.expect(prep_fifo == null);
    }

    // 6. Permission revocation (chmod 000) fails closed even on warm path_meta entry (openat EACCES),
    //    and restoring mode updates ctime, forcing one stale-eviction re-read before returning to warm hits.
    if (std.c.getuid() != 0) {
        try testing.expectEqual(@as(c_int, 0), c_fs.chmod(page_path.ptr, 0o000));
        {
            defer _ = c_fs.chmod(page_path.ptr, 0o644);
            var prep_denied: ?*mongrelkv.PreparedRequest = null;
            try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_denied) != null);
            try testing.expect(prep_denied == null);
        }
        var prep_refresh: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_refresh) == null);
        defer prep_refresh.?.deinit();
    }

    // 7. Per-tenant invalidation evicts target tenant only.
    {
        const tb_parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"mongrel_kv_page\":\"page.mkkv\",\"mongrel_kv_tenant_id\":\"tenant-b\"}", .{});
        defer tb_parsed.deinit();
        var prep_b: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, tb_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_b) == null);
        defer prep_b.?.deinit();
        const reads_before = req_cache.snapshotStats().disk_reads;
        req_cache.invalidatePathMetaForTenant("tenant-b");

        var prep_a2: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_a2) == null);
        defer prep_a2.?.deinit();
        try testing.expect(prep_a2.?.stat_path_hit);
        try testing.expectEqual(reads_before, req_cache.snapshotStats().disk_reads);
    }

    // 8. Same-size in-place O_WRONLY overwrite + mtime restore (utimensat) changing ctime
    //    MUST evict stale path_meta and detect tampered bytes fail-closed!
    if (builtin.os.tag == .linux) {
        var st_before: std.os.linux.Statx = undefined;
        try testing.expectEqual(@as(c_int, 0), std.c.statx(std.c.AT.FDCWD, page_path.ptr, 0, .{ .INO = true, .SIZE = true, .ATIME = true, .MTIME = true, .CTIME = true }, &st_before));
        const ts_sleep: std.c.timespec = .{ .sec = 0, .nsec = 20_000_000 };
        _ = c_fs.nanosleep(&ts_sleep, null);

        const tampered = try a.dupe(u8, wire);
        defer a.free(tampered);
        tampered[tampered.len - 1] ^= 0x01;
        const wfd = std.c.open(page_path.ptr, .{ .ACCMODE = .WRONLY, .NOFOLLOW = true }, @as(std.c.mode_t, 0));
        try testing.expect(wfd >= 0);
        var written: usize = 0;
        while (written < tampered.len) {
            const n = std.c.write(wfd, tampered[written..].ptr, tampered.len - written);
            try testing.expect(n > 0);
            written += @intCast(n);
        }
        _ = std.c.close(wfd);
        const restore_times: [2]std.c.timespec = .{
            .{ .sec = @intCast(st_before.atime.sec), .nsec = @intCast(st_before.atime.nsec) },
            .{ .sec = @intCast(st_before.mtime.sec), .nsec = @intCast(st_before.mtime.nsec) },
        };
        try testing.expectEqual(@as(c_int, 0), c_fs.utimensat(std.c.AT.FDCWD, page_path.ptr, &restore_times, 0));

        const stale_before = req_cache.snapshotStats().stat_path_stale_evictions;
        const reads_before = req_cache.snapshotStats().disk_reads;
        var prep_tamper: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_tamper) != null);
        try testing.expect(prep_tamper == null);
        try testing.expect(req_cache.snapshotStats().stat_path_stale_evictions > stale_before);
        try testing.expect(req_cache.snapshotStats().disk_reads > reads_before);

        // Restore original bytes and verify sidecar addition triggers stat eviction.
        {
            const rfd = std.c.open(page_path.ptr, .{ .ACCMODE = .WRONLY, .TRUNC = true, .NOFOLLOW = true }, @as(std.c.mode_t, 0));
            try testing.expect(rfd >= 0);
            defer _ = std.c.close(rfd);
            try testing.expectEqual(@as(isize, @intCast(wire.len)), std.c.write(rfd, wire.ptr, wire.len));
        }
        var prep_restored: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_restored) == null);
        defer prep_restored.?.deinit();

        const mf_path = try std.fmt.allocPrintSentinel(a, "{s}/page.manifest.json", .{tmp_dir}, 0);
        defer a.free(mf_path);
        defer _ = c_fs.unlink(mf_path.ptr);
        {
            const mfd = std.c.open(mf_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            try testing.expect(mfd >= 0);
            defer _ = std.c.close(mfd);
            const bad_mf = "{\"enable_thinking\":true}";
            try testing.expectEqual(@as(isize, @intCast(bad_mf.len)), std.c.write(mfd, bad_mf.ptr, bad_mf.len));
        }
        const stale_mf_before = req_cache.snapshotStats().stat_path_stale_evictions;
        var prep_mf: ?*mongrelkv.PreparedRequest = null;
        try testing.expect(mongrelkv.request.prepareForRequestWithCacheAndProbe(&req_cache, a, req_parsed.value.object, &lcfg, &geo, null, false, false, probe, &prep_mf) != null);
        try testing.expect(prep_mf == null);
        try testing.expect(req_cache.snapshotStats().stat_path_stale_evictions > stale_mf_before);
    }
}

test "mongrelkv hybrid MHSP/CHSP exact decoded ceilings (including tok_hist), >1 GiB, and >16 GiB geometry" {
    const a = testing.allocator;

    // 1. Synthetic MHSP v2 page: verify exact decoded bytes INCLUDING tok_hist_len * 4.
    {
        const n_pos: u32 = 4;
        const hidden: u32 = 16;
        const head_dim: u32 = 32;
        const n_kv_heads: u32 = 2;
        const idx_hd: u32 = 8;
        const pool_stride: u32 = 2;
        const n_pool: u32 = n_pos / pool_stride;
        const gdn_nk: u32 = 2;
        const gdn_nv: u32 = 2;
        const gdn_dk: u32 = 4;
        const gdn_dv: u32 = 4;
        const gdn_dconv: u32 = 4;
        const ple_conv_k: u32 = 3;
        const ple_ngram: u32 = 2;
        const hc: u32 = 2;
        const vocab: u32 = 128;

        const kv_elems: usize = @as(usize, n_pos) * n_kv_heads * head_dim;
        const k_f16_bytes = try a.alloc(u8, kv_elems * 2);
        defer a.free(k_f16_bytes);
        const v_f16_bytes = try a.alloc(u8, kv_elems * 2);
        defer a.free(v_f16_bytes);
        for (0..kv_elems) |i| {
            std.mem.writeInt(u16, k_f16_bytes[i * 2 ..][0..2], @bitCast(@as(f16, 1.0)), .little);
            std.mem.writeInt(u16, v_f16_bytes[i * 2 ..][0..2], @bitCast(@as(f16, 0.5)), .little);
        }

        const ring_len: usize = 64 * idx_hd;
        const pool_len: usize = @as(usize, n_pool) * idx_hd;
        const ring_f32 = try a.alloc(f32, ring_len);
        defer a.free(ring_f32);
        const pool_f32 = try a.alloc(f32, pool_len);
        defer a.free(pool_f32);
        @memset(ring_f32, 0.25);
        @memset(pool_f32, 0.5);

        const gdn_c: u32 = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
        const conv_len: usize = @as(usize, gdn_dconv - 1) * gdn_c;
        const state_len: usize = @as(usize, gdn_nv) * gdn_dk * gdn_dv;
        const conv_f32 = try a.alloc(f32, conv_len);
        defer a.free(conv_f32);
        const state_f32 = try a.alloc(f32, state_len);
        defer a.free(state_f32);
        @memset(conv_f32, 0.125);
        @memset(state_f32, -0.125);

        const ple_len: usize = @as(usize, ple_conv_k - 1) * ple_ngram * hc * hidden;
        const ple_f32 = try a.alloc(f32, ple_len);
        defer a.free(ple_f32);
        @memset(ple_f32, 0.25);

        const nextn_len: usize = @as(usize, hc) * hidden;
        const nextn_f32 = try a.alloc(f32, nextn_len);
        defer a.free(nextn_f32);
        @memset(nextn_f32, 0.5);

        var tok_hist = [_]i32{ 1, 2, 3, 4 };
        var tok_wire: [16]u8 = undefined;
        for (tok_hist, 0..) |t, i| {
            std.mem.writeInt(i32, tok_wire[i * 4 ..][0..4], t, .little);
        }
        var tok_sha: [32]u8 = undefined;
        mk.mk_sha256(&tok_wire, tok_wire.len, &tok_sha);

        var c_layers = [_]mk.mk_mhsp_layer_t{
            .{
                .row = .{
                    .layer_id = 0,
                    .layer_type = mk.MK_MHSP_LAYER_TYPE_QSA,
                    .presence = mk.MK_MHSP_PRESENCE_KV | mk.MK_MHSP_PRESENCE_INDEXER,
                    .pool_stride = pool_stride,
                    .n_pool = n_pool,
                    .reserved = 0,
                },
                .k_bytes = k_f16_bytes.ptr,
                .v_bytes = v_f16_bytes.ptr,
                .kv_bytes_len = k_f16_bytes.len,
                .indexer_ring = ring_f32.ptr,
                .indexer_ring_len = ring_len,
                .indexer_pooled_keys = pool_f32.ptr,
                .indexer_pooled_len = pool_len,
                .gdn_conv_state = null,
                .gdn_conv_len = 0,
                .gdn_state = null,
                .gdn_state_len = 0,
            },
            .{
                .row = .{
                    .layer_id = 1,
                    .layer_type = mk.MK_MHSP_LAYER_TYPE_GDN,
                    .presence = mk.MK_MHSP_PRESENCE_CONV | mk.MK_MHSP_PRESENCE_GDN,
                    .pool_stride = pool_stride,
                    .n_pool = n_pool,
                    .reserved = 0,
                },
                .k_bytes = null,
                .v_bytes = null,
                .kv_bytes_len = 0,
                .indexer_ring = null,
                .indexer_ring_len = 0,
                .indexer_pooled_keys = null,
                .indexer_pooled_len = 0,
                .gdn_conv_state = conv_f32.ptr,
                .gdn_conv_len = conv_len,
                .gdn_state = state_f32.ptr,
                .gdn_state_len = state_len,
            },
        };
        var c_page: mk.mk_mhsp_page_t = .{
            .envelope = .{
                .magic = "MHSP".*,
                .version = 2,
                .flags = mk.MK_HYBRID_FLAG_RECURRENT_INT8_G32,
                .header_bytes = mk.MK_HYBRID_ENVELOPE_BYTES + mk.MK_MHSP_FIXED_HEADER_BYTES,
                .payload_bytes = 0,
                .n_pos = n_pos,
                .tmax = 64,
                .model_fingerprint = @splat(0x11),
                .tokenizer_fingerprint = @splat(0x22),
                .adapter_fingerprint = @splat(0x33),
                .prefix_token_sha256 = tok_sha,
                .recurrent_quant = mk.MK_RECURRENT_INT8_G32,
            },
            .header = .{
                .hidden = hidden,
                .n_layers = 2,
                .n_qsa = 1,
                .n_gdn = 1,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .idx_hd = idx_hd,
                .idx_kpool = pool_stride,
                .ple_index = 0,
                .hc = hc,
                .gdn_nk = gdn_nk,
                .gdn_nv = gdn_nv,
                .gdn_dk = gdn_dk,
                .gdn_dv = gdn_dv,
                .gdn_dconv = gdn_dconv,
                .ple_conv_k = ple_conv_k,
                .ple_ngram = ple_ngram,
                .vocab = vocab,
                .kv_type = mk.MK_HYBRID_KV_F16,
                .has_mtp = 0,
                .enable_thinking = 0,
                .reserved = 0,
            },
            .layers = &c_layers,
            .n_layer_rows = c_layers.len,
            .ple_conv = ple_f32.ptr,
            .ple_conv_len = ple_len,
            .tok_hist = &tok_hist,
            .tok_hist_len = tok_hist.len,
            .last_h_nextn = nextn_f32.ptr,
            .last_h_nextn_len = nextn_len,
        };
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_mhsp_encode(&c_page, mk.MK_RECURRENT_INT8_G32, &raw_ptr, &raw_len));
        defer mk.mk_free(raw_ptr);
        const mhsp_wire = raw_ptr.?[0..raw_len];

        const exact_mhsp_decoded: u64 =
            @as(u64, kv_elems) * 8 +
            @as(u64, ring_len) * 4 +
            @as(u64, pool_len) * 4 +
            @as(u64, conv_len) * 4 +
            @as(u64, state_len) * 4 +
            @as(u64, ple_len) * 4 +
            @as(u64, tok_hist.len) * 4 +
            @as(u64, nextn_len) * 4;
        try testing.expectEqual(@as(?u64, exact_mhsp_decoded), page_mod.inspectMhspFullDecodedBytes(mhsp_wire));

        var qwen_layers = [_]mongrelkv.LayerSpec{
            .{ .kind = .full, .head_dim = head_dim, .n_kv_heads = n_kv_heads },
            .{ .kind = .gdn },
        };
        const qwen_geo: mongrelkv.ModelGeometry = .{
            .arch = .hybrid_mhsp,
            .num_hidden_layers = 2,
            .hidden_size = hidden,
            .max_context = 64,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .gdn_nk = gdn_nk,
            .gdn_nv = gdn_nv,
            .gdn_dk = gdn_dk,
            .gdn_dv = gdn_dv,
            .gdn_dconv = gdn_dconv,
            .hc = hc,
            .idx_hd = idx_hd,
            .idx_kpool = pool_stride,
            .ple_conv_k = ple_conv_k,
            .ple_ngram = ple_ngram,
            .ple_index = 0,
            .layers = &qwen_layers,
        };
        const vp: security.VerifiedPage = .{
            .bytes = mhsp_wire,
            .crc32 = security.computeCrc32(mhsp_wire),
            .sha256_hex = security.computeSha256Hex(mhsp_wire),
        };
        var ce: security.ByteCeilingExceeded = .{
            .kind = .decoded,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
        };
        try expectError(error.DecodedSizeLimitExceeded, page_mod.stageVerifiedPage(a, &vp, &qwen_geo, .{
            .max_decoded_bytes = @intCast(exact_mhsp_decoded - 1),
            .ceiling_error = &ce,
        }));
        try testing.expectEqual(security.ByteCeilingKind.decoded, ce.kind);
        try testing.expectEqual(exact_mhsp_decoded, ce.required_bytes);

        var ok_staged = try page_mod.stageVerifiedPage(a, &vp, &qwen_geo, .{
            .max_decoded_bytes = @intCast(exact_mhsp_decoded),
        });
        defer ok_staged.deinit();
        try testing.expectEqual(page_mod.PageFormat.mhsp, ok_staged.format);

        // 1b. Craft MHSP headers > 1 GiB (~1.5 GiB) and > 16 GiB (20 GiB above HARD_MAX_DECODED_BYTES).
        if (@sizeOf(usize) > 4) {
            var big_hdr: [152 + 76 + 16]u8 = @splat(0);
            @memcpy(big_hdr[0..4], "MHSP");
            std.mem.writeInt(u16, big_hdr[4..6], 2, .little);
            std.mem.writeInt(u16, big_hdr[6..8], mk.MK_HYBRID_FLAG_RECURRENT_INT8_G32, .little);
            std.mem.writeInt(u32, big_hdr[8..12], 152 + 76, .little);
            std.mem.writeInt(u32, big_hdr[12..16], 16, .little);
            const big_n_pos: u32 = 196608;
            std.mem.writeInt(u32, big_hdr[16..20], big_n_pos, .little);
            std.mem.writeInt(u32, big_hdr[20..24], big_n_pos, .little);
            const fh = big_hdr[152 .. 152 + 76];
            std.mem.writeInt(u32, fh[0..4], 16, .little);
            std.mem.writeInt(u32, fh[4..8], 1, .little);
            std.mem.writeInt(u32, fh[8..12], 1, .little);
            std.mem.writeInt(u32, fh[16..20], 4, .little);
            std.mem.writeInt(u32, fh[20..24], 256, .little);
            std.mem.writeInt(u32, fh[36..40], 1, .little);
            std.mem.writeInt(u32, fh[56..60], 1, .little);
            std.mem.writeInt(u32, fh[60..64], 1, .little);
            std.mem.writeInt(u32, fh[68..72], 128, .little);
            fh[72] = mk.MK_HYBRID_KV_F16;
            const row = big_hdr[152 + 76 ..];
            std.mem.writeInt(u16, row[0..2], 0, .little);
            row[2] = mk.MK_MHSP_LAYER_TYPE_QSA;
            row[3] = mk.MK_MHSP_PRESENCE_KV;
            std.mem.writeInt(u32, row[4..8], 1, .little);
            std.mem.writeInt(u32, row[8..12], big_n_pos, .little);
            const big_req = page_mod.inspectMhspFullDecodedBytes(&big_hdr) orelse return error.TestUnexpectedResult;
            try testing.expect(big_req > 1024 * 1024 * 1024);
            try testing.expectEqual(@as(u64, big_n_pos) * 4 * 256 * 8 + @as(u64, big_n_pos) * 4 + 16 * 4, big_req);

            const huge_n_pos: u32 = 2_621_440;
            std.mem.writeInt(u32, big_hdr[16..20], huge_n_pos, .little);
            std.mem.writeInt(u32, big_hdr[20..24], huge_n_pos, .little);
            std.mem.writeInt(u32, row[8..12], huge_n_pos, .little);
            const huge_req = page_mod.inspectMhspFullDecodedBytes(&big_hdr) orelse return error.TestUnexpectedResult;
            try testing.expect(huge_req > security.HARD_MAX_DECODED_BYTES);
            try testing.expectEqual(@as(u64, huge_n_pos) * 4 * 256 * 8 + @as(u64, huge_n_pos) * 4 + 16 * 4, huge_req);
        }
    }

    // 2. Synthetic CHSP v2 page: exact-minus-1 fails, exact succeeds, > 1 GiB and > 16 GiB inspection works.
    {
        const n_pos: u32 = 4;
        const hidden: u32 = 16;
        const n_kv_heads: u32 = 2;
        const head_dim: u32 = 32;
        const conv_k: u32 = 4;
        const ssm_n_heads: u32 = 2;
        const ssm_head_dim: u32 = 4;
        const ssm_inner: u32 = ssm_n_heads * ssm_head_dim;
        const ssm_n_groups: u32 = 2;
        const ssm_state_size: u32 = 4;
        const conv_dim: u32 = ssm_inner + 2 * ssm_n_groups * ssm_state_size;
        const conv_len: usize = @as(usize, conv_k - 1) * conv_dim;
        const ssm_len: usize = @as(usize, ssm_n_heads) * ssm_head_dim * ssm_state_size;
        const kv_elems: usize = @as(usize, n_pos) * n_kv_heads * head_dim;

        const conv_f32 = try a.alloc(f32, conv_len);
        defer a.free(conv_f32);
        const ssm_f32 = try a.alloc(f32, ssm_len);
        defer a.free(ssm_f32);
        @memset(conv_f32, 0.25);
        @memset(ssm_f32, -0.25);

        const k_f16_bytes = try a.alloc(u8, kv_elems * 2);
        defer a.free(k_f16_bytes);
        const v_f16_bytes = try a.alloc(u8, kv_elems * 2);
        defer a.free(v_f16_bytes);
        for (0..kv_elems) |i| {
            std.mem.writeInt(u16, k_f16_bytes[i * 2 ..][0..2], @bitCast(@as(f16, 1.0)), .little);
            std.mem.writeInt(u16, v_f16_bytes[i * 2 ..][0..2], @bitCast(@as(f16, 0.5)), .little);
        }

        const last_hidden = try a.alloc(f32, hidden);
        defer a.free(last_hidden);
        @memset(last_hidden, 0.125);

        var layer_pat = "M*".*;
        var mamba_layers = [_]mk.mk_chsp_mamba_layer_t{.{
            .conv_state = conv_f32.ptr,
            .conv_len = conv_len,
            .ssm_state = ssm_f32.ptr,
            .ssm_len = ssm_len,
        }};
        var attn_layers = [_]mk.mk_chsp_attn_layer_t{.{
            .k_bytes = k_f16_bytes.ptr,
            .v_bytes = v_f16_bytes.ptr,
            .kv_bytes_len = k_f16_bytes.len,
        }};
        var c_page: mk.mk_chsp_page_t = .{
            .envelope = .{
                .magic = "CHSP".*,
                .version = 2,
                .flags = mk.MK_HYBRID_FLAG_RECURRENT_INT8_G32,
                .header_bytes = mk.MK_HYBRID_ENVELOPE_BYTES + mk.MK_CHSP_FIXED_HEADER_BYTES + 2,
                .payload_bytes = 0,
                .n_pos = n_pos,
                .tmax = 64,
                .model_fingerprint = @splat(0x11),
                .tokenizer_fingerprint = @splat(0x22),
                .adapter_fingerprint = @splat(0x33),
                .prefix_token_sha256 = @splat(0x44),
                .recurrent_quant = mk.MK_RECURRENT_INT8_G32,
            },
            .header = .{
                .hidden = hidden,
                .n_mamba = 1,
                .n_attn = 1,
                .n_heads = 2,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .rope_dim = 0,
                .ssm_conv_kernel = conv_k,
                .ssm_inner_size = ssm_inner,
                .ssm_n_groups = ssm_n_groups,
                .ssm_state_size = ssm_state_size,
                .ssm_n_heads = ssm_n_heads,
                .ssm_head_dim = ssm_head_dim,
                .kv_type = mk.MK_HYBRID_KV_F16,
                .last_hidden_valid = 1,
                .position_contract_len = 0,
                .layer_pattern_len = 2,
                .position_contract = null,
                .layer_pattern = &layer_pat,
            },
            .mamba_layers = &mamba_layers,
            .n_mamba_layers = 1,
            .attn_layers = &attn_layers,
            .n_attn_layers = 1,
            .last_hidden = last_hidden.ptr,
            .last_hidden_len = hidden,
        };
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        try testing.expectEqual(@as(c_int, mk.MK_OK), mk.mk_chsp_encode(&c_page, mk.MK_RECURRENT_INT8_G32, &raw_ptr, &raw_len));
        defer mk.mk_free(raw_ptr);
        const chsp_wire = raw_ptr.?[0..raw_len];

        const exact_chsp_decoded: u64 =
            @as(u64, conv_len + ssm_len) * 4 +
            @as(u64, kv_elems) * 8 +
            @as(u64, hidden) * 4;
        try testing.expectEqual(@as(?u64, exact_chsp_decoded), page_mod.inspectChspFullDecodedBytes(chsp_wire));

        var cascade_layers = [_]mongrelkv.LayerSpec{
            .{ .kind = .mamba2 },
            .{ .kind = .full, .head_dim = head_dim, .n_kv_heads = n_kv_heads },
        };
        const cascade_geo: mongrelkv.ModelGeometry = .{
            .arch = .nemotron_h_cascade,
            .model_type = "nemotron_h",
            .num_hidden_layers = 2,
            .hidden_size = hidden,
            .max_context = 64,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .ssm_conv_kernel = conv_k,
            .ssm_inner_size = ssm_inner,
            .ssm_n_groups = ssm_n_groups,
            .ssm_state_size = ssm_state_size,
            .ssm_n_heads = ssm_n_heads,
            .ssm_head_dim = ssm_head_dim,
            .layers = &cascade_layers,
        };
        const vp: security.VerifiedPage = .{
            .bytes = chsp_wire,
            .crc32 = security.computeCrc32(chsp_wire),
            .sha256_hex = security.computeSha256Hex(chsp_wire),
        };
        var ce: security.ByteCeilingExceeded = .{
            .kind = .decoded,
            .required_bytes = 0,
            .limit_bytes = 0,
            .hard_max_bytes = security.HARD_MAX_DECODED_BYTES,
        };
        try expectError(error.DecodedSizeLimitExceeded, page_mod.stageVerifiedPage(a, &vp, &cascade_geo, .{
            .max_decoded_bytes = @intCast(exact_chsp_decoded - 1),
            .ceiling_error = &ce,
        }));
        try testing.expectEqual(security.ByteCeilingKind.decoded, ce.kind);
        try testing.expectEqual(exact_chsp_decoded, ce.required_bytes);

        var ok_staged = try page_mod.stageVerifiedPage(a, &vp, &cascade_geo, .{
            .max_decoded_bytes = @intCast(exact_chsp_decoded),
        });
        defer ok_staged.deinit();
        try testing.expectEqual(page_mod.PageFormat.chsp, ok_staged.format);

        if (@sizeOf(usize) > 4) {
            var big_hdr: [152 + 58 + 1]u8 = @splat(0);
            @memcpy(big_hdr[0..4], "CHSP");
            std.mem.writeInt(u16, big_hdr[4..6], 2, .little);
            std.mem.writeInt(u16, big_hdr[6..8], mk.MK_HYBRID_FLAG_RECURRENT_INT8_G32, .little);
            std.mem.writeInt(u32, big_hdr[8..12], 152 + 58 + 1, .little);
            std.mem.writeInt(u32, big_hdr[12..16], 0, .little);
            const big_n_pos: u32 = 196608;
            std.mem.writeInt(u32, big_hdr[16..20], big_n_pos, .little);
            std.mem.writeInt(u32, big_hdr[20..24], big_n_pos, .little);
            const fh = big_hdr[152 .. 152 + 58];
            std.mem.writeInt(u32, fh[0..4], 16, .little);
            std.mem.writeInt(u32, fh[8..12], 1, .little);
            std.mem.writeInt(u32, fh[12..16], 4, .little);
            std.mem.writeInt(u32, fh[16..20], 4, .little);
            std.mem.writeInt(u32, fh[20..24], 256, .little);
            std.mem.writeInt(u32, fh[28..32], 1, .little);
            fh[52] = mk.MK_HYBRID_KV_F16;
            fh[53] = 1;
            std.mem.writeInt(u16, fh[56..58], 1, .little);
            big_hdr[152 + 58] = '*';
            const big_req = page_mod.inspectChspFullDecodedBytes(&big_hdr) orelse return error.TestUnexpectedResult;
            try testing.expect(big_req > 1024 * 1024 * 1024);
            try testing.expectEqual(@as(u64, big_n_pos) * 4 * 256 * 8 + 16 * 4, big_req);

            const huge_n_pos: u32 = 2_621_440;
            std.mem.writeInt(u32, big_hdr[16..20], huge_n_pos, .little);
            std.mem.writeInt(u32, big_hdr[20..24], huge_n_pos, .little);
            const huge_req = page_mod.inspectChspFullDecodedBytes(&big_hdr) orelse return error.TestUnexpectedResult;
            try testing.expect(huge_req > security.HARD_MAX_DECODED_BYTES);
            try testing.expectEqual(@as(u64, huge_n_pos) * 4 * 256 * 8 + 16 * 4, huge_req);
        }
    }
}
