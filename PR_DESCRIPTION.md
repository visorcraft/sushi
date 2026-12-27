# MongrelKV (`MKKV` v1/v2 + `MHSP` v1/v2) Integration for Sushi

## Summary

Adds opt-in, fail-closed **Mindfall MongrelKV** support to Sushi (`Sushi Cooler` + HTTP server + scheduler), consuming the canonical C11 reference implementation (`mongrelkv.h`) directly with **zero duplicated wire codec code**.

### Supported Formats & Architecture Matrix
- **`MKKV` v1/v2 (sparse global-only KV pages)**: Supported for standard / sliding-window attention models with FP64 RoPE position rebasing (`delta_pos = pos_offset - captured_token_origin`), complete global-layer coverage + all-or-zero SWA coverage (rejecting partial global/SWA pages and duplicate layer IDs), exact empty-SWA semantics (local SWA layers untouched), and fail-closed checks against post-RoPE K-norm / YaRN extension factors when `delta_pos != 0`.
- **`MHSP` v1/v2 (hybrid GDN + QSA + PLE state pages)**: Supported natively for Sushi's non-looped Qwen4 hybrid architecture (`qwen4_exp`, `qwen4_moe`, failing closed on Looped Qwen4 `cfg.loop.active` and models exceeding the 128-layer geometry table) — hydrates QSA KV layers, linearized 64-entry circular QSA indexer ring (`aux_state`, `qsa_pooled`, `qsa_hist_rows`), GDN `conv_state` + `ssm_state` (in `cfg.gdnStateDtype()`), and PLE `conv_state` + exact `ngram_size - 1` EOS-padded `ple_prev`. Fails closed on partial QSA/GDN layers (`n_pos > 0`), `pos_offset != 0`, and non-dense KV quantization modes.
- **`CHSP` v1/v2 & unsupported architectures (`dsv41`, `mistral5`, `hy4flash`)**: Decoded and conformance-verified via canonical `mongrelkv.h`, and rejected **fail-closed** (`UnsupportedArchitecture` -> HTTP 400) on architectures that do not implement matching state hydration.

### Direct Canonical Codec Integration (Zero Duplicated Wire Code)
- `lib/mongrelkv_impl.c` compiles the single C11 implementation unit (`#define MONGRELKV_IMPLEMENTATION` + `#include "mongrelkv.h"`).
- `build.zig` resolves the canonical header directory via `-Dmongrelkv-c-dir`, `$MONGRELKV_C_DIR`, or sibling `../mongrelkv/c`, translates `mongrelkv.h` with `b.addTranslateC` as module `mongrelkv_c`, and links `mongrelkv_c_impl` across `sushi`, `libsushi_engine.dylib`, `-Dunits=true` compilation units, host test buckets, and the cross-platform `zig build mongrelkv-test` step.

### Security & Isolation (`spec/SECURITY.md`)
- **Disabled by default** with zero overhead on standard requests: `request_ingress.resolveMongrelKv` fast-paths on `!mongrelkv.request.hasAnyField(root)` before inspecting `lm.config` or allocating.
- **Opt-in CLI flags** (wired through `src/flag_value.zig`, `src/cli_flags.zig`, `src/adaptive_config.zig`, `src/help.zig`, `src/fixtures/help.txt`, `src/server.zig`, and `src/mongrelkv_host.zig`):
  - `--enable-mongrel-kv-dir <dir>` (repeatable up to 16 allowlisted directories)
  - `--mongrel-kv-hmac-key-file <path>` (read once via `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` enforcing `S_ISREG`, current UID ownership, and strict `0600` permissions)
  - `--mongrel-kv-system-prompt-sha256 <hex>`
  - `--mongrel-kv-base-fingerprint <hex>`
  - `--enable-mongrel-kv-inline` (explicit opt-in for `mongrel_kv_page_b64`)
- **Confinement & Integrity (`src/mongrelkv/security.zig`)**: delegates confined file reads to `mk_read_file_confined` (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, component-wise symlink rejection, `S_ISREG` / FIFO rejection, bounded byte ceilings), validates CRC32 / SHA-256 / RFC 2104 HMAC-SHA256 / `.raw` sidecar combined checksums, rejects unsigned client `mongrel_kv_manifest_json` when no server HMAC key is configured, rejects `mongrel_kv_manifest_json` paired with disk `mongrel_kv_page`, enforces `max_manifest_bytes`, requires manifest provenance whenever any system-prompt / base / hybrid fingerprint expectation is active, and fails closed on malformed/non-text system prompt blocks (`MalformedSystemPrompt` -> HTTP 400).
- **Thinking, Completion-Surface & Multimodal Gates**: rejects `enable_thinking == true` in manifests and all active/malformed thinking/reasoning/effort/budget request controls (`enable_thinking`, `chat_template_kwargs.{enable_thinking,preserve_thinking,thinking,effort,reasoning_effort,*budget*}`, `thinking`, `reasoning`, `output_config.effort`, `reasoning_effort`, `effort`, and budget keys) with HTTP 400; clamps `enable_thinking = false`, `reasoning_budget = -1`, and `effort_word`/`template_effort = null` when a MongrelKV page is attached; unconditionally rejects `system_prompt_sha256` (policy or manifest, including `sha256("")`) on `/v1/completions`; clamps `max_tokens` against `effective_prompt_len = prompt_ids.len + n_tokens`; follows Sushi's `[MONGRELKV-OFF]` fail-closed startup disable convention on invalid CLI flags; and rejects multimodal inputs combined with `mongrel_kv_pos_offset > 0` with HTTP 400.
- **Prefix-Cache, Batching & Speculative Isolation**:
  - Escapes caller-supplied `prompt_cache_key` values starting with `"mongrelkv:"` to `"standard:mongrelkv:"` in `src/request_parse.zig`.
  - Hydrated slots mix `mongrelkv:<sha256>` isolation salt into `cache_key`, set `skip_prefix_cache = true`, disable `enable_mtp`/`enable_drafter`/`may_continue`, opt out of `packedPrefillEligible` (`src/arch/sched.zig`) and batched decode (`src/scheduler/decode_tick.zig`), and bypass all prefix-cache write-through and commit paths (`src/scheduler/prefix_ops.zig`).
  - Two-phase staging (`StagedHydration`) + pre-commit TOCTOU re-verification (`verifyBeforeCommit`) + checked FP16/BF16 narrowing (`|v| <= 65504.0` for FP16) in `src/mongrelkv_hydrate.zig`.
  - Wired uniformly across all 4 HTTP generation surfaces (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`), with late hydration errors registered in `src/err_name.zig` and mapped to HTTP 400 in `src/generation_stream.zig`.

### Architecture Layering Compliance
- Concrete architecture classification (`hybrid_mhsp` vs `unsupported` vs `standard_or_swa`) routes through `src/arch/meta.zig` (`mongrelkvKindOfModelType`), keeping shared production code (`src/mongrelkv/*`, `src/mongrelkv_host.zig`, `src/mongrelkv_geometry.zig`, `src/mongrelkv_hydrate.zig`) free of hardcoded architecture names and preserving Sushi's `-Dunits=true` import closures.

## Verification

### Verified Locally on Linux (x86_64, Zig 0.17.1, GCC & Clang)
- `zig build mongrelkv-test --summary all` — **10/10 PASS**:
  - All 11 positive `MKKV`/`MHSP`/`CHSP` v1/v2 conformance fixtures (exact `byte_len`, `crc32`, `sha256`, and dequantized FP32 little-endian SHA-256 digests).
  - All 33 adversarial negative conformance fixtures failing closed (including canonical INT8, spoofed `is_global`, MHSP `prefix_token_sha256` mismatch, and CHSP layer-pattern/SSM checks).
  - All 3 FP64 RoPE rebasing fixtures (`<= max_abs_tol` and bit-exact unrotated coordinate ranges) plus post-RoPE K-norm & YaRN fail-closed checks.
  - Golden RFC 2104 HMAC-SHA256, closed manifest schema + duplicate-key rejection + mandatory `.raw` `content_hash`/`checksum` page binding when HMAC is active, bound provenance bundle (`base_fingerprint` / `vo_basis_sha256` + strict boolean `is_oscar_rv_folded`), and all negative security fixtures.
  - POSIX confinement (symlink, `mkfifo`, traversal, outside-allowlist) & normative `spec/SECURITY.md` §5 binary isolation salt + namespace-spoofing escape tests.
  - Sparse global-only `MKKV` v2 + empty-SWA + `P_orig` RoPE rebasing + TOCTOU tamper rejection.
  - Circular 64-entry QSA `indexer_ring` linearization + `idx_kpool` / partial-indexer fail-closed validation + exact `ngram_size - 1` EOS-padded `ple_prev` extraction.
  - Hybrid `MHSP` v2 hydration + `captured_token_origin == 0` & `SHA256(le32(tok_hist)) == envelope.prefix_token_sha256` verification + fail-closed `CHSP` v2 rejection.
  - HTTP API request validation across all 4 endpoints (zero-overhead fast path, disabled-by-default dir/inline, traversal, full thinking/reasoning knob rejection, `/v1/completions` system-prompt-bound fail-closed, unsigned/oversized inline manifest rejection, malformed system prompt rejection, hybrid fingerprint checks, multimodal + offset rejection).
- `zig build lint` — **0 violations** across Sushi's full AST/layering/architecture rule suite.
- `python3 scripts/unit_closure.py --strict` — **0 cross-unit leaks** across all 23 `-Dunits=true` compilation units.
- `zig ast-check` across every added and modified `.zig` file — **PASS**.
- Strict C11 ASan + UBSan bridge (`tests/test_mongrelkv_c_bridge.c` + `lib/mongrelkv_impl.c`) under both **GCC** and **Clang** (`-std=c11 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined`) — **0 warnings, 0 errors, 0 UB/leaks**.

### Not Verified in This Linux Environment (Requires Apple Silicon macOS 26.2+ / Metal)
- Full macOS `zig build sushi`, `zig build check`, `zig build test-host`, `zig build test`, and live Metal/Cooler GPU hydration (`src/mongrelkv_hydrate.zig` against real Qwen4/Gemma Metal tensors and end-to-end HTTP server execution) could not be compiled or executed on this Linux host because Sushi targets Apple Silicon macOS 26.2+ (`Metal.framework` / `AppKit` / `IOSurface`). Those targets must be compiled and smoke-tested on an Apple Silicon macOS runner before merge.
