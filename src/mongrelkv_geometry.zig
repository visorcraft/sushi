//! Target `ModelGeometry` builder translating a loaded Sushi `ModelConfig`
//! into fail-closed MongrelKV architectural geometry via `arch/meta.zig`.

const arch_meta = @import("arch/meta.zig");
const model_mod = @import("model.zig");
const mongrelkv = @import("mongrelkv/root.zig");

/// Derive a fail-closed `mongrelkv.ModelGeometry` from an active Sushi `ModelConfig`.
/// Routes concrete architecture capabilities through `src/arch/meta.zig` so shared
/// production code stays architecture-agnostic and fails closed on unsupported hybrids.
pub fn fromModelConfig(cfg: *const model_mod.ModelConfig, layer_buf: *[128]mongrelkv.LayerSpec) mongrelkv.ModelGeometry {
    // Fail closed if the model exceeds the static layer buffer or enables looped extra passes
    // (Looped Qwen4 carries extra-pass `LoopLayerExtra` state not present in `MHSP`).
    if (cfg.num_hidden_layers > layer_buf.len or cfg.loop.active) {
        return .{
            .arch = .other,
            .model_type = cfg.model_type,
            .num_hidden_layers = cfg.num_hidden_layers,
            .hidden_size = cfg.hidden_size,
            .vocab_size = cfg.vocab_size,
            .max_context = cfg.max_position_embeddings,
        };
    }
    const n_layers: usize = @intCast(cfg.num_hidden_layers);
    const arch: mongrelkv.ArchFamily = switch (arch_meta.mongrelkvKindOfModelType(cfg.model_type)) {
        .hybrid_mhsp => .hybrid_mhsp,
        .unsupported => .other,
        .standard_or_swa => if (cfg.full_attention_interval > 0) .other else .standard_or_gemma,
    };

    const yarn_ext: f64 = if (cfg.rope_yarn and cfg.yarn_factor > 1.0) @as(f64, cfg.yarn_factor) else 0.0;
    const freq_scale: f64 = if (cfg.rope_scaling_factor > 0.0) 1.0 / @as(f64, cfg.rope_scaling_factor) else 1.0;

    for (0..n_layers) |i| {
        const li: u32 = @intCast(i);
        const kind: @FieldType(mongrelkv.LayerSpec, "kind") = if (arch == .hybrid_mhsp)
            if (cfg.isLinearLayer(li)) .gdn else .full
        else if (arch == .other)
            .other
        else if (cfg.isGlobalLayer(li))
            .full
        else
            .sliding;

        const is_global = kind == .full;
        const hd: u32 = cfg.layerHeadDim(li);
        const rdim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(hd)) * @as(f64, cfg.partial_rotary_factor)));

        layer_buf[i] = .{
            .kind = kind,
            .head_dim = hd,
            .n_kv_heads = cfg.layerKVHeads(li),
            .rope_dim = rdim,
            .rope_base = if (is_global) @as(f64, cfg.rope_theta) else @as(f64, cfg.rope_local_base_freq),
            .rope_style = .neox,
            .freq_scale = freq_scale,
            .has_k_norm_after_rope = false,
            .yarn_ext_factor = yarn_ext,
        };
    }

    return .{
        .arch = arch,
        .model_type = cfg.model_type,
        .num_hidden_layers = cfg.num_hidden_layers,
        .hidden_size = cfg.hidden_size,
        .vocab_size = cfg.vocab_size,
        .max_context = cfg.max_position_embeddings,
        .n_kv_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .global_head_dim = cfg.global_head_dim,
        .has_sliding_window = cfg.has_sliding_window,
        .sliding_window = cfg.sliding_window,
        .sliding_window_pattern = cfg.sliding_window_pattern,
        .rope_proportional = false,
        .rope_theta = @as(f64, cfg.rope_theta),
        .rope_local_base = @as(f64, cfg.rope_local_base_freq),
        .partial_rotary_factor_global = @as(f64, cfg.partial_rotary_factor),
        .freq_scale = freq_scale,
        .has_k_norm_after_rope = false,
        .yarn_ext_factor = yarn_ext,
        .layers = layer_buf[0..n_layers],
        .gdn_nk = cfg.linear_num_key_heads,
        .gdn_nv = cfg.linear_num_value_heads,
        .gdn_dk = cfg.linear_key_head_dim,
        .gdn_dv = cfg.linear_value_head_dim,
        .gdn_dconv = cfg.linear_conv_kernel_dim,
        .ple_index = if (cfg.ple_layer_idx >= 0) @intCast(cfg.ple_layer_idx) else 0,
        .ple_conv_k = cfg.ple_conv_kernel,
        .ple_ngram = cfg.ngram_size,
        .hc = cfg.hc_count,
        .idx_hd = cfg.indexer_head_dim,
        .idx_kpool = cfg.indexer_compress_ratio,
    };
}
