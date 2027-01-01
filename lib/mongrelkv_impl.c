/* Single-header MongrelKV C11 implementation unit (zero duplicated wire codec). */
#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"

/* ----------------------------------------------------------------------------
 * Caller-bounded MKKV / MHSP / CHSP decode entry points built directly on the
 * canonical static helpers from mongrelkv.h so explicit blob/decoded ceilings
 * override process environment in both directions and hybrid decoders honor
 * the 4 GiB default / 16 GiB hard decoded cap without pre-check allocations.
 * -------------------------------------------------------------------------- */

static mk_status_t mk_hybrid_envelope_decode_bounded(
    const uint8_t *data, size_t len, size_t max_blob_bytes, mk_hybrid_envelope_t *out) {
    mk_status_t st;
    uint64_t total = 0u;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL || max_blob_bytes == 0u || max_blob_bytes > MK_HARD_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0 && memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    memcpy(out->magic, data, 4u);
    out->version       = mk_read_u16_le(data + 4u);
    out->flags         = mk_read_u16_le(data + 6u);
    out->header_bytes  = mk_read_u32_le(data + 8u);
    out->payload_bytes = mk_read_u32_le(data + 12u);
    out->n_pos         = mk_read_u32_le(data + 16u);
    out->tmax          = mk_read_u32_le(data + 20u);
    memcpy(out->model_fingerprint,     data + 24u,  MK_FINGERPRINT_BYTES);
    memcpy(out->tokenizer_fingerprint, data + 56u,  MK_FINGERPRINT_BYTES);
    memcpy(out->adapter_fingerprint,   data + 88u,  MK_FINGERPRINT_BYTES);
    memcpy(out->prefix_token_sha256,   data + 120u, MK_FINGERPRINT_BYTES);

    st = mk_hybrid_resolve_quant(out->version, out->flags, &out->recurrent_quant);
    if (st != MK_OK) {
        return st;
    }
    if ((size_t)out->header_bytes < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    if (out->n_pos == 0u || out->tmax == 0u || out->n_pos > out->tmax) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_add_u64((uint64_t)out->header_bytes, (uint64_t)out->payload_bytes, &total)) {
        return MK_ERR_OVERFLOW;
    }
    if (total > (uint64_t)max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total != (uint64_t)len) {
        return (total > (uint64_t)len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

static mk_status_t mk_hybrid_kv_head_bytes_bounded(
    uint8_t kv_type, uint32_t head_dim, size_t max_bytes, size_t *out) {
    uint64_t f[2];
    if (head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        f[0] = (uint64_t)head_dim;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, max_bytes, out);
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        f[0] = (uint64_t)(head_dim / 32u);
        f[1] = 34u;
        return mk_checked_byte_len(f, 2u, max_bytes, out);
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_hybrid_kv_tensor_bytes_bounded(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    size_t max_bytes, size_t *out) {
    size_t hb = 0u;
    uint64_t f[3];
    mk_status_t st = mk_hybrid_kv_head_bytes_bounded(kv_type, head_dim, max_bytes, &hb);
    if (st != MK_OK) {
        return st;
    }
    f[0] = (uint64_t)n_pos;
    f[1] = (uint64_t)n_kv_heads;
    f[2] = (uint64_t)hb;
    return mk_checked_byte_len(f, 3u, max_bytes, out);
}

static mk_status_t mk_hybrid_kv_validate_finite_bounded(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    size_t max_bytes) {
    size_t exp_bytes = 0u;
    mk_status_t st;
    size_t i;

    if (data == NULL && data_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes_bounded(kv_type, n_pos, n_kv_heads, head_dim, max_bytes, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        for (i = 0u; i < data_len; i += 34u) {
            uint16_t s_bits = mk_read_u16_le(data + i);
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_hybrid_recurrent_encoded_len_bounded(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t max_bytes, size_t *out_bytes) {
    uint64_t n = (uint64_t)n_elements;
    if (out_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (quant == MK_RECURRENT_FP32) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 4u;
        return mk_checked_byte_len(f, 2u, max_bytes, out_bytes);
    }
    if (quant == MK_RECURRENT_BF16) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, max_bytes, out_bytes);
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        uint64_t n_groups = (n == 0u) ? 0u : ((n - 1u) / MK_HYBRID_GROUP_SIZE + 1u);
        uint64_t scale_bytes = 0u, total = 0u;
        if (!mk_mul_u64(n_groups, 2u, &scale_bytes) ||
            !mk_add_u64(scale_bytes, n, &total)) {
            return MK_ERR_OVERFLOW;
        }
        if (total > (uint64_t)max_bytes) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_bytes = (size_t)total;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_hybrid_recurrent_decode_bounded(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t max_wire_bytes, float *out_f32) {
    size_t exp_len = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || (out_f32 == NULL && n_elements > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len_bounded(n_elements, quant, max_wire_bytes, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_len) {
        return (data_len < exp_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (quant == MK_RECURRENT_FP32) {
        for (i = 0u; i < n_elements; ++i) {
            float v = mk_read_f32_le(data + i * 4u);
            if (!isfinite(v)) {
                return MK_ERR_NON_FINITE;
            }
            out_f32[i] = v;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_BF16) {
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t cursor = 0u;
        size_t out_pos = 0u;
        size_t remaining = n_elements;
        while (remaining > 0u) {
            size_t group_len = (remaining < MK_HYBRID_GROUP_SIZE) ? remaining : MK_HYBRID_GROUP_SIZE;
            uint16_t s_bits = mk_read_u16_le(data + cursor);
            float scale = 0.0f;
            size_t j;
            cursor += 2u;
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            st = mk_f16_to_f32_finite(s_bits, &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < group_len; ++j) {
                int8_t q = mk_u8_to_i8(data[cursor + j]);
                float v;
                if (q == INT8_MIN) {
                    return MK_ERR_BAD_QUANT;
                }
                if (s_bits == 0u && q != 0) {
                    return MK_ERR_BAD_QUANT;
                }
                v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[out_pos + j] = v;
            }
            cursor += group_len;
            out_pos += group_len;
            remaining -= group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_read_f32_alloc_bounded(
    const uint8_t *buf, size_t buf_len, size_t *pos, size_t n_el, size_t max_bytes, float **out) {
    size_t nbytes = 0u, end = 0u, i;
    float *arr;
    if (n_el > max_bytes / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n_el * 4u;
    if (!mk_add_size(*pos, nbytes, &end) || end > buf_len) {
        return MK_ERR_TRUNCATED;
    }
    arr = (float *)malloc((n_el > 0u ? n_el : 1u) * sizeof(float));
    if (arr == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < n_el; ++i) {
        float v = mk_read_f32_le(buf + *pos + i * 4u);
        if (!isfinite(v)) {
            free(arr);
            return MK_ERR_NON_FINITE;
        }
        arr[i] = v;
    }
    *pos = end;
    *out = arr;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_parse_with_limits(
    const uint8_t *data,
    size_t len,
    int strict_bolt_geometry,
    size_t max_blob_bytes,
    size_t max_decoded_bytes,
    mk_mkkv_page_t *out) {
    uint16_t version, group_size, n_kv_heads, n_layers, flags;
    uint8_t scope_byte, quant_byte;
    uint32_t n_tokens;
    mk_mkkv_scope_t scope;
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    int is_mla = 0;
    int is_generic_global = 0;
    uint16_t prev_lid = 0u;
    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    mk_mkkv_layer_view_t *layers = NULL;
    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL ||
        max_blob_bytes == 0u || max_blob_bytes > MK_HARD_MAX_PAGE_BYTES ||
        max_decoded_bytes == 0u || max_decoded_bytes > MK_HARD_MAX_DECODED_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_MKKV_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MKKV", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    version    = mk_read_u16_le(data + 4u);
    scope_byte = data[6u];
    quant_byte = data[7u];
    group_size = mk_read_u16_le(data + 8u);
    n_kv_heads = mk_read_u16_le(data + 10u);
    n_tokens   = mk_read_u32_le(data + 12u);
    n_layers   = mk_read_u16_le(data + 16u);
    flags      = mk_read_u16_le(data + 18u);

    if (flags != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (scope_byte > (uint8_t)MK_SCOPE_GENERIC_MLA) {
        return MK_ERR_BAD_HEADER;
    }
    scope = (mk_mkkv_scope_t)scope_byte;
    is_mla = (scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;
    is_generic_global = (scope == MK_SCOPE_GENERIC_GLOBAL || is_mla) ? 1 : 0;
    if (is_generic_global) {
        if (strict_bolt_geometry) {
            return MK_ERR_BAD_HEADER;
        }
        if (n_tokens == 0u || n_kv_heads == 0u ||
            n_layers == 0u || (size_t)n_layers > MK_MKKV_MAX_GENERIC_LAYERS) {
            return MK_ERR_BAD_HEADER;
        }
        exp_count = (size_t)n_layers;
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) {
            return st;
        }
        if (n_tokens == 0u || n_kv_heads == 0u || (size_t)n_layers != exp_count) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
            return MK_ERR_BAD_HEADER;
        }
    }

    if (version == MK_MKKV_VERSION_V1) {
        st = mk_mkkv_quant_from_v1_u8(quant_byte, &page_quant);
        if (st != MK_OK) {
            return st;
        }
        if (group_size != mk_mkkv_quant_group_size(page_quant)) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) {
            return MK_ERR_BAD_QUANT;
        }
        if (group_size != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    layers = (mk_mkkv_layer_view_t *)calloc(exp_count, sizeof(mk_mkkv_layer_view_t));
    if (layers == NULL) {
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < exp_count; ++i) {
        size_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                ? MK_MKKV_V1_LAYER_DESC_BYTES
                                : MK_MKKV_V2_LAYER_DESC_BYTES;
        size_t desc_end = 0u;
        const uint8_t *d;
        uint16_t lid, head_dim;
        uint8_t is_global;
        int exp_global;
        mk_mkkv_quant_t lq;
        uint32_t k_len, v_len, ks_len, vs_len;
        size_t n_el = 0u, exp_k_dlen = 0u, exp_v_dlen = 0u, exp_k_slen = 0u, exp_v_slen = 0u;
        size_t end_off = 0u;
        uint64_t layer_fp32 = 0u;

        if (!mk_add_size(pos, desc_bytes, &desc_end) || desc_end > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        d = data + pos;
        pos = desc_end;

        lid = mk_read_u16_le(d + 0u);
        head_dim = mk_read_u16_le(d + 2u);
        if (is_generic_global) {
            if (i > 0u && lid <= prev_lid) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            prev_lid = lid;
            exp_global = 1;
        } else {
            if (lid != exp_layers[i]) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            exp_global = mk_mkkv_is_global_layer(lid);
        }

        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] > 1u) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[5u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = d[4u];
            lq = page_quant;
            k_len  = mk_read_u32_le(d + 6u);
            v_len  = mk_read_u32_le(d + 10u);
            ks_len = mk_read_u32_le(d + 14u);
            vs_len = mk_read_u32_le(d + 18u);
        } else {
            uint8_t layer_gs;
            st = mk_mkkv_quant_from_v2_u8(d[4u], &lq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            layer_gs = d[5u];
            if ((uint16_t)layer_gs != mk_mkkv_quant_group_size(lq)) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[6u] != 0u || d[7u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = (uint8_t)exp_global;
            k_len  = mk_read_u32_le(d + 8u);
            v_len  = mk_read_u32_le(d + 12u);
            ks_len = mk_read_u32_le(d + 16u);
            vs_len = mk_read_u32_le(d + 20u);
        }

        if ((int)is_global != exp_global) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry) {
            uint16_t exp_hd = is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
        }

        st = mk_mkkv_expected_layer_kv_lens_bounded(scope, lq, n_tokens, n_kv_heads, head_dim,
                                                    max_blob_bytes,
                                                    &n_el, &exp_k_dlen, &exp_v_dlen,
                                                    &exp_k_slen, &exp_v_slen);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
        {
            uint64_t plane_bytes = is_mla ? 4u : 8u;
            mk_mkkv_quant_t k_sq = MK_MKKV_QUANT_BF16;
            mk_mkkv_quant_t v_sq = MK_MKKV_QUANT_BF16;
            if ((size_t)k_len != exp_k_dlen || (size_t)v_len != exp_v_dlen ||
                (size_t)ks_len != exp_k_slen || (size_t)vs_len != exp_v_slen) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }

            if (!mk_mul_u64((uint64_t)n_el, plane_bytes, &layer_fp32) ||
                !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes) ||
                expanded_fp32_bytes > (uint64_t)max_decoded_bytes) {
                free(layers);
                return MK_ERR_SIZE_LIMIT;
            }

            layers[i].layer_id = lid;
            layers[i].head_dim = head_dim;
            layers[i].is_global = is_global;
            layers[i].quant = lq;

            if (!mk_add_size(pos, exp_k_dlen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].k_data = data + pos;
            layers[i].k_data_len = exp_k_dlen;
            pos = end_off;

            if (!mk_add_size(pos, exp_v_dlen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].v_data = (exp_v_dlen > 0u) ? (data + pos) : NULL;
            layers[i].v_data_len = exp_v_dlen;
            pos = end_off;

            if (!mk_add_size(pos, exp_k_slen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].k_scales_f16 = (exp_k_slen > 0u) ? (data + pos) : NULL;
            layers[i].k_scales_len = exp_k_slen;
            pos = end_off;

            if (!mk_add_size(pos, exp_v_slen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].v_scales_f16 = (exp_v_slen > 0u) ? (data + pos) : NULL;
            layers[i].v_scales_len = exp_v_slen;
            pos = end_off;

            st = mk_mkkv_quant_k_storage(lq, &k_sq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            st = mk_mkkv_validate_finite_tensor(layers[i].k_data, layers[i].k_data_len,
                                                layers[i].k_scales_f16, layers[i].k_scales_len, k_sq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            if (!is_mla) {
                st = mk_mkkv_quant_v_storage(lq, &v_sq);
                if (st != MK_OK) {
                    free(layers);
                    return st;
                }
                st = mk_mkkv_validate_finite_tensor(layers[i].v_data, layers[i].v_data_len,
                                                    layers[i].v_scales_f16, layers[i].v_scales_len, v_sq);
                if (st != MK_OK) {
                    free(layers);
                    return st;
                }
            }
        }
    }

    if (pos != len) {
        free(layers);
        return MK_ERR_TRAILING_BYTES;
    }

    out->version = version;
    out->scope = scope;
    out->page_quant = page_quant;
    out->group_size = group_size;
    out->n_kv_heads = n_kv_heads;
    out->n_tokens = n_tokens;
    out->n_layers = n_layers;
    out->is_mixed_v2 = (version == MK_MKKV_VERSION_V2) ? 1u : 0u;
    out->layers = layers;
    return MK_OK;
}

static mk_status_t mk_hybrid_kv_tensor_bytes_u64(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim, uint64_t *out) {
    uint64_t hb = 0u, tmp = 0u;
    if (head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        if (!mk_mul_u64((uint64_t)head_dim, 2u, &hb)) return MK_ERR_OVERFLOW;
    } else if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) return MK_ERR_BAD_HEADER;
        if (!mk_mul_u64((uint64_t)(head_dim / 32u), 34u, &hb)) return MK_ERR_OVERFLOW;
    } else {
        return MK_ERR_BAD_QUANT;
    }
    if (!mk_mul_u64((uint64_t)n_pos, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, hb, out)) {
        return MK_ERR_OVERFLOW;
    }
    return MK_OK;
}

static mk_status_t mk_hybrid_recurrent_encoded_len_u64(
    uint64_t n_elements, mk_hybrid_recurrent_quant_t quant, uint64_t *out_bytes) {
    if (out_bytes == NULL) return MK_ERR_INVALID_ARG;
    if (quant == MK_RECURRENT_FP32) {
        return mk_mul_u64(n_elements, 4u, out_bytes) ? MK_OK : MK_ERR_OVERFLOW;
    }
    if (quant == MK_RECURRENT_BF16) {
        return mk_mul_u64(n_elements, 2u, out_bytes) ? MK_OK : MK_ERR_OVERFLOW;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        uint64_t n_groups = (n_elements == 0u) ? 0u : ((n_elements - 1u) / MK_HYBRID_GROUP_SIZE + 1u);
        uint64_t scale_bytes = 0u;
        if (!mk_mul_u64(n_groups, 2u, &scale_bytes) ||
            !mk_add_u64(scale_bytes, n_elements, out_bytes)) {
            return MK_ERR_OVERFLOW;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mhsp_geometry_unbounded(
    const mk_mhsp_header_t *h, uint32_t n_pos,
    uint64_t *out_kv_bytes, uint64_t *out_kv_fp32_pair_bytes,
    uint64_t *out_ring_el, uint64_t *out_conv_el, uint64_t *out_state_el,
    uint64_t *out_ple_el, uint64_t *out_nextn_el) {
    uint64_t gdn_keys = 0u, gdn_vals = 0u, gdn_c = 0u;
    uint32_t max_layers;
    uint64_t kv_el = 0u, kv_pair = 0u, tmp = 0u;
    mk_status_t st;

    if (h->enable_thinking != 0u || h->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (h->has_mtp > 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->vocab == 0u || h->gdn_dconv == 0u || h->ple_conv_k == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    max_layers = (h->has_mtp != 0u) ? 65535u : 65536u;
    if (h->n_layers > max_layers ||
        ((uint64_t)h->n_qsa + (uint64_t)h->n_gdn) != (uint64_t)h->n_layers) {
        return MK_ERR_BAD_HEADER;
    }
    if ((h->n_layers > 0u && h->ple_index >= h->n_layers) || h->ple_ngram > 64u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes_u64(h->kv_type, n_pos, h->n_kv_heads, h->head_dim, out_kv_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_mul_u64((uint64_t)n_pos, (uint64_t)h->n_kv_heads, &kv_el) ||
        !mk_mul_u64(kv_el, (uint64_t)h->head_dim, &kv_el) ||
        !mk_mul_u64(kv_el, 8u, &kv_pair)) {
        return MK_ERR_OVERFLOW;
    }
    *out_kv_fp32_pair_bytes = kv_pair;

    if (!mk_mul_u64((uint64_t)h->gdn_nk, (uint64_t)h->gdn_dk, &gdn_keys) ||
        !mk_mul_u64(gdn_keys, 2u, &gdn_keys) ||
        !mk_mul_u64((uint64_t)h->gdn_nv, (uint64_t)h->gdn_dv, &gdn_vals) ||
        !mk_add_u64(gdn_keys, gdn_vals, &gdn_c)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)(h->gdn_dconv - 1u), gdn_c, out_conv_el)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)h->gdn_nv, (uint64_t)h->gdn_dk, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)h->gdn_dv, out_state_el)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)(h->ple_conv_k - 1u), (uint64_t)h->ple_ngram, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)h->hc, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)h->hidden, out_ple_el)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)h->hc, (uint64_t)h->hidden, out_nextn_el)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)MK_MHSP_INDEXER_RING_ENTRIES, (uint64_t)h->idx_hd, out_ring_el)) {
        return MK_ERR_OVERFLOW;
    }
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_inspect_decoded_bytes(
    const uint8_t *data, size_t len, uint64_t *out_required_decoded) {
    mk_hybrid_envelope_t env;
    mk_mhsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    uint64_t kv_bytes_u64 = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t kv_fp32_pair_bytes = 0u;
    uint64_t expected_rows_u64 = 0u;
    size_t expected_rows = 0u, pos = 0u, i;
    mk_mhsp_layer_row_t *rows = NULL;
    uint64_t expanded_total = 0u, tmp = 0u;
    mk_status_t st;

    if (out_required_decoded != NULL) {
        *out_required_decoded = 0u;
    }
    if (data == NULL || out_required_decoded == NULL || len < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    memset(&env, 0, sizeof(env));
    memcpy(env.magic, data, 4u);
    env.version       = mk_read_u16_le(data + 4u);
    env.flags         = mk_read_u16_le(data + 6u);
    env.header_bytes  = mk_read_u32_le(data + 8u);
    env.payload_bytes = mk_read_u32_le(data + 12u);
    env.n_pos         = mk_read_u32_le(data + 16u);
    env.tmax          = mk_read_u32_le(data + 20u);
    st = mk_hybrid_resolve_quant(env.version, env.flags, &env.recurrent_quant);
    if (st != MK_OK) {
        return st;
    }
    if ((size_t)env.header_bytes < MK_HYBRID_ENVELOPE_BYTES || (size_t)env.header_bytes > len) {
        return MK_ERR_TRUNCATED;
    }
    if (env.n_pos == 0u || env.tmax == 0u || env.n_pos > env.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = len - (size_t)env.header_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    st = mk_mhsp_geometry_unbounded(&h, env.n_pos,
                                    &kv_bytes_u64, &kv_fp32_pair_bytes, &ring_el,
                                    &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_u64((uint64_t)h.n_layers, (uint64_t)h.has_mtp, &expected_rows_u64) ||
        expected_rows_u64 > (uint64_t)(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        return MK_ERR_TRUNCATED;
    }
    expected_rows = (size_t)expected_rows_u64;
    rows = (mk_mhsp_layer_row_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        const uint8_t *rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows, expected_rows);
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    if (!mk_mul_u64(ple_el, 4u, &tmp) ||
        !mk_add_u64(expanded_total, tmp, &expanded_total) ||
        !mk_mul_u64((uint64_t)env.n_pos, 4u, &tmp) ||
        !mk_add_u64(expanded_total, tmp, &expanded_total) ||
        !mk_mul_u64(nextn_el, 4u, &tmp) ||
        !mk_add_u64(expanded_total, tmp, &expanded_total)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            if (!mk_add_u64(expanded_total, kv_fp32_pair_bytes, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t pool_b = 0u;
            if (!mk_mul_u64(ring_el, 4u, &tmp) ||
                !mk_add_u64(expanded_total, tmp, &expanded_total) ||
                !mk_mul_u64((uint64_t)rows[i].n_pool, (uint64_t)h.idx_hd, &pool_b) ||
                !mk_mul_u64(pool_b, 4u, &pool_b) ||
                !mk_add_u64(expanded_total, pool_b, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            if (!mk_mul_u64(conv_el, 4u, &tmp) ||
                !mk_add_u64(expanded_total, tmp, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (!mk_mul_u64(state_el, 4u, &tmp) ||
                !mk_add_u64(expanded_total, tmp, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
    }
    free(rows);
    *out_required_decoded = expanded_total;
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_decode_with_limits(
    const uint8_t *data,
    size_t len,
    size_t max_blob_bytes,
    size_t max_decoded_bytes,
    mk_mhsp_page_t *out,
    uint64_t *out_required_decoded) {
    mk_hybrid_envelope_t env;
    mk_mhsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    uint64_t kv_bytes_u64 = 0u, ring_el_u64 = 0u, conv_el_u64 = 0u, state_el_u64 = 0u;
    uint64_t ple_el_u64 = 0u, nextn_el_u64 = 0u;
    size_t kv_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t kv_fp32_pair_bytes = 0u;
    uint64_t expected_rows_u64 = 0u;
    size_t expected_rows = 0u, pos = 0u, i;
    mk_mhsp_layer_row_t *rows = NULL;
    uint64_t ple_bytes_u64 = 0u, tok_hist_bytes_u64 = 0u, nextn_bytes_u64 = 0u;
    uint64_t expected_body_u64 = 0u;
    uint64_t expanded_total = 0u, tmp = 0u;
    uint64_t f3[3];
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (out_required_decoded != NULL) {
        *out_required_decoded = 0u;
    }
    if (data == NULL || out == NULL ||
        max_blob_bytes == 0u || max_blob_bytes > MK_HARD_MAX_PAGE_BYTES ||
        max_decoded_bytes == 0u || max_decoded_bytes > MK_HARD_MAX_DECODED_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode_bounded(data, len, max_blob_bytes, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    st = mk_mhsp_geometry_unbounded(&h, env.n_pos,
                                    &kv_bytes_u64, &kv_fp32_pair_bytes, &ring_el_u64,
                                    &conv_el_u64, &state_el_u64, &ple_el_u64, &nextn_el_u64);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_u64((uint64_t)h.n_layers, (uint64_t)h.has_mtp, &expected_rows_u64) ||
        expected_rows_u64 > (uint64_t)(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        return MK_ERR_TRUNCATED;
    }
    expected_rows = (size_t)expected_rows_u64;

    rows = (mk_mhsp_layer_row_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        const uint8_t *rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows, expected_rows);
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    if (!mk_mul_u64(ple_el_u64, 4u, &ple_bytes_u64) ||
        !mk_mul_u64((uint64_t)env.n_pos, 4u, &tok_hist_bytes_u64) ||
        !mk_mul_u64(nextn_el_u64, 4u, &nextn_bytes_u64) ||
        !mk_add_u64(expanded_total, ple_bytes_u64, &expanded_total) ||
        !mk_add_u64(expanded_total, tok_hist_bytes_u64, &expanded_total) ||
        !mk_add_u64(expanded_total, nextn_bytes_u64, &expanded_total)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }

    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            uint64_t kv_pair_u64 = 0u;
            if (!mk_mul_u64(2u, kv_bytes_u64, &kv_pair_u64) ||
                !mk_add_u64(expected_body_u64, kv_pair_u64, &expected_body_u64) ||
                !mk_add_u64(expanded_total, kv_fp32_pair_bytes, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t ring_b = 0u, pooled_b = 0u;
            if (!mk_mul_u64(ring_el_u64, 4u, &ring_b) ||
                !mk_mul_u64((uint64_t)rows[i].n_pool, (uint64_t)h.idx_hd, &pooled_b) ||
                !mk_mul_u64(pooled_b, 4u, &pooled_b) ||
                !mk_add_u64(expected_body_u64, ring_b, &expected_body_u64) ||
                !mk_add_u64(expected_body_u64, pooled_b, &expected_body_u64) ||
                !mk_add_u64(expanded_total, ring_b, &expanded_total) ||
                !mk_add_u64(expanded_total, pooled_b, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            uint64_t conv_b = 0u;
            if (!mk_mul_u64(conv_el_u64, 4u, &conv_b) ||
                !mk_add_u64(expected_body_u64, conv_b, &expected_body_u64) ||
                !mk_add_u64(expanded_total, conv_b, &expanded_total)) {
                free(rows);
                return MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            uint64_t wire_sb = 0u;
            st = mk_hybrid_recurrent_encoded_len_u64(state_el_u64, env.recurrent_quant, &wire_sb);
            if (st != MK_OK ||
                !mk_add_u64(expected_body_u64, wire_sb, &expected_body_u64) ||
                !mk_mul_u64(state_el_u64, 4u, &tmp) ||
                !mk_add_u64(expanded_total, tmp, &expanded_total)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
    }
    if (!mk_add_u64(expected_body_u64, ple_bytes_u64, &expected_body_u64) ||
        !mk_add_u64(expected_body_u64, tok_hist_bytes_u64, &expected_body_u64) ||
        !mk_add_u64(expected_body_u64, nextn_bytes_u64, &expected_body_u64)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    if (out_required_decoded != NULL) {
        *out_required_decoded = expanded_total;
    }
    if (expected_body_u64 != (uint64_t)(payload_len - pos)) {
        free(rows);
        return (expected_body_u64 > (uint64_t)(payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (expanded_total > (uint64_t)max_decoded_bytes) {
        free(rows);
        return MK_ERR_SIZE_LIMIT;
    }
    if (kv_bytes_u64 > (uint64_t)max_blob_bytes ||
        ring_el_u64 > (uint64_t)(max_decoded_bytes / 4u) ||
        conv_el_u64 > (uint64_t)(max_decoded_bytes / 4u) ||
        state_el_u64 > (uint64_t)(max_decoded_bytes / 4u) ||
        ple_el_u64 > (uint64_t)(max_decoded_bytes / 4u) ||
        nextn_el_u64 > (uint64_t)(max_decoded_bytes / 4u)) {
        free(rows);
        return MK_ERR_SIZE_LIMIT;
    }
    kv_bytes = (size_t)kv_bytes_u64;
    ring_el = (size_t)ring_el_u64;
    conv_el = (size_t)conv_el_u64;
    state_el = (size_t)state_el_u64;
    ple_el = (size_t)ple_el_u64;
    nextn_el = (size_t)nextn_el_u64;

    out->envelope = env;
    out->header = h;
    out->n_layer_rows = expected_rows;
    out->layers = (mk_mhsp_layer_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                            sizeof(mk_mhsp_layer_t));
    if (out->layers == NULL) {
        free(rows);
        memset(out, 0, sizeof(*out));
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        out->layers[i].row = rows[i];
    }
    free(rows);

    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            uint8_t *kb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            uint8_t *vb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            if (kb == NULL || vb == NULL) {
                free(kb);
                free(vb);
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            memcpy(kb, payload + pos, kv_bytes);
            pos += kv_bytes;
            memcpy(vb, payload + pos, kv_bytes);
            pos += kv_bytes;
            out->layers[i].k_bytes = kb;
            out->layers[i].v_bytes = vb;
            out->layers[i].kv_bytes_len = kv_bytes;

            st = mk_hybrid_kv_validate_finite_bounded(kb, kv_bytes, h.kv_type,
                                                      env.n_pos, h.n_kv_heads, h.head_dim,
                                                      max_blob_bytes);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite_bounded(vb, kv_bytes, h.kv_type,
                                                          env.n_pos, h.n_kv_heads, h.head_dim,
                                                          max_blob_bytes);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
        }
    }

    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_el = 0u;
            f3[0] = (uint64_t)out->layers[i].row.n_pool;
            f3[1] = (uint64_t)h.idx_hd;
            st = mk_checked_byte_len(f3, 2u, max_decoded_bytes / 4u, &pooled_el);
            if (st == MK_OK) {
                st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, ring_el,
                                               max_decoded_bytes,
                                               &out->layers[i].indexer_ring);
            }
            if (st == MK_OK) {
                out->layers[i].indexer_ring_len = ring_el;
                st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, pooled_el,
                                               max_decoded_bytes,
                                               &out->layers[i].indexer_pooled_keys);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].indexer_pooled_len = pooled_el;
        }
    }

    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = out->layers[i].row.presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, conv_el,
                                           max_decoded_bytes,
                                           &out->layers[i].gdn_conv_state);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].gdn_conv_len = conv_el;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u;
            float *s_f32;
            st = mk_hybrid_recurrent_encoded_len_bounded(state_el, env.recurrent_quant,
                                                         max_blob_bytes, &wire_sb);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            s_f32 = (float *)malloc((state_el > 0u ? state_el : 1u) * sizeof(float));
            if (s_f32 == NULL) {
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            st = mk_hybrid_recurrent_decode_bounded(payload + pos, wire_sb, state_el,
                                                    env.recurrent_quant, max_blob_bytes, s_f32);
            if (st != MK_OK) {
                free(s_f32);
                mk_mhsp_page_free(out);
                return st;
            }
            pos += wire_sb;
            out->layers[i].gdn_state = s_f32;
            out->layers[i].gdn_state_len = state_el;
        }
    }

    st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, ple_el,
                                   max_decoded_bytes, &out->ple_conv);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->ple_conv_len = ple_el;

    out->tok_hist = (int32_t *)malloc((size_t)env.n_pos * sizeof(int32_t));
    if (out->tok_hist == NULL) {
        mk_mhsp_page_free(out);
        return MK_ERR_ALLOC;
    }
    out->tok_hist_len = (size_t)env.n_pos;
    {
        uint8_t tok_sha[MK_SHA256_BYTES];
        const uint8_t *tok_wire = payload + pos;
        for (i = 0u; i < (size_t)env.n_pos; ++i) {
            int32_t tok = mk_read_i32_le(payload + pos);
            pos += 4u;
            if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)h.vocab) {
                mk_mhsp_page_free(out);
                return MK_ERR_BAD_HEADER;
            }
            out->tok_hist[i] = tok;
        }
        mk_sha256(tok_wire, (size_t)env.n_pos * 4u, tok_sha);
        if (!mk_ct_eq(tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
            mk_mhsp_page_free(out);
            return MK_ERR_DIGEST_MISMATCH;
        }
    }

    st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, nextn_el,
                                   max_decoded_bytes, &out->last_h_nextn);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->last_h_nextn_len = nextn_el;

    if (pos != payload_len) {
        mk_mhsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

static mk_status_t mk_chsp_geometry_unbounded(
    const mk_chsp_header_t *h, uint32_t n_pos,
    uint64_t *out_conv_el, uint64_t *out_ssm_el,
    uint64_t *out_attn_tensor_bytes, uint64_t *out_attn_fp32_pair_bytes) {
    uint64_t groups = 0u, conv_dim = 0u;
    uint64_t attn_el = 0u, attn_pair = 0u, tmp = 0u;
    mk_status_t st;

    if (h->last_hidden_valid != 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->ssm_conv_kernel == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_mamba > 65536u || h->n_attn > 65536u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->rope_dim != 0u && ((h->rope_dim % 2u) != 0u || h->rope_dim > h->head_dim)) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_mamba > 0u) {
        uint64_t expected_inner = 0u;
        if (h->ssm_n_heads == 0u || h->ssm_head_dim == 0u || h->ssm_state_size == 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mk_mul_u64((uint64_t)h->ssm_n_heads, (uint64_t)h->ssm_head_dim, &expected_inner) ||
            expected_inner != (uint64_t)h->ssm_inner_size) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes_u64(h->kv_type, n_pos, h->n_kv_heads, h->head_dim,
                                       out_attn_tensor_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_mul_u64((uint64_t)n_pos, (uint64_t)h->n_kv_heads, &attn_el) ||
        !mk_mul_u64(attn_el, (uint64_t)h->head_dim, &attn_el) ||
        !mk_mul_u64(attn_el, 8u, &attn_pair)) {
        return MK_ERR_OVERFLOW;
    }
    *out_attn_fp32_pair_bytes = attn_pair;

    if (!mk_mul_u64((uint64_t)h->ssm_n_groups, (uint64_t)h->ssm_state_size, &groups) ||
        !mk_mul_u64(groups, 2u, &groups) ||
        !mk_add_u64((uint64_t)h->ssm_inner_size, groups, &conv_dim)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)(h->ssm_conv_kernel - 1u), conv_dim, out_conv_el)) {
        return MK_ERR_OVERFLOW;
    }
    if (!mk_mul_u64((uint64_t)h->ssm_n_heads, (uint64_t)h->ssm_head_dim, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)h->ssm_state_size, out_ssm_el)) {
        return MK_ERR_OVERFLOW;
    }
    return MK_OK;
}

MK_API mk_status_t mk_chsp_inspect_decoded_bytes(
    const uint8_t *data, size_t len, uint64_t *out_required_decoded) {
    mk_hybrid_envelope_t env;
    mk_chsp_header_t h;
    const uint8_t *fh;
    size_t fh_len, need_fh;
    uint64_t conv_el = 0u, ssm_el = 0u, attn_bytes_u64 = 0u;
    uint64_t attn_fp32_pair_bytes = 0u;
    uint64_t mamba_el = 0u, mamba_layer_b = 0u, total_mamba_b = 0u, total_attn_b = 0u;
    uint64_t last_hidden_b = 0u, exp_total = 0u;
    mk_status_t st;

    if (out_required_decoded != NULL) {
        *out_required_decoded = 0u;
    }
    if (data == NULL || out_required_decoded == NULL || len < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    memset(&env, 0, sizeof(env));
    memcpy(env.magic, data, 4u);
    env.version       = mk_read_u16_le(data + 4u);
    env.flags         = mk_read_u16_le(data + 6u);
    env.header_bytes  = mk_read_u32_le(data + 8u);
    env.payload_bytes = mk_read_u32_le(data + 12u);
    env.n_pos         = mk_read_u32_le(data + 16u);
    env.tmax          = mk_read_u32_le(data + 20u);
    st = mk_hybrid_resolve_quant(env.version, env.flags, &env.recurrent_quant);
    if (st != MK_OK) {
        return st;
    }
    if ((size_t)env.header_bytes < MK_HYBRID_ENVELOPE_BYTES || (size_t)env.header_bytes > len) {
        return MK_ERR_TRUNCATED;
    }
    if (env.n_pos == 0u || env.tmax == 0u || env.n_pos > env.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    memset(&h, 0, sizeof(h));
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    need_fh = MK_CHSP_FIXED_HEADER_BYTES + (size_t)h.position_contract_len + (size_t)h.layer_pattern_len;
    if (need_fh != fh_len) {
        return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) {
        return st;
    }
    st = mk_chsp_geometry_unbounded(&h, env.n_pos,
                                    &conv_el, &ssm_el, &attn_bytes_u64, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_u64(conv_el, ssm_el, &mamba_el) ||
        !mk_mul_u64(mamba_el, 4u, &mamba_layer_b) ||
        !mk_mul_u64((uint64_t)h.n_mamba, mamba_layer_b, &total_mamba_b) ||
        !mk_mul_u64((uint64_t)h.n_attn, attn_fp32_pair_bytes, &total_attn_b) ||
        !mk_mul_u64((uint64_t)h.hidden, 4u, &last_hidden_b) ||
        !mk_add_u64(total_mamba_b, total_attn_b, &exp_total) ||
        !mk_add_u64(exp_total, last_hidden_b, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    *out_required_decoded = exp_total;
    return MK_OK;
}

MK_API mk_status_t mk_chsp_decode_with_limits(
    const uint8_t *data,
    size_t len,
    size_t max_blob_bytes,
    size_t max_decoded_bytes,
    mk_chsp_page_t *out,
    uint64_t *out_required_decoded) {
    mk_hybrid_envelope_t env;
    mk_chsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    uint64_t conv_el_u64 = 0u, ssm_el_u64 = 0u, attn_bytes_u64 = 0u;
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u, ssm_bytes = 0u;
    uint64_t attn_fp32_pair_bytes = 0u;
    uint64_t conv_bytes_u64 = 0u, ssm_bytes_u64 = 0u, mamba_layer_b_u64 = 0u;
    uint64_t total_mamba_u64 = 0u, total_attn_u64 = 0u, last_hidden_b_u64 = 0u, exp_payload_u64 = 0u;
    uint64_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u;
    uint64_t exp_total_attn = 0u, exp_total = 0u, tmp = 0u;
    size_t pos = 0u, i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (out_required_decoded != NULL) {
        *out_required_decoded = 0u;
    }
    if (data == NULL || out == NULL ||
        max_blob_bytes == 0u || max_blob_bytes > MK_HARD_MAX_PAGE_BYTES ||
        max_decoded_bytes == 0u || max_decoded_bytes > MK_HARD_MAX_DECODED_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode_bounded(data, len, max_blob_bytes, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    {
        size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                         (size_t)h.position_contract_len +
                         (size_t)h.layer_pattern_len;
        if (need_fh != fh_len) {
            return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
        }
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) {
        return st;
    }
    st = mk_chsp_geometry_unbounded(&h, env.n_pos,
                                    &conv_el_u64, &ssm_el_u64, &attn_bytes_u64, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }

    if (!mk_mul_u64(conv_el_u64, 4u, &conv_bytes_u64) ||
        !mk_mul_u64((uint64_t)h.hidden, 4u, &last_hidden_b_u64)) {
        return MK_ERR_OVERFLOW;
    }
    st = mk_hybrid_recurrent_encoded_len_u64(ssm_el_u64, env.recurrent_quant, &ssm_bytes_u64);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_u64(conv_bytes_u64, ssm_bytes_u64, &mamba_layer_b_u64) ||
        !mk_mul_u64((uint64_t)h.n_mamba, mamba_layer_b_u64, &total_mamba_u64) ||
        !mk_mul_u64((uint64_t)h.n_attn, 2u, &tmp) ||
        !mk_mul_u64(tmp, attn_bytes_u64, &total_attn_u64) ||
        !mk_add_u64(total_mamba_u64, total_attn_u64, &exp_payload_u64) ||
        !mk_add_u64(exp_payload_u64, last_hidden_b_u64, &exp_payload_u64)) {
        return MK_ERR_OVERFLOW;
    }

    if (!mk_add_u64(conv_el_u64, ssm_el_u64, &exp_mamba_el) ||
        !mk_mul_u64(exp_mamba_el, 4u, &exp_mamba_layer) ||
        !mk_mul_u64((uint64_t)h.n_mamba, exp_mamba_layer, &exp_total_mamba) ||
        !mk_mul_u64((uint64_t)h.n_attn, attn_fp32_pair_bytes, &exp_total_attn) ||
        !mk_add_u64(exp_total_mamba, exp_total_attn, &exp_total) ||
        !mk_add_u64(exp_total, last_hidden_b_u64, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (out_required_decoded != NULL) {
        *out_required_decoded = exp_total;
    }
    if (exp_payload_u64 != (uint64_t)payload_len) {
        return (exp_payload_u64 > (uint64_t)payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (exp_total > (uint64_t)max_decoded_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (conv_el_u64 > (uint64_t)(max_decoded_bytes / 4u) ||
        ssm_el_u64 > (uint64_t)(max_decoded_bytes / 4u) ||
        attn_bytes_u64 > (uint64_t)max_blob_bytes ||
        ssm_bytes_u64 > (uint64_t)max_blob_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    conv_el = (size_t)conv_el_u64;
    ssm_el = (size_t)ssm_el_u64;
    attn_bytes = (size_t)attn_bytes_u64;
    ssm_bytes = (size_t)ssm_bytes_u64;

    out->envelope = env;
    out->header = h;
    if (h.position_contract_len > 0u) {
        out->header.position_contract = (uint8_t *)malloc((size_t)h.position_contract_len + 1u);
        if (out->header.position_contract == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.position_contract, fh + MK_CHSP_FIXED_HEADER_BYTES,
               h.position_contract_len);
        out->header.position_contract[h.position_contract_len] = 0u;
    }
    if (h.layer_pattern_len > 0u) {
        out->header.layer_pattern = (uint8_t *)malloc((size_t)h.layer_pattern_len + 1u);
        if (out->header.layer_pattern == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.layer_pattern,
               fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len,
               h.layer_pattern_len);
        out->header.layer_pattern[h.layer_pattern_len] = 0u;
    }

    out->n_mamba_layers = (size_t)h.n_mamba;
    out->mamba_layers = (mk_chsp_mamba_layer_t *)calloc(
        out->n_mamba_layers > 0u ? out->n_mamba_layers : 1u, sizeof(mk_chsp_mamba_layer_t));
    out->n_attn_layers = (size_t)h.n_attn;
    out->attn_layers = (mk_chsp_attn_layer_t *)calloc(
        out->n_attn_layers > 0u ? out->n_attn_layers : 1u, sizeof(mk_chsp_attn_layer_t));
    if (out->mamba_layers == NULL || out->attn_layers == NULL) {
        mk_chsp_page_free(out);
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < out->n_mamba_layers; ++i) {
        float *ssm_f32;
        st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, conv_el,
                                       max_decoded_bytes,
                                       &out->mamba_layers[i].conv_state);
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
        out->mamba_layers[i].conv_len = conv_el;

        ssm_f32 = (float *)malloc((ssm_el > 0u ? ssm_el : 1u) * sizeof(float));
        if (ssm_f32 == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        st = mk_hybrid_recurrent_decode_bounded(payload + pos, ssm_bytes, ssm_el,
                                                env.recurrent_quant, max_blob_bytes, ssm_f32);
        if (st != MK_OK) {
            free(ssm_f32);
            mk_chsp_page_free(out);
            return st;
        }
        pos += ssm_bytes;
        out->mamba_layers[i].ssm_state = ssm_f32;
        out->mamba_layers[i].ssm_len = ssm_el;
    }

    for (i = 0u; i < out->n_attn_layers; ++i) {
        uint8_t *kb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        uint8_t *vb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        if (kb == NULL || vb == NULL) {
            free(kb);
            free(vb);
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(kb, payload + pos, attn_bytes);
        pos += attn_bytes;
        memcpy(vb, payload + pos, attn_bytes);
        pos += attn_bytes;
        out->attn_layers[i].k_bytes = kb;
        out->attn_layers[i].v_bytes = vb;
        out->attn_layers[i].kv_bytes_len = attn_bytes;

        st = mk_hybrid_kv_validate_finite_bounded(kb, attn_bytes, h.kv_type,
                                                  env.n_pos, h.n_kv_heads, h.head_dim,
                                                  max_blob_bytes);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite_bounded(vb, attn_bytes, h.kv_type,
                                                      env.n_pos, h.n_kv_heads, h.head_dim,
                                                      max_blob_bytes);
        }
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
    }

    st = mk_read_f32_alloc_bounded(payload, payload_len, &pos, (size_t)h.hidden,
                                   max_decoded_bytes, &out->last_hidden);
    if (st != MK_OK) {
        mk_chsp_page_free(out);
        return st;
    }
    out->last_hidden_len = (size_t)h.hidden;

    if (pos != payload_len) {
        mk_chsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}
