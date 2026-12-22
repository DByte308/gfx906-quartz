// Mistral5 tensor parallelism. Included inside namespace m5 after m5_hparams.h.
// Quantized columns in qz_slice are 32-weight blocks, F32 columns are elements.
#pragma once

static_assert(GROUPS % QZ_NC == 0 && HQ % QZ_NC == 0 && VOCAB % QZ_NC == 0);
static_assert(INNER % (32 * QZ_NC) == 0 && LATENT % (32 * QZ_NC) == 0 &&
              FF % (32 * QZ_NC) == 0 && FF_EXP % (32 * QZ_NC) == 0);

// TP2 splits the MQA keys and values by position: rank p%2 stores row p,
// and every 64-row page holds 32 rows per card. Index keys stay whole on
// both cards. TP4 still replicates everything.
constexpr int KV_NC = QZ_NC == 2 ? 2 : 1;

static bool tp_spec(const hparams & h, const char * name, int card, qz_slice & s) {
    // Each repeat owns a separate contiguous range, e.g. one per expert or GDP update.
    auto part = [card](std::vector<int32_t> & map, int width, int repeats = 1, int base = 0) {
        const int local = width / QZ_NC;
        map.reserve(map.size() + repeats * local);
        for (int r = 0; r < repeats; ++r) {
            const int first = base + r * width + card * local;
            for (int j = 0; j < local; ++j) map.push_back(first + j);
        }
    };
    if (!strcmp(name, "output.weight")) {
        part(s.rows, VOCAB);
        return true;
    }
    if (strncmp(name, "blk.", 4)) return false;
    char * end;
    const long i = strtol(name + 4, &end, 10);
    if (*end != '.' || i < 0 || i >= NLA) return false;
    auto is = [end](const char * suffix) { return !strcmp(end + 1, suffix); };
    const layer & l = h.layers[i];
    constexpr int K = GROUPS * STATE;
    // Each card scores all query heads against the rows it owns.
    if (KV_NC > 1 && !l.recurrent() && is("attn_q.weight")) return false;
    if (is("attn_q.weight")) part(s.rows, l.recurrent() ? K : HQ * HD);
    else if (is("attn_output.weight")) part(s.cols, (l.recurrent() ? INNER : HQ * HD) / 32);
    else if (is("ffn_up.weight")) part(s.rows, l.n_ff);
    else if (is("ffn_down.weight")) part(s.cols, l.n_ff / 32);
    else if (is("ffn_up_shexp.weight")) part(s.rows, l.n_ff_exp);
    else if (is("ffn_down_shexp.weight") || is("ffn_down_exps.weight")) part(s.cols, l.n_ff_exp / 32);
    else if (is("ffn_up_exps.weight")) part(s.rows, l.n_ff_exp, NE);
    // The latent-up partial joins the shared expert partial in one fixed-card-order sum.
    else if (is("ffn_latent_up.weight")) part(s.cols, LATENT / 32);
    else if (!l.recurrent()) return false;  // MQA's KV and indexer projections are replicated
    else if (is("attn_k.weight")) part(s.rows, K, R);
    else if (is("attn_v.weight")) part(s.rows, INNER, R);
    else if (is("attn_gate.weight")) part(s.rows, INNER);
    else if (is("ssm_conv1d.weight")) {
        part(s.rows, K, 1 + R);             // Q | K0 | K1 | K2
        part(s.rows, INNER, R, (1 + R) * K); // V0 | V1 | V2
    } else if (is("ssm_alpha.weight")) part(s.rows, GROUPS);
    else if (is("ssm_beta.weight")) part(s.rows, GROUPS, R);
    else if (is("ssm_a.weight") || is("ssm_dt.bias")) part(s.cols, GROUPS);
    else if (is("ssm_norm.weight")) part(s.cols, INNER);
    else return false;
    return true;
}
