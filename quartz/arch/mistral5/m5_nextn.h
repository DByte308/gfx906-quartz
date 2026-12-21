// llama.cpp 574eca8, nemochonk.cpp build_mtp. Input at position t is
// token[t] and the *target's* output_norm[t-1], zero for the first token.
// The predictor has its own paged attention cache, with no position shift.
#pragma once

inline void copy_hidden(float * dst, const float * src) {
    ref_check(hipMemcpyAsync(dst, src, D*sizeof(float), hipMemcpyDeviceToDevice), "NextN hidden");
}

// Prompt seeding needs only the projections that feed future attention.
// Reuse the dead expert panel, preserving the trunk streams and normalized
// outputs. All keys, including those before a checkpoint, use decode order.
__global__ void nextn_inputs(q8_matrix embedding, const int * ids, const float * previous, activations * rows) {
    const int t = blockIdx.x;
    const float * h = t ? rows[t-1].xn : previous;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        const int at = ids[t]*D+j;
        rows[t].expert[j] = __half2float(embedding.scales[at/32])*float(embedding.values[at]);
        rows[t].expert[D+j] = h[j];
    }
}

inline void seed_nextn(engine_card & k, const hparams & hp, const int * ids, int start, int n,
                       bool stage = false, int mid = -1) {
    k.on();
    const auto & l = k.layers[NL];
    auto * b = k.rows;
    auto * h = k.mtp_hidden;
    ref_check(hipMemcpyAsync(k.plan.slot, ids, n*sizeof(int), hipMemcpyHostToDevice), "NextN prompt IDs");
    nextn_inputs<<<n,256>>>(k.embedding, k.plan.slot, h, b);
    ref_decode_norm<<<n,WAVE>>>(b->expert, b->expert, D, hp.rms_eps, k.nextn.enorm, LD);
    ref_decode_norm<<<n,WAVE>>>(b->expert+D, b->expert+D, D, hp.rms_eps, k.nextn.hnorm, LD);
    auto project = [&](q8_matrix w, float * dst) {
        ref_decode_q8<<<dim3(w.rows,n),WAVE>>>(w, &b->input, dst, LD);
    };
    ref_quantize<<<dim3(2*D/32,n),32>>>(b->expert, &b->input, LD, sizeof(activations));
    project(k.nextn.eh, b->routed);
    ref_decode_norm<<<n,WAVE>>>(b->routed, b->routed, D, hp.rms_eps, l.attn.norm, LD);
    ref_quantize<<<dim3(D/32,n),32>>>(b->routed, &b->input, LD, sizeof(activations));
    project(l.k, b->key);
    project(l.v, b->value);
    project(l.index_k, b->index_key);
    ref_decode_layer_norm<<<n,WAVE>>>(b->index_key, b->read, IDX_DIM, hp.ln_eps, l.k_norm, l.k_bias, LD);
    dsa_store<<<n,HD>>>(l.cache, start, b);

    // At a fused last chunk the live snapshot describes P-1. Core
    // copies it before prompt_rows promotes the separately saved P.
    if (mid >= 0) copy_hidden(h+D, mid ? b[mid-1].xn : h);
    if (stage) copy_hidden(h+2*D, b[n-1].xn);
    if (n > int(stage)) copy_hidden(h, b[n-1-int(stage)].xn);
}

// Independent single-row R1. No HC mix in blk.40. The router sees the
// pre-attention projection, while the shared expert sees the residual.
inline int ref_engine::nextn(int id, int pos, int tap) {
    if (!mtp || pos < 0 || pos >= capacity) throw std::runtime_error("invalid NextN row");
    const float eps = hp.rms_eps;
    if (tap >= 0) {
        save(tap, NL, "token_pos", std::vector<int>{id, pos});
        replicated(tap, NL, "previous", [](auto & k) { return k.mtp_hidden; }, D);
    }
    for (auto & k : card) {
        k.on();
        auto * b = k.b = k.rows;
        k.x = k.exchange;
        const auto & l = k.layers[NL];
        ref_embed<<<1,WAVE>>>(k.embedding, id, b->streams);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->streams, D, eps, k.nextn.enorm);
        ref_decode_norm<<<1,WAVE>>>(k.mtp_hidden, b->streams+D, D, eps, k.nextn.hnorm);
        k.quantize(b->streams, 2*D);
        k.decode_project(k.nextn.eh, b->streams);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->xn, D, eps, l.attn.norm);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->routed, D, eps, l.pre_exp_norm);
        k.quantize(b->xn, D);
        k.mqa(l, pos, hp.ln_eps);
        k.decode_project(l.out, k.x->part);
    }
    reduce(D);
    if (tap >= 0) mixer_taps(tap, NL, pos);
    for (auto & k : card) {
        k.on();
        auto * b = k.b;
        ref_sum<<<1,WAVE>>>(b->streams, k.x->update, b->streams, D);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->xn, D, eps, k.layers[NL].ffn.norm);
        k.experts(NL, hp);
    }
    reduce(LATENT);
    if (tap >= 0) router_taps(tap, NL);
    for (int c = 0; c < QZ_NC; ++c) {
        card[c].on();
        card[c].finish_moe(NL, c, eps);
    }
    reduce(D);
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = card[c];
        k.on();
        auto * b = k.b;
        ref_sum<<<1,WAVE>>>(b->streams, k.x->update, b->streams, D);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->xn, D, eps, k.nextn.head_norm);
        k.quantize(b->xn, D);
        k.decode_project(k.head, k.logits);
        ref_argmax<<<1,WAVE>>>(k.logits, c*LOCAL_VOCAB, &k.winner->local);
    }
    return merge_head(tap);
}
