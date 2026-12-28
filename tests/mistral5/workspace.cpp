/* Host-only Mistral5 layout regression. No weights or visible GPU needed.
   hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz tests/mistral5/workspace.cpp -o build/workspace
   ROCR_VISIBLE_DEVICES="" build/workspace
*/
#include "arch/mistral5/m5_prelude.h"

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
}

// Check actual store extents independently of the layout's stage masks.
// A seven-token chunk used to let the eighth GEMM row clobber WY tails.
int main() {
    using namespace m5;
    constexpr int limit = 1 << 20;
    const size_t capacity = buffers{}.layout(limit, CHUNK, true);
    // Reserve address space only. No panel contents are needed.
    std::unique_ptr<unsigned char[]> storage(new unsigned char[capacity]);
    // Each physical plane must include the whole final page. The
    // loader places the draft index separately, but it is part of that
    // same page for COW and host transfers.
    for (bool draft : {false,true}) for (int n : {1,63,64,65,2048,2049,536576,867328}) {
        size_t planes = 0, entries = 0;
        buffers b;
        b.visit(n, draft, [&](auto & p, size_t count, const char * role, bool) {
            if (!strcmp(role, "cycle-control") && count != (draft ? 7 : 1))
                throw std::logic_error("missing MTP barriers");
            if (!strcmp(role, "kv-pages")) entries = count;
            if (strstr(role, "-f16")) planes += count*sizeof(*p);
        });
        if (entries != (n+63u)/64 || planes != entries*64*(MQA_LAYERS+draft)*2*(2*HD/KV_NC+IDX_DIM)) return 1;
    }
    engine_card k;
    k.table = {3,4,0,2};
    int logical = 0, runs = 0;
    k.runs(197, [&](int t, int p, int n) {
        if (t != logical || p != k.table.at(t/64)*64 || n != (runs == 0 ? 128 : runs == 1 ? 64 : 5))
            throw std::logic_error("incorrect paged prefix gather");
        logical += n;
        ++runs;
    });
    if (runs != 3 || logical != 197) return 1;
    int cases = 0;
    for (bool mtp : {false, true}) for (int ctx : {1, 7, INDEX_K, INDEX_K+1, 65536, limit}) {
        size_t previous = 0;
        for (int chunk = 1; chunk <= CHUNK; ++chunk) {
            buffers b;
            const size_t size = b.layout(ctx, chunk, mtp);
            if (size < previous || size > capacity) return 1;
            previous = size;
            b.arena = storage.get();
            if (b.layout(ctx, chunk, mtp) != size) return 1;

            const int n = std::min(ctx, chunk);
            const int tile = n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : 128;
            const int stores = (n + tile-1)/tile*tile;
            // Four-bucket MMQ reads Up and writes Down concurrently.
            // Its job ranges use the minimum occupancy of each bucket.
            const int slots = n*USED;
            const size_t panels = size_t(slots) * (LOCAL_EXP + (n > 256 ? LATENT : 0)) / 32 * 36;
            const int jobs = n <= 256 ? (slots + 3*NE)/4 :
                slots/49 + std::min(NE, slots/33) + std::min(NE, slots/17) + std::min(NE, slots);
            const int tile_rows = std::min(n, DSA_ROWS);
            auto end = [](auto * p, size_t count) {
                return reinterpret_cast<unsigned char *>(p) + count*sizeof(*p);
            };
            if (end(b.rows, stores) > end(b.tails, 0) ||
                end(b.exchange, stores) > end(b.exp_input, 0) ||
                end(b.cycle_rows, NL+1) > end(b.logits, 0) ||
                end(b.mx, panels) > end(b.plan.offsets, 0) ||
                end(b.plan.count, 4) > end(b.plan.jobs, 0) ||
                end(b.plan.jobs, jobs) > end(b.snapshots, 0) ||
                end(b.packed, (n+127)/128*128) > end(b.snapshots, 0) ||
                // The prediction may overlap only the diagnostic replay
                // and future verification, never a live prefill panel.
                end(b.gdp_snapshot, NS+NH) > end(b.final_state, 0) ||
                end(b.plan.jobs, n*USED/4+NE) > end(b.final_state, 0) ||
                end(b.packed, (n+127)/128*128) > end(b.final_state, 0) ||
                end(b.index_ids, INDEX_K) > end(b.final_state, 0) ||
                (b.dsa_scores && end(b.dsa_scores, std::min<int64_t>(int64_t(tile_rows)*ctx, std::max(ctx, DSA_FLOATS)))
                                    > end(b.final_state, 0)) ||
                end(b.final_state, GDP_LAYERS) > b.arena + size ||
                end(b.snapshots, n) > end(b.moe_errors, 0) ||
                end(b.moe_errors, 10) > b.arena + size ||
                bool(b.dsa_ids) != (ctx > INDEX_K) || !b.stripes ||
                (KV_NC > 1 && (end(b.index_ids, INDEX_K) > end(b.kv_part, 0) ||
                               (b.dsa_own && (end(b.dsa_scores, std::min<int64_t>(int64_t(tile_rows)*ctx, std::max(ctx, DSA_FLOATS)))
                                                  > end(b.dsa_own, 0) ||
                                              end(b.dsa_own, size_t(n)*INDEX_K) > end(b.dsa_count, 0) ||
                                              end(b.dsa_count, n) > end(b.kv_part, 0))) ||
                               end(b.kv_part, size_t(n)*kv_out::stride) > end(b.kv_inbox, 0) ||
                               // A scan may use everything up to the parts, or up to the inbox.
                               (b.dsa_scores && (end(b.dsa_scores, b.dsa_floats_part) > end(b.kv_part, 0) ||
                                                 end(b.dsa_scores, b.dsa_floats_inbox) > end(b.kv_inbox, 0) ||
                                                 b.dsa_floats_part < b.dsa_floats)) ||
                               end(b.kv_inbox, size_t(n)*(KV_NC-1)*PART) > end(b.final_state, 0))) ||
                bool(b.rollback) != mtp ||
                (mtp && (end(b.mtp_hidden, 4*D) > end(b.exchange, 0) ||
                         end(b.draft_hidden, D) > end(b.draft_logits, 0) ||
                         end(b.draft_logits, LOCAL_VOCAB) > end(b.verify_trace, 0) ||
                         end(b.verify_trace, 4*NL*HC*D) > end(b.suffix, 0) ||
                         end(b.suffix, 3) > end(b.rollback, 0) ||
                         end(b.rollback, 3*GDP_LAYERS*(NS+NH)) > b.arena + size))) {
                fprintf(stderr, "invalid workspace ctx=%d chunk=%d mtp=%d\n", ctx, chunk, int(mtp));
                return 1;
            }
            ++cases;
        }
    }
    printf("PASS %d workspace layouts\n", cases);
}
