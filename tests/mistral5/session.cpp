/* Host-only store tests. No model or visible GPU needed.
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz \
       -Ithird_party tests/mistral5/session.cpp -x none \
       $(find build/bin/obj -name '*.o' ! -name 'm5_model*.o') -lrocblas -o build/m5_session     (after make lib)
   Add -DQZ_XGRAMMAR when linking objects from an XGRAMMAR=1 build.
   ROCR_VISIBLE_DEVICES="" build/m5_session
*/
#include "arch/mistral5/m5_model.cpp"

int main() {
    using namespace m5;
    for (bool draft : {false, true}) {
        // Each layer contributes one K, V and index slice, including
        // blk.40. The gathered host page has no holes or overlap.
        engine_card k;
        const size_t width = 2*KV_PAGE*HD + PAGE*IDX_DIM;
        std::vector<__half> page((MQA_LAYERS+draft)*width);
        for (int i = 0; i < MQA_LAYERS+draft; ++i) {
            auto * base = page.data()+i*width;
            auto & kv = k.layers[i == MQA_LAYERS ? NL : i].cache;
            kv.key = reinterpret_cast<__half (*)[HD]>(base);
            kv.value = reinterpret_cast<__half (*)[HD]>(base+KV_PAGE*HD);
            kv.index = reinterpret_cast<__half (*)[IDX_DIM]>(base+2*KV_PAGE*HD);
        }
        size_t end = 0;
        page_slices(k, [&](char * base, size_t off, size_t bytes) {
            if (base != reinterpret_cast<char *>(page.data())+off || off != end)
                throw std::logic_error("host page slice mismatch");
            end += bytes;
        });
        if (end != (size_t(MQA_LAYERS+draft)*2*(2*HD/KV_NC+IDX_DIM)*PAGE)) return 1;
    }

    // Every live page is shared by a parked entry. Use a synthetic page
    // bigger than the host budget to force eviction without GPU DMA.
    // Core reports a failed allocation, but the page is now private.
    context c;
    auto & q = c.seq;
    q.h.bind = [](const std::vector<int> &) {};
    q.h.kv_page_bytes = [](int) { return size_t(20) << 30; };
    q.h.blob_bytes = [](int) { return size_t(0); };
    q.init_pool(2, 2);
    if (!q.ensure(0, 125)) return 1;
    q.commit();
    auto & parked = q.entries.emplace_back();
    parked.last_use = qz_seq_store::now_s();
    parked.claim = 125;
    parked.pg1 = 1;
    parked.vpg = q.tab;
    for (int p : parked.vpg) ++q.ref[p];
    c.win.init(126, 2, 0, 128);
    bool mapped = false;
    const auto saved = q.tab;
    c.map_rows(mapped, 125);
    if (!mapped || !q.entries.empty() || q.ref.back() != 1 || q.tab != saved || q.dirty) return 1;
    puts("PASS trunk and draft page slices, full-pool copy-on-write recovery");
}
