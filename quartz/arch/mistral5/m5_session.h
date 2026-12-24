// Session storage for the TP engine. Included inside namespace m5.
// Streams are the cards' default streams, as in prefill and R1.
#pragma once

inline context::~context() {
    for (auto & k : e.card)
        if (k.dev >= 0 && hipSetDevice(k.dev) == hipSuccess) (void) hipDeviceSynchronize();
    seq.close();
    for (auto & sn : prefix.slots)
        for (int c = 0; c < QZ_NC; ++c)
            for (void * p : sn.host[c]) if (p) (void) hipHostFree(p);
}

// A host page is the concatenation of all the loaded layers' K, V and
// index slices. Device planes stay layer-major, including the separate
// draft index allocation. COW and both DMA directions walk the same list.
template<class F> inline void page_slices(engine_card & k, F visit) {
    size_t off = 0;
    auto add = [&](auto p, int rows) {
        const size_t bytes = rows*sizeof(*p);
        visit(reinterpret_cast<char *>(p), off, bytes);
        off += bytes;
    };
    for (auto & l : k.layers) if (l.cache.key) {
        add(l.cache.key, KV_PAGE);
        add(l.cache.value, KV_PAGE);
        add(l.cache.index, PAGE);
    }
}

inline void context::store_init() {
    if (!e.tap_dir.empty() || !qz_env_int("QZ_M5_PREFIX", 1)) return;
    // HC streams start afresh at each embedding. GDP history includes
    // every convolved row. Its recurrent plane stops at the last complete
    // WY group, so an unaligned cut also needs the prepared remainder.
    std::vector<qz_blob> blobs(mtp_hidden + int(e.mtp));
    hipStream_t streams[QZ_NC]{};
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        auto add = [&](int index, auto ptr, auto stage, int count) {
            blobs[index].live[c] = ptr;
            blobs[index].stage[c] = stage;
            blobs[index].bytes = count*sizeof(*ptr);
        };
        add(gdp_state, k.state, k.mid_state, GDP_LAYERS);
        add(conv_history, k.history, k.mid_history, GDP_LAYERS);
        add(wy_pending, k.tails, k.mid_tails, GDP_LAYERS);
        add(wy_count, k.carry, k.mid_carry, 1);
        if (e.mtp) add(mtp_hidden, k.mtp_hidden, k.mtp_hidden+D, D);
    }
    prefix.init(blobs, 6, streams, QZ_NC);
    size_t fixed = 0;
    for (const auto & b : blobs) fixed += b.bytes;
    const size_t pb = PAGE*position_bytes(e.mtp);
    qz_seq_store::hooks h;
    h.kv_page_bytes = [pb](int) { return pb; };
    h.kv_buffers = [](int) { return 1; };
    h.kv_copy = [this,pb](int c, const int * phys, int np, void * host, int dir, hipStream_t st) {
        auto & k = e.card[c];
        k.on();
        for (int j = 0; j < np;) {
            const int p = phys[j];
            int n = 1;
            while (j+n < np && phys[j+n] == p+n) ++n;
            page_slices(k, [&](char * base, size_t off, size_t bytes) {
                char * dev = base + p*bytes;
                char * cpu = static_cast<char *>(host) + j*pb + off;
                if (dir == qz_seq_store::D2H)
                    ref_check(hipMemcpy2DAsync(cpu, pb, dev, bytes, bytes, n, hipMemcpyDeviceToHost, st), "page out");
                else
                    ref_check(hipMemcpy2DAsync(dev, bytes, cpu, pb, bytes, n, hipMemcpyHostToDevice, st), "page in");
            });
            j += n;
        }
    };
    h.page_dup = [this](int c, int src, int dst, hipStream_t st) {
        auto & k = e.card[c];
        k.on();
        page_slices(k, [&](char * base, size_t, size_t bytes) {
            ref_check(hipMemcpyAsync(base + dst*bytes, base + src*bytes, bytes, hipMemcpyDeviceToDevice, st),
                      "copy private KV page");
        });
        // A null stream denotes this device's queue only.
        ref_check(hipStreamSynchronize(st), "finish private KV page");
    };
    h.bind = [this](const std::vector<int> & tab) {
        // One authoritative map. Check the actual device copies, including
        // -1 holes, before any card uses a new generation of the table.
        std::vector<int> check(tab.size());
        for (auto & k : e.card) {
            k.bind_pages(tab);
            ref_check(hipMemcpy(check.data(), k.pages, tab.size()*sizeof(int), hipMemcpyDeviceToHost), "check KV map");
            if (check != tab) throw std::runtime_error("KV page table mismatch");
        }
    };
    h.blob_bytes = [fixed](int) { return fixed; };
    h.blob_copy = [this](int c, void * host, int dir, hipStream_t st) {
        e.card[c].on();
        char * dst = static_cast<char *>(host);
        for (const auto & b : prefix.blobs) {
            if (dir == qz_seq_store::D2H)
                ref_check(hipMemcpyAsync(dst, b.live[c], b.bytes, hipMemcpyDeviceToHost, st), "save GDP");
            else
                ref_check(hipMemcpyAsync(b.live[c], dst, b.bytes, hipMemcpyHostToDevice, st), "load GDP");
            dst += b.bytes;
        }
    };
    h.invalidate_drafter = [](int) {};
    swap_hk.boundary = e.message_start;
    swap_hk.images = true;     // keyed by content, and every slice places its rows again
    swap_hk.min_host_rows = 1; // a yielded decode needs its own row, even for a short suffix
    swap_hk.restore_blob = [this](int c, const char * src, int, qz_pcache::slot & sn) {
        for (size_t j = 0; j < prefix.blobs.size(); ++j) {
            const size_t bytes = prefix.blobs[j].bytes;
            memcpy(sn.host[c][j], src, bytes);
            src += bytes;
        }
    };
    if (!seq.init(h, QZ_NC, streams)) {
        fprintf(stderr, "mistral5: sequence store off (no host staging or QZ_KV_STORE=0)\n");
        return;
    }
    if (qz_env_int("QZ_KV_POOL", 1)) {
        const int n = page_count(max_ctx());
        seq.init_pool(std::clamp(qz_env_int("QZ_KV_POOL_PAGES", n), 1, n), n);
        seq.live_keys = &prefix.keys;
        fprintf(stderr, "mistral5: VRAM KV page pool on: %d pages (%d rows)\n", seq.npg, seq.npg * PAGE);
    }
}

inline void context::set_carry(int rows) {
    for (auto & k : e.card) {
        k.on();
        ref_check(hipMemsetAsync(k.carry, rows, 1), "set GDP carry");
    }
}

inline void context::map_rows(bool & mapped, int a) {
    if (mapped) return;
    seq.release_live(page_count(a));
    if (win.map(seq, mapped, a)) return;

    // With the whole pool live, trying to duplicate the final partial
    // page can page out its last other holder without freeing a page.
    // That page is now private. Let ensure recheck it and commit the map.
    const int p = seq.tab.at(a/PAGE);
    if (p < 0 || seq.ref[p] != 1 || !win.map(seq, mapped, a))
        throw std::runtime_error("out of KV pages");
}

inline int context::prompt_rows(const int32_t * prompt, const std::vector<uint64_t> & keys, int n, int max_new,
                                qz_stats & st, sampling * draws) {
    if (prefix.slots.empty()) return prefill(e, prompt, n, aborted, st, draws);
    const int chunk = e.chunk_limit;
    if (!req_slice) res.y_prev = -1;
    win.init(n, max_new, 0, max_ctx());
    qz_seq_begin(seq, prefix, swap_hk, res, keys, req_id);
    // Discard the superseded suffix before a host load can need the
    // entire pool. Keep the page straddling the divergence for COW.
    const int common = qz_seq_store::lcp(prefix.keys, keys);
    seq.live_rows = common;
    seq.release_live(page_count(common));
    qz_seq_enter(seq, prefix, swap_hk, keys, n, owner_req);
    auto * pre = prefix.match(keys, n);
    st.n_cached = pre ? pre->pos : 0;
    bool mapped = false, staged = false;
    int carry = 0, next = -1;
    auto interrupted = [&] { return aborted || yield_flag.load(); };
    auto run = [&](int a, int b, bool last, bool stage, int mid) {
        map_rows(mapped, a);
        // A decode-end claim is the emitted token that was never fed.
        // Recompute it with the sequential cycle, including when a new
        // user message follows it. The next WY group starts after it.
        if (carry == decode_claim) {
            next = decode_one(e, prompt[a], a, 0, a+1 == n ? draws : nullptr);
            ++st.prefill_cycles;
            ++a;
            if (mid >= 0) --mid;
            carry = 0;
        }
        if (b > a) {
            prefill_chunk work(e, aborted, a, b-a, last, qz_env_on("QZ_M5_GEMM_CHECK"));
            work.skip = carry;
            work.stage = stage;
            work.mid = mid;
            ++st.prefill_cycles;
            next = work.run(prompt+a, draws);
            if (mid >= 0) for (auto & k : e.card) {
                k.on();
                ref_check(hipMemsetAsync(k.mid_carry, (carry+mid)%WY, 1), "stage GDP carry");
            }
            carry = (carry+b-a-int(stage))%WY;
        }
        if (!last || stage) set_carry(carry);
    };
    qz_pcache::hooks h;
    h.reset = [&] { e.reset(); };
    h.restored = [&] {
        e.reset(true);
        prefix.settle();
        carry = *static_cast<uint8_t *>(pre->host[0][wy_count]);
        for (int c = 1; c < QZ_NC; ++c)
            if (carry != *static_cast<uint8_t *>(pre->host[c][wy_count]) || (carry >= WY && carry != decode_claim))
                throw std::runtime_error("invalid GDP carry");
    };
    h.aborted = interrupted;
    h.sync = [&] { e.sync(); };
    h.prog = [&](int b, int total, double tps, double seconds) {
        qz_stamp(stderr);
        fprintf(stderr, "#%d prefill %d/%d %.0f t/s %.1f s\n", req_id, b, total, tps, seconds);
    };
    // Keep absolute chunk ends across restores. Passing [INST] as the
    // core boundary would also force a chunk end at the first message.
    // Request its position via the staged tail instead. Skip BOS [INST].
    const auto first = std::find(prompt+std::min(n,2), prompt+n, e.message_start);
    const int head = first == prompt+n ? -1 : int(first-prompt);
    int cut = head;
    if (cut <= st.n_cached) {
        // The system prefix is already covered. Prefer the newest turn.
        for (int q = n-2; q > st.n_cached && q >= 2; --q)
            if (prompt[q] == e.message_start) { cut = q; break; }
    }
    h.shrink = [&](int a, int b) { return std::min(b, (a/chunk+1)*chunk); };
    h.chunk = [&](int a, int b, int mid) {
        if (interrupted()) return -1;
        if (head <= b) prefix.head = head; // protect the slot once reached
        // Run the last row in its own chunk only on an exact hit, at
        // a full chunk cut, or in the unfused diagnostics.
        staged = b == n-1 && b-a < chunk && mode_of("QZ_M5_GDP_MODE") == prefill_mode::fast
                 && mode_of("QZ_M5_MOE_MODE") != prefill_mode::check;
        run(a, b+int(staged), staged, staged, mid);
        return 0;
    };
    try {
        const int start = prefix.prefill(prompt, n, keys, -1, chunk, n-1-cut, h);
        if (start < 0) return -1;
        st.n_cached = start;
        prefix.head = head;
        if (staged) {
            // pcache queued the P-1 copies first on these same streams.
            for (auto & k : e.card) {
                k.on();
                if (e.mtp) copy_hidden(k.mtp_hidden, k.mtp_hidden+2*D);
                ref_check(hipMemcpyAsync(k.state, k.final_state, GDP_LAYERS*sizeof(*k.state),
                                         hipMemcpyDeviceToDevice), "commit final GDP state");
                ref_check(hipMemcpyAsync(k.history, k.final_history, GDP_LAYERS*sizeof(*k.history),
                                         hipMemcpyDeviceToDevice), "commit final history");
            }
            e.sync();
        } else run(n-1, n, true, false, -1);
        seq.live_rows = n;
        return next;
    } catch (const prefill_chunk::cancelled &) {
        e.sync();
        return -1;
    }
}
