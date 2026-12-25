// Write-only TP transport. Included by m5_engine.h inside namespace m5.
// Prefill and R1 use the producers' default streams. Each inbox
// belongs to the reader. Only persistent grids poll between virtual ranks.
#pragma once

constexpr int SMALL_SUM = 5*D;
struct alignas(128) pair_slot {
    float data[SMALL_SUM];
    unsigned ready, draft_ready;
    unsigned verify_ready[D/256]; // independent paired slices in the slot's existing padding
    unsigned draft_kv[HQ], verify_kv[2*HQ]; // one per joined query head
};
struct pair_inbox {
    pair_slot slot[2];
    ref_choice head, draft_head, second_head;
    unsigned fault;
};

constexpr size_t inbox_bytes = (QZ_NC-1)*sizeof(pair_inbox);

// Relative peer k owns slot k-1 here and receives in NC-1-k there.
__host__ __device__ constexpr int peer_k(int me, int hop) {
    return ((me ^ hop) - me + QZ_NC) % QZ_NC;
}

struct incoming {
    float * data;
    int stride;

    __device__ float sum(int rank, int t, int j, float local) const {
        static_assert(order::cpu<order::cross_card>);
        const float remote = data[t*stride+j];
        return (rank & (QZ_NC/2)) ? remote + local : local + remote;
    }
};

// P0's two alternating slots. A rank cannot send i+2 until it has
// received i+1, which is sent after the peer's last local read of i.
// A single workgroup sends before it polls. No grid residency assumption.
__global__ void pair_small(const exchange_row * src, int width, int n, unsigned ticket,
                           pair_inbox * mine, pair_inbox * peer) {
    const int j = threadIdx.x, s = ticket & 1;
    if (mine->fault) return;
    for (int p = 4*j; p < n; p += 4*blockDim.x) {
        float4 v;
        __builtin_memcpy(&v, src[p/width].part + p%width, sizeof(v));
        __builtin_memcpy(peer->slot[s].data+p, &v, sizeof(v));
    }
    __threadfence_system();
    __syncthreads();
    if (!j) {
        __hip_atomic_store(&peer->slot[s].ready, ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long start = clock64();
        while (__hip_atomic_load(&mine->slot[s].ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != ticket) {
            if (clock64()-start > 500000000ull) {
                mine->fault = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
}

// The producers write strided rows, so copy only the live columns.
// Each thread reads locally and issues aligned stores to the other inbox.
// The second hop first adds the pair in rank order, and keeps that sum in
// part for the final (possibly fused) reduction.
template<int Hop>
__global__ void pair_push(exchange_row * src, float * dst, int stride, int width, [[maybe_unused]] int rank) {
    const int t = blockIdx.x;
    for (int j = 4*threadIdx.x; j < width; j += 4*blockDim.x) {
        float4 v;
        __builtin_memcpy(&v, src[t].part+j, sizeof(v));
        if constexpr (Hop == 2) {
            float4 o;
            __builtin_memcpy(&o, src[t].update+j, sizeof(o));
            v = rank & 1 ? float4{o.x+v.x, o.y+v.y, o.z+v.z, o.w+v.w} : float4{v.x+o.x, v.y+o.y, v.z+o.z, v.w+o.w};
            __builtin_memcpy(src[t].part+j, &v, sizeof(v));
        }
        QZ_XCK(qz_xck_store(rank, peer_k(rank, Hop), Hop == 1 ? XS_PUSH : XS_HOP2));
        __builtin_memcpy(dst+t*stride+j, &v, sizeof(v));
    }
    __threadfence_system();
    QZ_XCK(qz_xck_end(rank));
}

__global__ void pair_head(const ref_choice * src, pair_inbox * peer,
                          [[maybe_unused]] int rank, [[maybe_unused]] int hop) {
    QZ_XCK(qz_xck_store(rank, peer_k(rank, hop), XS_HM_CYC));
    peer->head = *src;
    __threadfence_system();
    QZ_XCK(qz_xck_end(rank));
}

__global__ void pair_add(exchange_row * x, incoming in, int width, int rank) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        x[t].update[j] = in.sum(rank,t,j,x[t].part[j]);
}

struct pair_exchange {
    engine_card * cards = nullptr;
    pair_inbox * inbox[QZ_NC]{};
    hipEvent_t available[QZ_NC]{}, delivered[QZ_NC]{};
    unsigned ticket = 0;

    void init(engine_card * pair, int capacity) {
        if (cards) return;
        cards = pair;
        // Large pushes reuse update on the reader, or a mapped,
        // coherent extension of the mailbox on a host link (TP2 only).
        const size_t extra = qz_link == QZ_LINK_HOST ? std::min(capacity, CHUNK)*D*sizeof(float) : 0;
        for (int c = 0; c < QZ_NC; ++c) {
            cards[c].on();
            M5_HIP(qz_xalloc((void **)&inbox[c], inbox_bytes+extra, c, "tp-inbox"));
            M5_HIP(hipEventCreateWithFlags(&available[c], hipEventDisableTiming));
            M5_HIP(hipEventCreateWithFlags(&delivered[c], hipEventDisableTiming));
        }
    }

    // The engine drains all queues before it tears down any inbox.
    ~pair_exchange() {
        if (!cards) return;
        for (int c = 0; c < QZ_NC; ++c) if (hipSetDevice(cards[c].dev) == hipSuccess) {
            if (available[c]) (void)hipEventDestroy(available[c]);
            if (delivered[c]) (void)hipEventDestroy(delivered[c]);
            (void)qz_xfree(inbox[c]);
        }
    }

    pair_inbox * mine(int c, int hop) const { return inbox[c] + peer_k(c,hop)-1; }
    pair_inbox * peer(int c, int hop) const {
        return inbox[c^hop] + qz_xslot_in_peer(QZ_NC, peer_k(c,hop));
    }

    // Record all sides before any wait. A stream wait binds to the
    // current recording. Re-record only after all waits are enqueued.
    void barrier(hipEvent_t * events, int hop = 1) {
        for (int c = 0; c < QZ_NC; ++c) {
            cards[c].on();
            M5_HIP(hipEventRecord(events[c], nullptr));
        }
        for (int c = 0; c < QZ_NC; ++c) {
            cards[c].on();
            M5_HIP(hipStreamWaitEvent(nullptr, events[c^hop], 0));
        }
    }

    // Where a hop's large push lands on card c.
    incoming landing(int c, int hop = 1, int offset = 0) const {
        if (qz_link == QZ_LINK_HOST) return {(float *)(inbox[c]+1), D};
        return {cards[c].exchange[offset].update + (hop-1)*D, int(sizeof(exchange_row)/sizeof(float))};
    }

    // One hop of a large sum. The first barrier releases the previous
    // inbox generation only after its readers finish. The second
    // publishes the new one and keeps each local source live through
    // both transfers. Producers that push hop 1 themselves enter at
    // the second barrier.
    template<int Hop>
    void push(int m, int width, incoming (&in)[QZ_NC], int offset, bool pushed = false) {
        if (!pushed) {
            barrier(available, Hop);
            for (int c = 0; c < QZ_NC; ++c) {
                cards[c].on();
                const auto to = landing(c^Hop, Hop, offset);
                pair_push<Hop><<<m, 256>>>(cards[c].exchange+offset, to.data, to.stride, width, c);
            }
        }
        barrier(delivered, Hop);
        for (int c = 0; c < QZ_NC; ++c) in[c] = landing(c, Hop, offset);
    }

    void send(int m, int width, incoming (&in)[QZ_NC], int offset = 0, bool pushed = false) {
        // Two virtual cards share a default stream, so only TP2 may poll in it.
        if (QZ_NC == 2 && m*width <= SMALL_SUM) {
            ++ticket;
            for (int c = 0; c < QZ_NC; ++c) {
                cards[c].on();
                pair_small<<<1,256>>>(cards[c].exchange+offset, width, m*width, ticket, inbox[c], inbox[c^1]);
                in[c] = {inbox[c]->slot[ticket&1].data, width};
            }
            return;
        }
        push<1>(m, width, in, offset, pushed);
        if constexpr (QZ_NC == 4) push<2>(m, width, in, offset);
    }

    void reduce(int m, int width, int offset = 0) {
        incoming in[QZ_NC];
        send(m, width, in, offset);
        for (int c = 0; c < QZ_NC; ++c) {
            cards[c].on();
            pair_add<<<m,256>>>(cards[c].exchange+offset, in[c], width, c);
        }
    }

    void winners() {
        for (int hop = 1; hop < QZ_NC; hop *= 2) {
            barrier(available, hop);
            for (int c = 0; c < QZ_NC; ++c) {
                cards[c].on();
                auto * w = cards[c].winner;
                pair_head<<<1,1>>>(hop == 1 ? &w->local : &w->merged, peer(c,hop), c, hop);
            }
            barrier(delivered, hop);
            for (int c = 0; c < QZ_NC; ++c) {
                cards[c].on();
                auto * w = cards[c].winner;
                ref_merge<<<1,1>>>(hop == 1 ? &w->local : &w->merged, &mine(c,hop)->head, &w->merged);
            }
        }
    }

    // Called only at a host result boundary, after this queue drains.
    void check(int c) {
        if (!ticket) return;
        unsigned fault;
        M5_HIP(hipMemcpy(&fault, &inbox[c]->fault, sizeof(fault), hipMemcpyDefault));
        if (fault) throw std::runtime_error("TP2 mailbox timeout on card " + std::to_string(c));
    }
};
