// Write-only TP2 transport. Included by m5_engine.h inside namespace m5.
// All kernels and events use the same streams as their producers (the
// two devices' default streams). An inbox always belongs to its reader.
#pragma once

constexpr int SMALL_SUM = 4*D;
struct alignas(128) pair_slot {
    float data[SMALL_SUM];
    unsigned ready, draft_ready;
    unsigned verify_ready[D/256]; // independent paired slices in the slot's existing padding
};
struct pair_inbox {
    pair_slot slot[2];
    ref_choice head, draft_head, second_head;
    unsigned fault;
};

struct incoming {
    const float * data;
    int stride;

    __device__ float sum(int rank, int t, int j, float local) const {
        static_assert(order::cpu<order::cross_card>);
        const float remote = data[t*stride+j];
        return rank ? remote + local : local + remote;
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
        const auto start = clock64();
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
__global__ void pair_push(const exchange_row * src, float * dst, int stride, int width) {
    const int t = blockIdx.x;
    for (int j = 4*threadIdx.x; j < width; j += 4*blockDim.x) {
        float4 v;
        __builtin_memcpy(&v, src[t].part+j, sizeof(v));
        __builtin_memcpy(dst+t*stride+j, &v, sizeof(v));
    }
    __threadfence_system();
}

__global__ void pair_head(const head_result * src, pair_inbox * peer) {
    peer->head = src->local;
    __threadfence_system();
}

__global__ void pair_add(exchange_row * x, incoming in, int width, int rank) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        x[t].update[j] = in.sum(rank,t,j,x[t].part[j]);
}

struct pair_exchange {
    engine_card * cards = nullptr;
    pair_inbox * inbox[2]{};
    hipEvent_t available[2]{}, delivered[2]{};
    unsigned ticket = 0;

    void init(engine_card * pair, int capacity) {
        if (cards) return;
        cards = pair;
        // Large pushes reuse update on the reader. On a host link the
        // same kernel targets a mapped, coherent extension of the mailbox.
        const size_t extra = qz_link == QZ_LINK_HOST ? std::min(capacity, CHUNK)*D*sizeof(float) : 0;
        for (int c : {0,1}) {
            cards[c].on();
            M5_HIP(qz_xalloc((void **)&inbox[c], sizeof(pair_inbox)+extra, c, "tp2-inbox"));
            M5_HIP(hipEventCreateWithFlags(&available[c], hipEventDisableTiming));
            M5_HIP(hipEventCreateWithFlags(&delivered[c], hipEventDisableTiming));
        }
    }

    // The engine drains both queues before it tears down either inbox.
    ~pair_exchange() {
        if (!cards) return;
        for (int c : {0,1}) if (hipSetDevice(cards[c].dev) == hipSuccess) {
            if (available[c]) (void)hipEventDestroy(available[c]);
            if (delivered[c]) (void)hipEventDestroy(delivered[c]);
            (void)qz_xfree(inbox[c]);
        }
    }

    // Record BOTH sides before either wait. A stream wait binds to the
    // current recording. Re-record only after both waits are enqueued.
    void barrier(hipEvent_t * events) {
        for (int c : {0,1}) {
            cards[c].on();
            M5_HIP(hipEventRecord(events[c], nullptr));
        }
        for (int c : {0,1}) {
            cards[c].on();
            M5_HIP(hipStreamWaitEvent(nullptr, events[c^1], 0));
        }
    }

    // The first barrier releases the previous inbox generation only
    // after its readers finish. The second publishes the new one and
    // keeps each local source live through both transfers.
    void send(int m, int width, incoming (&in)[2], int offset = 0) {
        if (m*width <= SMALL_SUM) {
            ++ticket;
            for (int c : {0,1}) {
                cards[c].on();
                pair_small<<<1,256>>>(cards[c].exchange+offset, width, m*width, ticket, inbox[c], inbox[c^1]);
                in[c] = {inbox[c]->slot[ticket&1].data, width};
            }
            return;
        }
        barrier(available);
        for (int c : {0,1}) {
            cards[c].on();
            const int dst = c^1;
            float * ptr = qz_link == QZ_LINK_HOST ? (float *)(inbox[dst]+1) : cards[dst].exchange->update;
            const int stride = qz_link == QZ_LINK_HOST ? D : int(sizeof(exchange_row)/sizeof(float));
            pair_push<<<m, 256>>>(cards[c].exchange, ptr, stride, width);
            in[dst] = {ptr, stride};
        }
        barrier(delivered);
    }

    void reduce(int m, int width, int offset = 0) {
        incoming in[2];
        send(m, width, in, offset);
        for (int c : {0,1}) {
            cards[c].on();
            pair_add<<<m,256>>>(cards[c].exchange+offset, in[c], width, c);
        }
    }

    void winners() {
        barrier(available);
        for (int c : {0,1}) {
            cards[c].on();
            pair_head<<<1,1>>>(cards[c].winner, inbox[c^1]);
        }
        barrier(delivered);
        for (int c : {0,1}) {
            cards[c].on();
            auto * w = cards[c].winner;
            auto * other = &inbox[c]->head;
            ref_merge<<<1,1>>>(c ? other : &w->local, c ? &w->local : other, &w->merged);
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
