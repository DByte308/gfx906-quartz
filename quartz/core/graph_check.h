// Start-up HIP graph check, run where the DSpine draft will be captured into a
// replayable graph: qz_ds_block_round2's per-card chain is ~140 host-issued launches of
// tiny grids per round, so the plan is to capture each card's chain once and replay it
// per round with updated arguments (the anchor, p0, wbase, the ring parity). Before that
// implementation lands, this check verifies, on every card's device, every capability it
// needs, and refuses none of them: it reports, and the capture implementation gates on it.
//
//   capture    stream capture of kernels, a memset and a copy; instantiate; launch
//   replay     replays are bit-identical to each other and to the direct chain
//   update     hipGraphExecKernelNodeSetParams: a node's argument changes between replays
//   h2d        a pinned-host copy node re-reads the host buffer at every launch
//   events     record / wait of an event across two captured streams of one device
//   external   a wait on an event that signalled before the capture began
//   setdevice  hipSetDevice during capture is refused (graphs are per device, so the
//              draft is captured per card; the refusal is reported, not required)
//   peer wait  a wait on the peer device's pending event: refused means cross-card
//              ordering must stay outside the graphs or go through the flag mailbox
//              (kernels/xchg.h); accepted is reported either way
//   peer copy  a cross-device hipMemcpyPeerAsync captures as a copy node (p2p)
//
// QZ_GRAPH_BENCH=1 also times a draft-shaped 134-kernel chain, direct launches against a
// replayed graph, so the payoff is measured on this host rather than assumed.
//
// Returns 0 when capture, replay, update and h2d all hold (the load-bearing four; the
// rest only shape the design), 1 otherwise. Prints one summary line per device.
#pragma once
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "core/devices.h"    // qz_dev_of, qz_nphys
#include "core/env.h"        // qz_env_on
#include "core/link.h"       // qz_link_wait

// ---- the check's kernels: deterministic int math, tiny grids like the draft chain ----

static __global__ void qz_gc_step(unsigned * __restrict__ buf, unsigned seed, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = buf[i] * 1664525u + 1013904223u + seed;
}
// two distinct fills and a mix, so the update check can tell the nodes apart by function
static __global__ void qz_gc_tag(unsigned * __restrict__ buf, unsigned tag, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = tag + (unsigned) i;
}
static __global__ void qz_gc_tag2(unsigned * __restrict__ buf, unsigned tag, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = tag + (unsigned) i;
}
static __global__ void qz_gc_mix(unsigned * __restrict__ buf, unsigned seed, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] ^= seed * (unsigned) (i + 1);
}
// a producer and a consumer, for the event checks: out[i] = in[i] + 1
static __global__ void qz_gc_add(const unsigned * __restrict__ in, unsigned * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + 1;
}

static inline unsigned qz_gc_seed(int i) { return 0x9e3779b9u + (unsigned) i * 2654435761u; }

// per device. peer >= 0: a second device for the cross-device checks, -1 to skip them.
// Only reports: 1 when one of the load-bearing four failed (never frees a hung stream).
inline int qz_graph_check_dev(int dev, int peer) {
    const int n = 2048, steps = 134;          // draft-shaped: round2's per-card chain
    const size_t nb = (size_t) n * 4;
    const double tmo = 10.0;
    int save_dev = 0;
    (void) hipGetDevice(&save_dev);
    if (hipSetDevice(dev) != hipSuccess) { fprintf(stderr, "quartz: graph check: HIP %d is gone\n", dev); return 1; }
    hipStream_t st = nullptr, s1 = nullptr;
    unsigned * b1 = nullptr, * b2 = nullptr, * b3 = nullptr, * bu = nullptr, * din = nullptr, * dout = nullptr, * pd = nullptr, * pp = nullptr;
    unsigned * hp = nullptr, * du = nullptr;
    hipGraph_t g1 = nullptr, g2 = nullptr, g3 = nullptr, g5 = nullptr, g8 = nullptr, g9 = nullptr;
    hipGraphExec_t e1 = nullptr, e2 = nullptr, e3 = nullptr, e5 = nullptr, e8 = nullptr, e9 = nullptr;
    hipEvent_t ev = nullptr, ev2 = nullptr, pev = nullptr;
    hipStream_t ps = nullptr;
    bool cap = false, rep = false, upd = false, h2d = false, evn = false, ext = false, pwait = false, pcopy = false;
    bool hung = false;
    std::vector<unsigned> host(n), ref(n);
    auto fail = [&](const char * what, hipError_t e) {
        fprintf(stderr, "quartz: graph check HIP %d: %s: %s\n", dev, what, hipGetErrorString(e));
    };
    (void) hipGetLastError();     // clear any stale error so the reports below are exact
    if (hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess || hipStreamCreateWithFlags(&s1, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess || hipEventCreateWithFlags(&ev2, hipEventDisableTiming) != hipSuccess) {
        fail("cannot create its streams and events", hipGetLastError());
        (void) hipSetDevice(save_dev);
        return 1;
    }
    if (hipMalloc(&b1, nb) || hipMalloc(&b2, nb) || hipMalloc(&b3, nb) || hipMalloc(&bu, nb) ||
        hipMalloc(&din, 2 * 4) || hipMalloc(&dout, 2 * 4) || hipMalloc(&du, 2 * 4) ||
        hipHostMalloc(&hp, 2 * 4, hipHostMallocDefault)) {
        fail("cannot allocate its buffers", hipGetLastError());
        goto out;
    }

    {   // capture: memset, a 134-step chain, a device copy, all into a graph
        // the same chain launched directly, as the bit-identity reference
        if (hipMemsetAsync(b3, 0, nb, st) != hipSuccess) { fail("memset", hipGetLastError()); goto out; }
        for (int i = 0; i < steps; i++)
            hipLaunchKernelGGL(qz_gc_step, dim3(8), dim3(256), 0, st, b3, qz_gc_seed(i), n);
        if (qz_link_wait(st, "quartz: graph check", "the direct chain", "the device is stuck", tmo)) { hung = true; goto out; }
        unsigned h = 0;
        for (int i = 0; i < steps; i++) h = h * 1664525u + 1013904223u + qz_gc_seed(i);
        for (int i = 0; i < n; i++) ref[i] = h;
        if (hipMemcpy(host.data(), b3, nb, hipMemcpyDeviceToHost) != hipSuccess || memcmp(host.data(), ref.data(), nb) != 0) {
            fprintf(stderr, "quartz: graph check HIP %d: the direct chain computes the wrong values\n", dev);
            goto out;
        }
        hipError_t e = hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
        if (e != hipSuccess) { fail("capture begin", e); goto out; }
        if (hipMemsetAsync(b1, 0, nb, st) != hipSuccess) { (void) hipStreamEndCapture(st, &g1); fail("memset capture", hipGetLastError()); goto out; }
        for (int i = 0; i < steps; i++)
            hipLaunchKernelGGL(qz_gc_step, dim3(8), dim3(256), 0, st, b1, qz_gc_seed(i), n);
        if (hipMemcpyAsync(b2, b1, nb, hipMemcpyDeviceToDevice, st) != hipSuccess) { (void) hipStreamEndCapture(st, &g1); fail("copy capture", hipGetLastError()); goto out; }
        e = hipStreamEndCapture(st, &g1);
        if (e != hipSuccess || !g1) { fail("capture end", e == hipSuccess ? hipGetLastError() : e); goto out; }
        if (hipGraphInstantiateWithFlags(&e1, g1, 0) != hipSuccess) { fail("instantiate", hipGetLastError()); goto out; }
        cap = true;
        // replay: twice more, each bit-identical to the reference
        for (int r = 0; r < 3; r++) {
            if (hipGraphLaunch(e1, st) != hipSuccess) { fail("graph launch", hipGetLastError()); goto out; }
            if (qz_link_wait(st, "quartz: graph check", "the replayed chain", "the device is stuck", tmo)) { hung = true; goto out; }
            if (hipMemcpy(host.data(), b2, nb, hipMemcpyDeviceToHost) != hipSuccess || memcmp(host.data(), ref.data(), nb) != 0) {
                fprintf(stderr, "quartz: graph check HIP %d: replay %d is not bit-identical to the direct chain\n", dev, r);
                goto out;
            }
        }
        rep = true;
    }

    {   // update: tag, tag2, mix; tag2's argument changes between replays
        if (hipStreamBeginCapture(st, hipStreamCaptureModeGlobal) != hipSuccess) { fail("capture begin", hipGetLastError()); goto out; }
        (void) hipMemsetAsync(bu, 0, nb, st);
        hipLaunchKernelGGL(qz_gc_tag, dim3(8), dim3(256), 0, st, bu, 11u, n);
        hipLaunchKernelGGL(qz_gc_tag2, dim3(8), dim3(256), 0, st, bu, 22u, n);
        hipLaunchKernelGGL(qz_gc_mix, dim3(8), dim3(256), 0, st, bu, 5u, n);
        if (hipStreamEndCapture(st, &g2) != hipSuccess || !g2) { fail("capture end (update chain)", hipGetLastError()); goto out; }
        if (hipGraphInstantiateWithFlags(&e2, g2, 0) != hipSuccess) { fail("instantiate (update chain)", hipGetLastError()); goto out; }
        size_t nn = 0;
        if (hipGraphGetNodes(g2, nullptr, &nn) != hipSuccess) { fail("graph nodes", hipGetLastError()); goto out; }
        std::vector<hipGraphNode_t> nodes(nn);
        if (hipGraphGetNodes(g2, nodes.data(), &nn) != hipSuccess) { fail("graph nodes", hipGetLastError()); goto out; }
        hipGraphNode_t target = nullptr;
        for (size_t i = 0; i < nn; i++) {
            hipGraphNodeType ty;
            if (hipGraphNodeGetType(nodes[i], &ty) != hipSuccess || ty != hipGraphNodeTypeKernel) continue;
            hipKernelNodeParams p;
            void * kp[4];
            p.kernelParams = kp;
            if (hipGraphKernelNodeGetParams(nodes[i], &p) != hipSuccess) continue;
            if (p.func == (void *) qz_gc_tag2) target = nodes[i];
        }
        if (!target) { fprintf(stderr, "quartz: graph check HIP %d: cannot find the kernel node to update\n", dev); goto out; }
        unsigned tag = 33u;
        int cn = n;
        void * args[3] = { &bu, &tag, &cn };
        hipKernelNodeParams np {};
        np.func = (void *) qz_gc_tag2; np.gridDim = dim3(8, 1, 1); np.blockDim = dim3(256);
        np.sharedMemBytes = 0; np.kernelParams = args;
        if (hipGraphExecKernelNodeSetParams(e2, target, &np) != hipSuccess) { fail("exec node update", hipGetLastError()); goto out; }
        if (hipGraphLaunch(e2, st) != hipSuccess || qz_link_wait(st, "quartz: graph check", "the updated chain", "the device is stuck", tmo)) {
            if (qz_link_wait(st, "quartz: graph check", "the updated chain", "the device is stuck", tmo)) { hung = true; goto out; }
            fail("updated graph launch", hipGetLastError());
            goto out;
        }
        if (hipMemcpy(host.data(), bu, nb, hipMemcpyDeviceToHost) != hipSuccess) { fail("read back", hipGetLastError()); goto out; }
        for (int i = 0; i < n; i++) ref[i] = (33u + (unsigned) i) ^ (5u * (unsigned) (i + 1));
        if (memcmp(host.data(), ref.data(), nb) != 0) {
            fprintf(stderr, "quartz: graph check HIP %d: the updated node did not change the replay\n", dev);
            goto out;
        }
        upd = true;
    }

    {   // h2d: a pinned-host copy node re-reads the host buffer at every launch
        hp[0] = 7; hp[1] = 9;
        if (hipStreamBeginCapture(st, hipStreamCaptureModeGlobal) != hipSuccess) { fail("capture begin", hipGetLastError()); goto out; }
        if (hipMemcpyAsync(du, hp, 2 * 4, hipMemcpyHostToDevice, st) != hipSuccess) { (void) hipStreamEndCapture(st, &g3); fail("h2d capture", hipGetLastError()); goto out; }
        hipLaunchKernelGGL(qz_gc_add, dim3(1), dim3(64), 0, st, du, dout, 2);
        if (hipStreamEndCapture(st, &g3) != hipSuccess || !g3) { fail("capture end (h2d chain)", hipGetLastError()); goto out; }
        if (hipGraphInstantiateWithFlags(&e3, g3, 0) != hipSuccess) { fail("instantiate (h2d chain)", hipGetLastError()); goto out; }
        for (int r = 0; r < 2; r++) {
            if (hipGraphLaunch(e3, st) != hipSuccess) { fail("h2d graph launch", hipGetLastError()); goto out; }
            if (qz_link_wait(st, "quartz: graph check", "the h2d chain", "the device is stuck", tmo)) { hung = true; goto out; }
            unsigned o[2];
            if (hipMemcpy(o, dout, 2 * 4, hipMemcpyDeviceToHost) != hipSuccess) { fail("read back", hipGetLastError()); goto out; }
            const unsigned want = hp[0] + 1;   // add: out[i] = in[i] + 1
            if (o[0] != want) {
                fprintf(stderr, "quartz: graph check HIP %d: the pinned copy did not re-read the host buffer (got %u, want %u)\n", dev, o[0], want);
                goto out;
            }
            hp[0] += 11u; hp[1] += 13u;   // change the host buffer: the next replay must see it
        }
        h2d = true;
    }

    {   // events: first the only shape a per-card single-stream graph could hold, a
        // record and a wait of one event on the captured stream itself
        unsigned in[2] = { 41, 42 };
        if (hipMemcpyAsync(din, in, 2 * 4, hipMemcpyHostToDevice, st) != hipSuccess ||
            qz_link_wait(st, "quartz: graph check", "the event chain's input", "the device is stuck", tmo)) {
            if (qz_link_wait(st, "quartz: graph check", "the event chain's input", "the device is stuck", tmo)) { hung = true; goto out; }
            fail("event chain input", hipGetLastError());
            goto out;
        }
        (void) hipMemsetAsync(dout, 0, 2 * 4, st);
        if (hipStreamBeginCapture(st, hipStreamCaptureModeGlobal) != hipSuccess) { fail("capture begin", hipGetLastError()); goto out; }
        hipLaunchKernelGGL(qz_gc_add, dim3(1), dim3(64), 0, st, din, dout, 2);
        if (hipEventRecord(ev, st) != hipSuccess) { (void) hipStreamEndCapture(st, &g5); fprintf(stderr, "quartz: graph check HIP %d: event record capture: %s\n", dev, hipGetErrorString(hipGetLastError())); goto ev_end; }
        if (hipStreamWaitEvent(st, ev, 0) != hipSuccess) { (void) hipStreamEndCapture(st, &g5); fprintf(stderr, "quartz: graph check HIP %d: event wait capture: %s\n", dev, hipGetErrorString(hipGetLastError())); goto ev_end; }
        hipLaunchKernelGGL(qz_gc_add, dim3(1), dim3(64), 0, st, dout, b1, 2);
        if (hipStreamEndCapture(st, &g5) != hipSuccess || !g5) {
            fprintf(stderr, "quartz: graph check HIP %d: same-stream event nodes are refused: %s\n", dev, hipGetErrorString(hipGetLastError()));
            (void) hipGetLastError();
        } else if (hipGraphInstantiateWithFlags(&e5, g5, 0) != hipSuccess || hipGraphLaunch(e5, st) != hipSuccess ||
                   qz_link_wait(st, "quartz: graph check", "the event chain", "the device is stuck", tmo) != 0) {
            fprintf(stderr, "quartz: graph check HIP %d: the event-node graph failed to run: %s\n", dev, hipGetErrorString(hipGetLastError()));
        } else {
            unsigned o[2];
            if (hipMemcpy(o, b1, 2 * 4, hipMemcpyDeviceToHost) != hipSuccess) { fail("read back", hipGetLastError()); goto out; }
            if (o[0] == 41 + 2) evn = true;
            else fprintf(stderr, "quartz: graph check HIP %d: the same-stream event nodes do not order the chain: got %u, want %u\n", dev, o[0], 41 + 2);
        }
        (void) hipGetLastError();
ev_end:
        ;
    }

    {   // external: a wait on an event that signalled before the capture began
        if (hipEventRecord(ev2, st) != hipSuccess || qz_link_wait(st, "quartz: graph check", "the external event", "the device is stuck", tmo)) {
            if (qz_link_wait(st, "quartz: graph check", "the external event", "the device is stuck", tmo)) { hung = true; goto out; }
            fail("external event record", hipGetLastError());
            goto out;
        }
        if (hipStreamBeginCapture(s1, hipStreamCaptureModeGlobal) != hipSuccess) { fail("capture begin", hipGetLastError()); goto out; }
        hipError_t e = hipStreamWaitEvent(s1, ev2, 0);
        hipLaunchKernelGGL(qz_gc_add, dim3(1), dim3(64), 0, s1, dout, b1, 2);
        hipError_t e2_ = hipStreamEndCapture(s1, &g8);
        if (e != hipSuccess || e2_ != hipSuccess || !g8) {
            fprintf(stderr, "quartz: graph check HIP %d: a wait on a completed external event is refused: %s\n",
                    dev, hipGetErrorString(e != hipSuccess ? e : e2_));
            (void) hipStreamEndCapture(s1, &g8);
            (void) hipGetLastError();
        } else if (hipGraphInstantiateWithFlags(&e8, g8, 0) != hipSuccess || hipGraphLaunch(e8, s1) != hipSuccess ||
                   qz_link_wait(s1, "quartz: graph check", "the external-event chain", "the device is stuck", tmo) != 0) {
            fprintf(stderr, "quartz: graph check HIP %d: the external-event graph failed to run: %s\n", dev, hipGetErrorString(hipGetLastError()));
        } else {
            ext = true;
        }
        (void) hipGetLastError();
    }

    if (peer >= 0) {
        // setdevice: hipSetDevice during capture. Its refusal is the expected answer and
        // only shapes the code (capture per card); either way is reported.
        hipError_t e = hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
        if (e == hipSuccess) {
            e = hipSetDevice(peer);
            if (e == hipSuccess) {
                fprintf(stderr, "quartz: graph check HIP %d: hipSetDevice inside capture is allowed on this ROCm "
                                "(the draft is still captured per card)\n", dev);
                (void) hipSetDevice(dev);
            }
            hipGraph_t g = nullptr;
            if (hipStreamEndCapture(st, &g) == hipSuccess && g) (void) hipGraphDestroy(g);
            (void) hipGetLastError();
        } else {
            fprintf(stderr, "quartz: graph check HIP %d: capture begin failed for the setdevice check: %s\n", dev, hipGetErrorString(e));
        }
        (void) hipSetDevice(dev);

        // peer wait: an event pending on the peer's stream, waited on inside this
        // device's capture. Refused is the expected answer: cross-card ordering stays
        // outside the graphs or goes through the flag mailbox. Accepted would let the
        // per-card graphs carry the exchange directly.
        if (hipSetDevice(peer) == hipSuccess && hipStreamCreateWithFlags(&ps, hipStreamNonBlocking) == hipSuccess &&
            hipEventCreateWithFlags(&pev, hipEventDisableTiming) == hipSuccess && hipMalloc(&pp, nb) == hipSuccess) {
            if (hipMemsetAsync(pp, 0, nb, ps) != hipSuccess) (void) hipGetLastError();
            if (hipEventRecord(pev, ps) != hipSuccess) (void) hipGetLastError();   // pending until ps drains
            (void) hipSetDevice(dev);
            e = hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
            bool refused = false;
            if (e != hipSuccess) {
                fprintf(stderr, "quartz: graph check HIP %d: capture begin failed for the peer-wait check: %s\n", dev, hipGetErrorString(e));
            } else {
                if (hipStreamWaitEvent(st, pev, 0) != hipSuccess) {
                    fprintf(stderr, "quartz: graph check HIP %d: waiting the peer's pending event inside capture: %s "
                                    "(cross-card ordering stays outside the graphs)\n", dev, hipGetErrorString(hipGetLastError()));
                    refused = true;
                }
                hipGraph_t g = nullptr;
                hipError_t ee = hipStreamEndCapture(st, &g);
                if (ee != hipSuccess || !g) {
                    if (!refused)
                        fprintf(stderr, "quartz: graph check HIP %d: the peer-event capture is refused: %s "
                                        "(cross-card ordering stays outside the graphs)\n", dev, hipGetErrorString(ee == hipSuccess ? hipGetLastError() : ee));
                    refused = true;
                    (void) hipGetLastError();
                } else {
                    g8 = g;   // accepted: it must also run, and the wait must have held
                    if (hipGraphInstantiateWithFlags(&e8, g8, 0) == hipSuccess && hipGraphLaunch(e8, st) == hipSuccess &&
                        qz_link_wait(st, "quartz: graph check", "the peer-event chain", "the device is stuck", tmo) == 0)
                        pwait = true;
                    else
                        fprintf(stderr, "quartz: graph check HIP %d: the peer-event graph failed to run: %s\n", dev, hipGetErrorString(hipGetLastError()));
                    (void) hipGetLastError();
                }
            }
        } else {
            fprintf(stderr, "quartz: graph check HIP %d: no peer stream on HIP %d, the cross-device checks are skipped\n", dev, peer);
            (void) hipGetLastError();
        }
        (void) hipSetDevice(dev);

        // peer copy: a cross-device hipMemcpyAsync(D2D) as a copy node (hipMemcpyPeerAsync
        // is not captured by ROCm 7.14's stream capture). Verify the node was captured and
        // actually re-copies updated source data on replay.
        // QZ_LINK=host never enables peer access, so the check skips the peer copy too
        hipError_t pe = qz_link == QZ_LINK_P2P ? hipDeviceEnablePeerAccess(peer, 0) : hipErrorPeerAccessUnsupported;
        if (pe == hipErrorPeerAccessAlreadyEnabled) { (void) hipGetLastError(); pe = hipSuccess; }
        if (pe == hipSuccess && hipMalloc(&pd, nb) == hipSuccess) {
            unsigned tag = 0x5eed1234u, tag2 = 0x5eed5678u;
            bool staged = hipMemsetAsync(pd, 0, nb, st) == hipSuccess;
            if (staged) hipLaunchKernelGGL(qz_gc_tag, dim3(8), dim3(256), 0, st, pd, tag, n);
            staged = staged && qz_link_wait(st, "quartz: graph check", "the peer copy's input", "the device is stuck", tmo) == 0;
            bool cap9 = false;
            if (staged) cap9 = hipStreamBeginCapture(st, hipStreamCaptureModeGlobal) == hipSuccess;
            if (staged && !cap9) fprintf(stderr, "quartz: graph check HIP %d: capture begin failed for the peer-copy check: %s\n", dev, hipGetErrorString(hipGetLastError()));
            if (cap9) {
                hipError_t ee = hipMemcpyAsync(pp, pd, nb, hipMemcpyDeviceToDevice, st);
                hipGraph_t g = nullptr;
                hipError_t e2_ = hipStreamEndCapture(st, &g);
                size_t nn9 = 0;
                if (ee == hipSuccess && e2_ == hipSuccess && g && hipGraphGetNodes(g, nullptr, &nn9) == hipSuccess && nn9 == 1) {
                    g9 = g;
                    // rewrite pd and zero pp AFTER capture so replay must execute the copy node
                    hipLaunchKernelGGL(qz_gc_tag, dim3(8), dim3(256), 0, st, pd, tag2, n);
                    bool prep = qz_link_wait(st, "quartz: graph check", "the peer copy's replay input", "the device is stuck", tmo) == 0 &&
                                hipSetDevice(peer) == hipSuccess && hipMemset(pp, 0, nb) == hipSuccess &&
                                hipStreamSynchronize(0) == hipSuccess && hipSetDevice(dev) == hipSuccess;
                    if (prep && hipGraphInstantiateWithFlags(&e9, g9, 0) == hipSuccess && hipGraphLaunch(e9, st) == hipSuccess &&
                        qz_link_wait(st, "quartz: graph check", "the peer copy", "the device is stuck", tmo) == 0) {
                        if (hipSetDevice(peer) == hipSuccess && hipMemcpy(host.data(), pp, nb, hipMemcpyDeviceToHost) == hipSuccess) {
                            bool ok = true;
                            for (int i = 0; i < n; i++) ok = ok && host[i] == tag2 + (unsigned) i;
                            pcopy = ok;
                            if (!ok) fprintf(stderr, "quartz: graph check HIP %d: the peer copy node arrived with wrong values\n", dev);
                        }
                        (void) hipSetDevice(dev);
                    } else {
                        fprintf(stderr, "quartz: graph check HIP %d: the peer copy node failed to run: %s "
                                        "(the exchange stays outside the graphs)\n", dev, hipGetErrorString(hipGetLastError()));
                    }
                } else {
                    if (g) (void) hipGraphDestroy(g);
                    fprintf(stderr, "quartz: graph check HIP %d: the peer copy is refused in capture: %s "
                                    "(the exchange stays outside the graphs)\n", dev,
                            nn9 != 1 && ee == hipSuccess && e2_ == hipSuccess ? "captured 0 nodes" : hipGetErrorString(ee != hipSuccess ? ee : e2_));
                }
                (void) hipGetLastError();
            }
        } else {
            if (qz_link == QZ_LINK_P2P)
                fprintf(stderr, "quartz: graph check HIP %d: no peer access to HIP %d, the peer copy check is skipped\n", dev, peer);
            (void) hipGetLastError();
        }
        (void) hipSetDevice(dev);
    }

    {   // cross-stream events, on throwaway streams: a producer and a consumer on two
        // captured streams of one device, one event each way. This ROCm ends capture per
        // stream, so the consumer's stream cannot join a graph that also holds the
        // producer; the refusal is the design constraint: the draft is captured per card
        // on one stream, and the exchange stays outside the graphs. The streams are
        // detached and destroyed either way, so a refusal poisons nothing.
        hipStream_t a = nullptr, b = nullptr;
        hipEvent_t ea = nullptr, eb = nullptr;
        if (hipStreamCreateWithFlags(&a, hipStreamNonBlocking) == hipSuccess && hipStreamCreateWithFlags(&b, hipStreamNonBlocking) == hipSuccess &&
            hipEventCreateWithFlags(&ea, hipEventDisableTiming) == hipSuccess && hipEventCreateWithFlags(&eb, hipEventDisableTiming) == hipSuccess) {
            (void) hipStreamBeginCapture(a, hipStreamCaptureModeGlobal);
            const bool two = hipStreamBeginCapture(b, hipStreamCaptureModeGlobal) == hipSuccess;
            hipLaunchKernelGGL(qz_gc_add, dim3(1), dim3(64), 0, a, din, dout, 2);
            (void) hipEventRecord(ea, a);
            (void) hipStreamWaitEvent(b, ea, 0);
            hipLaunchKernelGGL(qz_gc_add, dim3(1), dim3(64), 0, b, dout, b1, 2);
            (void) hipEventRecord(eb, b);
            (void) hipStreamWaitEvent(a, eb, 0);
            hipGraph_t gd = nullptr;
            const hipError_t es = hipStreamEndCapture(a, &gd);   // a's side alone
            if (gd) (void) hipGraphDestroy(gd);
            if (two && es == hipSuccess)
                fprintf(stderr, "quartz: graph check HIP %d: a cross-stream event capture ends per stream, not as one graph "
                                "(the exchange stays outside the graphs)\n", dev);
            else
                fprintf(stderr, "quartz: graph check HIP %d: a cross-stream event capture does not compose into one graph (%s): "
                                "the draft is captured per card on one stream, and the exchange stays outside the graphs\n",
                        dev, hipGetErrorString(two ? es : hipGetLastError()));
            hipGraph_t gs = nullptr;   // detach both: each end clears its stream's capture state
            if (two) (void) hipStreamEndCapture(b, &gs);
            if (gs) (void) hipGraphDestroy(gs);
            (void) hipStreamEndCapture(a, &gs);
            if (gs) (void) hipGraphDestroy(gs);
            (void) hipGetLastError();
            (void) hipEventDestroy(ea); (void) hipEventDestroy(eb);
            (void) hipStreamDestroy(a); (void) hipStreamDestroy(b);
        } else {
            fprintf(stderr, "quartz: graph check HIP %d: cannot create the cross-stream check's streams\n", dev);
            (void) hipGetLastError();
        }
    }

    if (qz_env_on("QZ_GRAPH_BENCH")) {   // the payoff, on a draft-shaped chain
        const int R = 50;
        std::vector<double> en_d, e2_d, e2_g;
        for (int r = 0; r < R; r++) {    // direct: enqueue wall time, then end to end
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < steps; i++)
                hipLaunchKernelGGL(qz_gc_step, dim3(8), dim3(256), 0, st, b3, qz_gc_seed(i), n);
            const auto t1 = std::chrono::steady_clock::now();
            if (qz_link_wait(st, "quartz: graph check", "the bench chain", "the device is stuck", tmo)) { hung = true; goto out; }
            const auto t2 = std::chrono::steady_clock::now();
            en_d.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            e2_d.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
        }
        std::vector<double> en_g;
        for (int r = 0; r < R; r++) {    // graph: one launch instead of 134
            const auto t0 = std::chrono::steady_clock::now();
            if (hipGraphLaunch(e1, st) != hipSuccess) { fail("bench graph launch", hipGetLastError()); goto out; }
            const auto t1 = std::chrono::steady_clock::now();
            if (qz_link_wait(st, "quartz: graph check", "the bench chain", "the device is stuck", tmo)) { hung = true; goto out; }
            const auto t2 = std::chrono::steady_clock::now();
            en_g.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            e2_g.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        fprintf(stderr, "quartz: graph bench HIP %d: %d tiny kernels: direct enqueue %.1f us (%.2f us/launch), end to end %.1f us; "
                        "graph launch %.1f us, end to end %.1f us (%.2fx the chain)\n",
                dev, steps, med(en_d), med(en_d) / steps, med(e2_d), med(en_g), med(e2_g), med(e2_g) > 0 ? med(e2_d) / med(e2_g) : 0.0);
    }

out:
    (void) hipGetLastError();
    if (!hung) {
        if (e9) (void) hipGraphExecDestroy(e9); if (e8) (void) hipGraphExecDestroy(e8); if (e5) (void) hipGraphExecDestroy(e5);
        if (e3) (void) hipGraphExecDestroy(e3); if (e2) (void) hipGraphExecDestroy(e2); if (e1) (void) hipGraphExecDestroy(e1);
        if (g9) (void) hipGraphDestroy(g9); if (g8) (void) hipGraphDestroy(g8); if (g5) (void) hipGraphDestroy(g5);
        if (g3) (void) hipGraphDestroy(g3); if (g2) (void) hipGraphDestroy(g2); if (g1) (void) hipGraphDestroy(g1);
        if (pev) (void) hipEventDestroy(pev);
        if (ps) { (void) hipSetDevice(peer); (void) hipStreamSynchronize(ps); (void) hipStreamDestroy(ps); (void) hipSetDevice(dev); }
        if (ev) (void) hipEventDestroy(ev); if (ev2) (void) hipEventDestroy(ev2);
        if (pd) (void) hipFree(pd);
        if (pp) { (void) hipSetDevice(peer); (void) hipFree(pp); (void) hipSetDevice(dev); }
        if (din) (void) hipFree(din); if (dout) (void) hipFree(dout); if (du) (void) hipFree(du);
        if (bu) (void) hipFree(bu); if (b1) (void) hipFree(b1); if (b2) (void) hipFree(b2); if (b3) (void) hipFree(b3);
        if (hp) (void) hipHostFree(hp);
        (void) hipStreamDestroy(s1);
        (void) hipStreamDestroy(st);
    }
    (void) hipSetDevice(save_dev);
    const bool ok = cap && rep && upd && h2d && (peer < 0 || qz_link != QZ_LINK_P2P || pcopy);
    fprintf(stderr, "quartz: graph check HIP %d: %s (capture %s, replay %s, update %s, h2d %s, event nodes %s, external wait %s, "
                    "peer wait %s, peer copy %s)\n",
            dev, ok ? "ok" : "NOT ok", cap ? "yes" : "no", rep ? "yes" : "no", upd ? "yes" : "no", h2d ? "yes" : "no",
            evn ? "yes" : "no", ext ? "yes" : "no", pwait ? "yes" : "no", pcopy ? "yes" : "no");
    return ok ? 0 : 1;
}

// the engine's devices: every physical GPU once, the next one as the peer of the
// cross-device checks. Only reports; the drafter's caller decides what to do.
inline int qz_graph_check() {
    int bad = 0;
    for (int g = 0; g < qz_nphys; g++) {
        const int peer = qz_nphys > 1 ? qz_dev_of((g + 1) % qz_nphys) : -1;
        bad += qz_graph_check_dev(qz_dev_of(g), peer);
    }
    (void) hipSetDevice(qz_dev_of(0));
    return bad;
}
