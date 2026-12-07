// Stream capture and instantiation shared by the model engines.
#pragma once

#include <hip/hip_runtime.h>

// If retained is supplied, the caller owns the source graph and can look up
// nodes for later parameter updates. Otherwise only the executable is kept.
inline hipError_t qz_graph_end_capture(hipStream_t stream, hipGraphExec_t & exec,
                                       hipError_t enqueue_status = hipSuccess,
                                       hipGraph_t * retained = nullptr) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t captured = nullptr;
    hipError_t status = hipStreamEndCapture(stream, &graph);
    if (retained && (status != hipSuccess || !graph)) {
        // Detach failed drafter captures before falling back to direct launches.
        hipGraph_t detached = nullptr;
        (void) hipStreamEndCapture(stream, &detached);
        if (detached) (void) hipGraphDestroy(detached);
    }
    if (enqueue_status != hipSuccess) status = enqueue_status;
    if (status == hipSuccess)
        status = graph ? hipGraphInstantiateWithFlags(&captured, graph, 0) : hipErrorInvalidValue;
    if (status == hipSuccess) {
        exec = captured;
        if (retained) {
            *retained = graph;
            return hipSuccess;
        }
    } else if (captured) {
        (void) hipGraphExecDestroy(captured);
    }
    if (graph) (void) hipGraphDestroy(graph);
    return status;
}

template <class Enqueue>
inline hipError_t qz_graph_capture(hipStream_t stream, hipStreamCaptureMode mode,
                                   hipGraphExec_t & exec, Enqueue enqueue,
                                   hipGraph_t * retained = nullptr) {
    const hipError_t status = hipStreamBeginCapture(stream, mode);
    if (status != hipSuccess) return status;
    return qz_graph_end_capture(stream, exec, enqueue(), retained);
}
