// A speculative round has already computed every target row. Read their
// logits in order, stopping at the first mismatch. Only a target pick moves
// the matcher. A rejected draft never enters its history.
#pragma once
#include "core/schema.h"
#include "core/devices.h"
#include "kernels/topk.h"
#include <functional>

struct qz_schema_row {
    int card;
    hipStream_t stream;
    const float * logits;
    int n, id0;
    float2 * out;
};

struct qz_schema_rows {
    qz_schema_run run;
    using source = std::function<qz_schema_row(int, int)>;
    source row;
    int cards;
    struct buffer {
        int device = -1;
        int32_t * bits = nullptr;
        uint64_t serial = 0;
    } gpu[QZ_NC_MAX];

    qz_schema_rows(std::shared_ptr<const qz_schema_impl> s, int flags,
                   const int32_t * end, int emitted, int count)
        : run(std::move(s), flags), cards(count) {
        for (int i = -emitted; i < 0; ++i) run.accept(end[i]);
        run.mask();
    }
    ~qz_schema_rows() {
        for (auto & b : gpu) if (b.bits) {
            (void) hipSetDevice(b.device);
            (void) hipFree(b.bits);
        }
        (void) hipSetDevice(qz_dev_of(0));
    }

    static void check(hipError_t rc) {
        if (rc != hipSuccess) throw qz_schema_error(hipGetErrorString(rc));
    }
    void read(int t, std::vector<float2> * tk) {
        const int32_t * mask = run.mask();
        constexpr int stride = QZ_TOPK_NB * QZ_TOPK;
        const size_t bytes = size_t(run.mask_words()) * sizeof(int32_t);
        for (int c = 0; c < cards; ++c) {
            auto r = row(c, t);
            auto & b = gpu[c];
            b.device = qz_dev_of(r.card);
            check(hipSetDevice(b.device));
            if (mask) {
                if (r.id0 + r.n > 32 * run.mask_words()) throw qz_schema_error("schema vocabulary mismatch");
                if (!b.bits) check(hipMalloc(&b.bits, bytes));
                if (b.serial != run.serial()) {
                    check(hipMemcpyAsync(b.bits, mask, bytes, hipMemcpyHostToDevice, r.stream));
                    b.serial = run.serial();
                }
                const qz_masked_logits view{r.logits, b.bits, r.id0};
                qz_topk_masked<<<QZ_TOPK_NB, 256, 0, r.stream>>>(view, r.n, r.out);
            } else {
                qz_topk_rows<<<QZ_TOPK_NB, 256, 0, r.stream>>>(r.logits, r.n, r.id0, r.out);
            }
            check(hipGetLastError());
            tk[c].resize((t + 1) * stride);
            check(hipMemcpyAsync(tk[c].data() + t * stride, r.out, stride * sizeof(float2),
                                 hipMemcpyDeviceToHost, r.stream));
        }
        for (int c = 0; c < cards; ++c) {
            check(hipSetDevice(gpu[c].device));
            check(hipStreamSynchronize(row(c, t).stream));
        }
        check(hipSetDevice(qz_dev_of(0)));
    }
};
