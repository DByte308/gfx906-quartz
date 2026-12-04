// quartz's PLE row hash (arch/qwen4/qwen4_ple.h) on stdin's token sequence, for
// check.py ple-selftest: stdin "before1 before2 n tok0 .. tok{n-1}", stdout the n x 16 rows.
// Build: hipcc --cuda-host-only -std=c++17 -I quartz/arch/qwen4 -I quartz -I third_party scripts/qwen4_ref/ple_test.cpp
#include "qwen4_prelude.h"
namespace q40 {
#include "qwen4_hparams.h"
#include "qwen4_ple.h"
}
using namespace q40;
int main(int argc, char ** argv) {
    qz_gguf g;
    hparams h;
    if (argc < 2 || !g.open(argv[1]) || !parse(g, h)) { fprintf(stderr, "ple_test: cannot read the hparams\n"); return 1; }
    int b1, b2, n;
    if (scanf("%d %d %d", &b1, &b2, &n) != 3) return 1;
    std::vector<int32_t> toks(n), rows((size_t) n * PLE_HEADS);
    for (int i = 0; i < n; i++) if (scanf("%d", &toks[i]) != 1) return 1;
    q40_ple_rows_seq(toks.data(), n, b1, b2, h, rows.data());
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < PLE_HEADS; k++) printf("%d ", rows[(size_t) i * PLE_HEADS + k]);
        printf("\n");
    }
    return 0;
}
