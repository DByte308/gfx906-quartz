// M2 bring-up driver (PLAN_QWEN4_ENGINE.md §5): runs a ref_dump directory's prompt
// (tokens.npy) through quartz's qwen4 bring-up engine, writes the same named tensors
// into an output directory and compares the greedy tokens with llama.cpp's gen.npy.
//
//   [QWEN4_ENGINE=cycle|prefill] m2_run <model-00001-of-00002.gguf> <ref dir> <out dir> [n_gen]
//   python3 scripts/qwen4_ref/check.py cmp <ref dir> <out dir>
//   QWEN4_DFLASH2_TAPS=1 QWEN4_ENGINE=prefill m2_run <model.gguf> <ref dir> <out dir> 0
//   python3 scripts/qwen4_ref/check.py dflash2-taps <ref dir> <out dir>
//
// Build: g++ -O2 -std=c++17 m2_run.cpp -L build/bin -lquartz -Wl,-rpath,<abs build/bin>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" int qz_qwen4_m2_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir);
extern "C" int qz_qwen4_m3_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir);
extern "C" int qz_qwen4_m2b_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir);

// a 1-D little-endian <i4 .npy
static std::vector<int32_t> read_i4(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "m2_run: cannot read %s\n", path.c_str()); exit(1); }
    char magic[8];
    f.read(magic, 8);
    uint16_t hl = 0;
    f.read((char *) &hl, 2);
    std::string h(hl, ' ');
    f.read(&h[0], hl);
    if (h.find("<i4") == std::string::npos) { fprintf(stderr, "m2_run: %s is not <i4\n", path.c_str()); exit(1); }
    std::vector<int32_t> v;
    int32_t x;
    while (f.read((char *) &x, 4)) v.push_back(x);
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: m2_run model.gguf ref_dir out_dir [n_gen]\n"); return 2; }
    const std::string ref = argv[2], out = argv[3];
    const std::vector<int32_t> toks = read_i4(ref + "/tokens.npy");
    const std::vector<int32_t> want = read_i4(ref + "/gen.npy");
    const int n_gen = argc > 4 ? atoi(argv[4]) : (int) want.size();
    std::vector<int32_t> gen(n_gen > 0 ? n_gen : 1);
    const char * eng = getenv("QWEN4_ENGINE");     // "cycle": the M2b persistent cycle
    const bool cyc = eng && !strcmp(eng, "cycle"), pf = eng && !strcmp(eng, "prefill");
    const char * nd = getenv("QWEN4_NODUMP");   // keep only logits_last.npy (no per-tensor dumps)
    (void) nd;
    const int k = (pf ? qz_qwen4_m3_run : cyc ? qz_qwen4_m2b_run : qz_qwen4_m2_run)(argv[1], toks.data(), (int) toks.size(), n_gen, gen.data(), out.c_str());
    if (k < 0) return 1;
    int same = 0;
    while (same < k && same < (int) want.size() && gen[same] == want[same]) same++;
    printf("m2_run: %d prompt tokens; greedy %d tokens, the first %d equal llama.cpp's (%zu)\n", (int) toks.size(), k, same, want.size());
    printf("quartz:");
    for (int i = 0; i < k; i++) printf(" %d", gen[i]);
    printf("\nllama: ");
    for (int t : want) printf(" %d", t);
    printf("\n");
    std::ofstream(out + "/gen_quartz.txt") << same << "\n";
    return same == (int) std::min<size_t>(k, want.size()) ? 0 : 3;
}
