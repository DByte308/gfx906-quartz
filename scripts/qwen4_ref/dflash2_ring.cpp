// Check every FP16 K/V slot on both MI50s against CPU storage and rounding.
#include "arch/qwen4/qwen4_dflash2_kv_ring.h"
#include "arch/qwen4/qwen4_dflash2_taps.h"
#include "core/devices.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

namespace fs = std::filesystem;
constexpr int heads = 2, layers = std::size(q40::DF_TAP_LAYERS);
constexpr int width = q40::DF_KV_HEAD_DIM, window = q40::DF_KV_WINDOW;
constexpr size_t layer_size = (size_t) window * width;
constexpr size_t ring_size = layers * layer_size;
constexpr uint16_t sentinel = 0xa5a5;
static_assert(sizeof(__half) == sizeof(uint16_t));

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void hip_check(hipError_t error, const char * operation) {
    if (error != hipSuccess) throw std::runtime_error(std::string(operation) + " failed: " + hipGetErrorString(error));
}

uint16_t half_bits(float value) {
    const _Float16 half = static_cast<_Float16>(value);
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

std::vector<float> read_fixture(const fs::path & filename) {
    const auto bytes = fs::file_size(filename);
    check(bytes != 0 && bytes % (heads * width * sizeof(float)) == 0 &&
          bytes <= heads * layer_size * sizeof(float), "invalid fixture tensor size");
    std::vector<float> values(bytes / sizeof(float));
    std::ifstream in(filename, std::ios::binary);
    in.read(reinterpret_cast<char *>(values.data()), bytes);
    check(in && std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
          "unreadable or nonfinite fixture");
    return values;
}

struct fixture {
    std::vector<float> kv[2][layers];
    int rows = 0;
    explicit fixture(const fs::path & root) {
        for (int plane = 0; plane < 2; ++plane) {
            for (int il = 0; il < layers; ++il) {
                const std::string name = plane == 0 ? "Kcur_injected-" : "Vcur_injected-";
                auto & values = kv[plane][il];
                values = read_fixture(root / (name + std::to_string(il) + ".f32"));
                const int n = values.size() / (heads * width);
                if (!rows) rows = n;
                check(rows == n, "fixture row counts differ");
            }
        }
    }
};

struct operation {
    const char * name;
    int first, staged, commit;
    const fixture * real = nullptr;

    float value(int card, int plane, int il, int row, int i) const {
        if (real) return real->kv[plane][il][((size_t) row * heads + card) * width + i];
        // Include both directions of ties-to-even, subnormals, signed zero, and max half.
        static constexpr float edge[] = {
            1.00048828125f, 1.00146484375f, -1.00048828125f, -1.00146484375f,
            0x1p-25f, 0x1.8p-24f, -0.0f, 65504.f,
        };
        if (row < width && i == (row + 3 * il + 7 * plane + 13 * card) % width)
            return edge[(row + il + plane + card) % std::size(edge)];
        const uint32_t pos = static_cast<uint32_t>(first) + row;
        const uint32_t mix = pos * 1664525u + i * 31469u + il * 1607u + plane * 937u + card * 293u;
        return (int(mix % 32749u) - 16374) * 0.0031f;
    }
};

struct card_ring {
    int device;
    hipStream_t stream = nullptr;
    __half * ring[2] = {};
    float * stage[2] = {};
    std::vector<uint16_t> expected[2], actual;
    std::vector<float> local[2];

    explicit card_ring(int id) : device(id), actual(ring_size) {}
    card_ring(const card_ring &) = delete;
    card_ring & operator=(const card_ring &) = delete;

    ~card_ring() {
        (void) hipSetDevice(device);
        if (stream) (void) hipStreamSynchronize(stream);
        for (int plane = 0; plane < 2; ++plane) {
            if (stage[plane]) (void) hipFree(stage[plane]);
            if (ring[plane]) (void) hipFree(ring[plane]);
        }
        if (stream) (void) hipStreamDestroy(stream);
    }

    void init() {
        hip_check(hipSetDevice(device), "select GPU");
        hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
        for (int plane = 0; plane < 2; ++plane) {
            expected[plane].assign(ring_size, sentinel);
            local[plane].resize(ring_size);
            hip_check(hipMalloc(&ring[plane], ring_size * sizeof(__half)), "allocate ring");
            hip_check(hipMalloc(&stage[plane], ring_size * sizeof(float)), "allocate staging");
            hip_check(hipMemsetAsync(ring[plane], 0xa5, ring_size * sizeof(__half), stream), "initialize ring");
        }
    }

    void submit(const operation & op, int card) {
        check(op.first >= 0 && op.staged <= window && op.commit >= 0 && op.commit <= op.staged &&
              (op.commit == 0 || op.first <= std::numeric_limits<int32_t>::max() - (op.commit - 1)),
              "invalid commit range");
        if (op.staged == 0) return;
        hip_check(hipSetDevice(device), "select GPU");
        const size_t elems = (size_t) op.staged * width;
        for (int plane = 0; plane < 2; ++plane) {
            for (int il = 0; il < layers; ++il) {
                auto * host = local[plane].data() + il * layer_size;
                for (int row = 0; row < op.staged; ++row) {
                    for (int i = 0; i < width; ++i) {
                        const float value = op.value(card, plane, il, row, i);
                        host[(size_t) row * width + i] = value;
                        if (row < op.commit) {
                            const int slot = (op.first + row) % window;
                            expected[plane][il * layer_size + (size_t) slot * width + i] = half_bits(value);
                        }
                    }
                }
                hip_check(hipMemcpyAsync(stage[plane] + il * layer_size, host, elems * sizeof(float),
                                         hipMemcpyHostToDevice, stream), "copy staged projection");
            }
        }
        if (op.commit == 0) return;
        for (int il = 0; il < layers; ++il) {
            const size_t offset = il * layer_size;
            q40::df_kv_store<<<op.commit, width, 0, stream>>>(stage[0] + offset, stage[1] + offset,
                ring[0] + offset, ring[1] + offset, op.first);
            hip_check(hipGetLastError(), "launch ring writer");
        }
    }

    void compare(const char * name) {
        hip_check(hipSetDevice(device), "select GPU");
        for (int plane = 0; plane < 2; ++plane) {
            hip_check(hipMemcpyAsync(actual.data(), ring[plane], ring_size * sizeof(uint16_t),
                                     hipMemcpyDeviceToHost, stream), "read cache");
            hip_check(hipStreamSynchronize(stream), "wait for cache");
            const auto match = std::mismatch(actual.begin(), actual.end(), expected[plane].begin());
            if (match.first == actual.end()) continue;
            const size_t index = match.first - actual.begin();
            fprintf(stderr, "%s: HIP %d %c layer %zu slot %zu element %zu: got %04x, expected %04x\n",
                    name, device, plane == 0 ? 'K' : 'V', index / layer_size, index / width % window, index % width,
                    unsigned(*match.first), unsigned(*match.second));
            throw std::runtime_error("FP16 cache differs from CPU reference");
        }
    }
};

} // namespace

int main(int argc, char ** argv) try {
    check(argc == 2, "usage: dflash2_ring hip_context_output_dir");
    const fixture real(argv[1]);
    check(real.rows >= 7, "need at least seven fixture rows");
    check(half_bits(1.00048828125f) == 0x3c00 && half_bits(1.00146484375f) == 0x3c02 &&
          half_bits(0x1p-25f) == 0 && half_bits(0x1.8p-24f) == 2 && half_bits(-0.0f) == 0x8000,
          "host conversion is not IEEE binary16 round-to-nearest-even");
    check(qz_dev_select() == 0 && qz_ncard == heads && qz_virt == 1, "need two physical gfx906 devices");
    card_ring rings[heads] = {card_ring(qz_dev_of(0)), card_ring(qz_dev_of(1))};
    for (auto & ring : rings) ring.init();
    const operation cases[] = {
        {"initial cache", 0, 0, 0},
        {"real projections", 0, real.rows, real.rows, &real},
        {"wrap with rejected tail", window - 2, 7, 4, &real},
        {"full rejection", window + 2, 7, 0, &real},
        {"full window at unaligned start", 3 * window - 1, window, window},
        {"262K wrap", 262142, 8, 3},
        {"1M wrap", 1048574, 8, 4},
        {"last int32 positions", std::numeric_limits<int32_t>::max() - 4, 8, 5},
    };
    for (const auto & op : cases) {
        for (int card = 0; card < heads; ++card) rings[card].submit(op, card);
        for (auto & ring : rings) ring.compare(op.name);
        printf("%s: all slots match on both MI50s (start %d, committed %d/%d)\n",
               op.name, op.first, op.commit, op.staged);
    }
    return 0;
} catch (const std::runtime_error & e) {
    fprintf(stderr, "dflash2_ring: %s\n", e.what());
    return 1;
}
