// Kernels of the image encoder (m5_vision.h). Included inside namespace m5.
// Every row count is padded to a GEMM tile, so the panels need no edge cases.
#pragma once
#pragma clang fp contract(off)

namespace vit {
constexpr int WIDTH = 2048, HIDDEN = 6144, HEADS = 16, HDIM = 128;
constexpr int PATCH = 14, MERGE = 2;
constexpr int PIXELS = 3*PATCH*PATCH, PIXELS_PAD = 608;   // K is a multiple of 32
constexpr int CARDS = QZ_NC, CARD_HEADS = HEADS/CARDS, CARD_WIDTH = WIDTH/CARDS, CARD_HIDDEN = HIDDEN/CARDS;
constexpr int TILE_M = 64, TILE_N = 128, STEP = 32;
static_assert(CARD_HEADS*HDIM == CARD_WIDTH && CARD_WIDTH%TILE_N == 0 && CARD_HIDDEN%256 == 0);
constexpr float SOFT = 32768.f;   // probabilities are stored scaled, above the FP16 subnormals

// C[m][n] = sum over k of A[m][k] W[n][k], times scale[m] if given. One launch per
// batch entry (z), whose panels lie a_z, w_z, c_z and s_z elements apart.
struct product {
    const __half * a; size_t lda, a_z;
    const __half * w; size_t ldw, w_z;
    void * c;         size_t ldc, c_z;
    const float * scale; size_t s_z;
    float by;
    int k;
};

// 256 threads, 4 x 8 outputs each: one FP32 chain of v_dot2_f32_f16 per output. A step
// stages 32 columns of both panels while the next ones load.
template<class Out>
__global__ void __launch_bounds__(256) gemm(product g) {
    __shared__ __align__(16) unsigned sa[STEP/2][TILE_M], sw[STEP/2][TILE_N];
    const int tid = threadIdx.x, z = blockIdx.z;
    const int m0 = blockIdx.x*TILE_M, n0 = blockIdx.y*TILE_N;
    // loads: 8 columns of one A row and of two W rows
    const int part = tid & 3, row = tid >> 2;
    const __half * a  = qz_gp(g.a) + z*g.a_z + size_t(m0+row)*g.lda + part*8;
    const __half * w0 = qz_gp(g.w) + z*g.w_z + size_t(n0+row)*g.ldw + part*8;
    const __half * w1 = w0 + TILE_M*g.ldw;
    const int tm = (tid >> 4)*4, tn = (tid & 15)*8;
    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    uint4 va = *(const uint4 *)qz_gp(a), v0 = *(const uint4 *)qz_gp(w0), v1 = *(const uint4 *)qz_gp(w1);
    #pragma unroll 1
    for (int k = 0; k < g.k; k += STEP) {
        const int p = part*4;
        sa[p][row] = va.x; sa[p+1][row] = va.y; sa[p+2][row] = va.z; sa[p+3][row] = va.w;
        sw[p][row] = v0.x; sw[p+1][row] = v0.y; sw[p+2][row] = v0.z; sw[p+3][row] = v0.w;
        sw[p][row+TILE_M] = v1.x; sw[p+1][row+TILE_M] = v1.y;
        sw[p+2][row+TILE_M] = v1.z; sw[p+3][row+TILE_M] = v1.w;
        __syncthreads();
        if (k+STEP < g.k) {
            va = *(const uint4 *)qz_gp(a+k+STEP);
            v0 = *(const uint4 *)qz_gp(w0+k+STEP);
            v1 = *(const uint4 *)qz_gp(w1+k+STEP);
        }
        #pragma unroll 1
        for (int q = 0; q < STEP/2; ++q) {
            const uint4 x = *(const uint4 *)&sa[q][tm];
            const uint4 y0 = *(const uint4 *)&sw[q][tn], y1 = *(const uint4 *)&sw[q][tn+4];
            const unsigned xs[4] = {x.x, x.y, x.z, x.w};
            const unsigned ys[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc[i][j]) : "v"(xs[i]), "v"(ys[j]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0+tm+i;
        const float s = g.scale ? qz_gp(g.scale)[z*g.s_z + m] * g.by : g.by;
        Out * c = qz_gp((Out *)g.c) + z*g.c_z + size_t(m)*g.ldc + n0+tn;
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = Out(acc[i][j]*s);
    }
}

__global__ void __launch_bounds__(256) to_half(const float * src, __half * dst, size_t n) {
    const size_t i = size_t(blockIdx.x)*256 + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__device__ __forceinline__ float row_sum(float q, float (&red)[4]) {
    q = qz_wsum(q);
    if (!(threadIdx.x & 63)) red[threadIdx.x >> 6] = q;
    __syncthreads();
    return (red[0]+red[1]) + (red[2]+red[3]);
}

__device__ __forceinline__ float row_max(float m, float (&red)[4]) {
    #pragma unroll
    for (int off = 32; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 64));
    if (!(threadIdx.x & 63)) red[threadIdx.x >> 6] = m;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

// out = RMSNorm(x) * w, after x += a + b if there are partial sums to add. All cards
// add them in the same order, so their copies of x stay equal.
template<class Out>
__global__ void __launch_bounds__(256) add_norm(float * x, const float * a, const float * b,
                                                const float * w, float eps, Out * out) {
    __shared__ float red[4];
    const size_t at = size_t(blockIdx.x)*WIDTH;
    constexpr int N = WIDTH/256;
    float v[N], q = 0.f;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const size_t j = at + i*256 + threadIdx.x;
        v[i] = x[j];
        if (a) { v[i] += a[j] + b[j]; x[j] = v[i]; }
        q = fmaf(v[i], v[i], q);
    }
    const float inv = rsqrtf(row_sum(q, red)*(1.f/WIDTH) + eps);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = i*256 + threadIdx.x;
        out[at+j] = Out(v[i]*inv*w[j]);
    }
}

// wide[row][q, k, v] to FP16: rotated q and k in qk[row][2][CARD_WIDTH], and v by column in
// vt[head][HDIM][pad]. The rotation pairs neighbours: pairs 0-31 of a head turn with the patch's line, 32-63
// with its column. Rows past the image become zero.
__global__ void __launch_bounds__(256) rotate(const float * wide, __half * qk, __half * vt, const float2 * turns,
                                              int rows, int pad, int across) {
    const int r = blockIdx.x;
    const float * p = wide + size_t(r)*3*CARD_WIDTH;
    __half * o = qk + size_t(r)*2*CARD_WIDTH;
    for (int i = threadIdx.x; i < CARD_WIDTH/2; i += 256) {
        const int pair = i % (HDIM/2), head = i / (HDIM/2);
        float q0 = 0, q1 = 0, k0 = 0, k1 = 0, v0 = 0, v1 = 0;
        if (r < rows) {
            const float2 t = turns[(pair < HDIM/4 ? r/across : r%across)*(HDIM/2) + pair];
            const float a = p[2*i], b = p[2*i+1], c = p[CARD_WIDTH+2*i], d = p[CARD_WIDTH+2*i+1];
            q0 = a*t.x - b*t.y; q1 = a*t.y + b*t.x;
            k0 = c*t.x - d*t.y; k1 = c*t.y + d*t.x;
            v0 = p[2*CARD_WIDTH+2*i]; v1 = p[2*CARD_WIDTH+2*i+1];
        }
        o[2*i] = __float2half(q0); o[2*i+1] = __float2half(q1);
        o[CARD_WIDTH+2*i] = __float2half(k0); o[CARD_WIDTH+2*i+1] = __float2half(k1);
        __half * v = vt + (size_t(head)*HDIM + 2*pair)*pad + r;
        v[0] = __float2half(v0); v[pad] = __float2half(v1);
    }
}

// One row of scores to probabilities times SOFT, zero past the image. The sum goes to scale.
__global__ void __launch_bounds__(256) softmax(const float * s, __half * p, float * scale,
                                               int rows, int pad) {
    __shared__ float red[4];
    const size_t at = size_t(blockIdx.x)*pad;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < rows; j += 256) m = fmaxf(m, s[at+j]);
    m = row_max(m, red);
    __syncthreads();     // red is used again
    float sum = 0.f;
    for (int j = threadIdx.x; j < pad; j += 256) {
        const float e = j < rows ? expf(s[at+j]-m) : 0.f;
        sum += e;
        p[at+j] = __float2half(e*SOFT);
    }
    sum = row_sum(sum, red);
    if (!threadIdx.x) scale[blockIdx.x] = 1.f/(sum*SOFT);
}

// h[row][gate, up] to silu(gate) * up. Real images reach 62,000, near the end of FP16, so
// each row is stored over a power of two, which goes to scale.
__global__ void __launch_bounds__(256) swiglu(const float * h, __half * out, float * scale) {
    __shared__ float red[4];
    const float * p = h + size_t(blockIdx.x)*2*CARD_HIDDEN;
    constexpr int N = CARD_HIDDEN/256;
    float v[N], m = 0.f;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const float g = p[i*256+threadIdx.x];
        v[i] = g/(1.f+expf(-g)) * p[CARD_HIDDEN+i*256+threadIdx.x];
        m = fmaxf(m, fabsf(v[i]));
    }
    m = row_max(m, red);
    const int e = m > 0.f ? 14 - ilogbf(m) : 0;      // the largest is in [2^14, 2^15)
    #pragma unroll
    for (int i = 0; i < N; ++i)
        out[size_t(blockIdx.x)*CARD_HIDDEN + i*256+threadIdx.x] = __float2half(ldexpf(v[i], e));
    if (!threadIdx.x) scale[blockIdx.x] = ldexpf(1.f, -e);
}

__global__ void __launch_bounds__(256) gelu(const float * h, __half * out, size_t n) {
    const size_t i = size_t(blockIdx.x)*256 + threadIdx.x;
    if (i >= n) return;
    const float v = h[i];
    out[i] = __float2half(.5f*v*(1.f + tanhf(0.79788456080286535588f*v*(1.f + 0.044715f*v*v))));
}

// 2 x 2 patches to one row, column d*4 + dy*2 + dx
__global__ void __launch_bounds__(256) unfold(const __half * x, __half * out, int across) {
    const int t = blockIdx.x, nx = across/MERGE, y = t/nx*MERGE, c = t%nx*MERGE;
    for (int e = threadIdx.x; e < 4*WIDTH; e += 256)
        out[size_t(t)*4*WIDTH + e] = x[(size_t(y + (e>>1&1))*across + c + (e&1))*WIDTH + (e>>2)];
}
} // namespace vit
