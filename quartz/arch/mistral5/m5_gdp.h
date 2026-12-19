// FP32 compact WY scan for GDP prefill. Included in namespace m5 after R1.
// Each local head has 128 key channels, 64 independent value columns and
// three ordered Householder steps per token. No buffer here is peer-read.
#pragma once
static_assert(order::gdp_prefill == order::kind::wy_f32);
static_assert(STATE == 128 && V == 64 && R == 3 && CONV == 4);

__device__ inline float gdp_silu(float v) { return v / (1.f + ref_vec_exp(-v)); }

// All rows read the old history. A separate launch advances it once after
// the last convolution reader. One wave processes a whole Q, K or V vector.
__global__ void gdp_conv(const activations * rows, const float * history, const float * weight,
                         gdp_input (*out)[HEADS]) {
    static_assert(order::cpu<order::conv, order::rms_sum>);
    const int t = blockIdx.y, h = blockIdx.x % HEADS, r = blockIdx.x / HEADS;
    const bool value = r > R;
    const int offset = value ? QK + ((r-R-1)*HEADS+h)*V : (r*HEADS+h)*STATE;
    float z[2];
    double ss = 0;
    for (int j = 0; j < (value ? 1 : 2); ++j) {
        const int c = offset + threadIdx.x + j*WAVE;
        float a = 0;
        #pragma unroll
        for (int l = 0; l < CONV; ++l) {
            const int s = t+l-(CONV-1);
            const float x = s < 0 ? history[(t+l)*CHANNELS+c] : rows[s].qkv[c];
            a += x * weight[c*CONV+l];
        }
        z[j] = gdp_silu(a);
        if (!value) {
            const float sq = z[j]*z[j];
            #pragma unroll
            for (int i = 0; i < WAVE; ++i) ss += __shfl(sq, i, WAVE);
        }
    }
    if (value) out[t][h].v[r-R-1][threadIdx.x] = z[0];
    else {
        const float scale = 1.f / sqrtf(float(ss / STATE) + 1e-6f / STATE);
        for (int j = 0; j < 2; ++j)
            out[t][h].x[r ? r-1 : R][threadIdx.x + j*WAVE] = (z[j] * scale) * (1.f / sqrtf(float(STATE)));
    }
}

__global__ void gdp_history(const activations * rows, int m, float * history, float * final,
                            int mid, float * checkpoint) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= CHANNELS) return;
    // For a checkpoint close to the chunk start some taps still come
    // from the incoming history. Read them before advancing it.
    if (checkpoint) for (int j = 0; j < CONV-1; ++j) {
        const int t = mid + j - (CONV-1);
        checkpoint[j*CHANNELS+c] = t < 0 ? history[(mid+j)*CHANNELS+c] : rows[t].qkv[c];
    }
    // The fused last chunk leaves the live buffers at P-1 for
    // pcache.take(). Stage the state after the prediction row separately.
    for (int j = 0; j < CONV-1; ++j) {
        const int t = m + j - (CONV-1);
        const float x = t < 0 ? history[(m+j)*CHANNELS+c] : rows[t].qkv[c];
        if (final) {
            final[j*CHANNELS+c] = x;
            history[j*CHANNELS+c] = t < 1 ? history[(m+j-1)*CHANNELS+c] : rows[t-1].qkv[c];
        } else history[j*CHANNELS+c] = x;
    }
}

__global__ void gdp_controls(const activations * rows, int m, const float * dt, const float * a,
                             float minimum, gdp_input (*out)[HEADS]) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, t = i / HEADS, h = i % HEADS;
    if (t >= m) return;
    const float x = rows[t].alpha[h] + dt[h];
    float g = (x > 20.f ? x : ref_log1p(ref_scalar_exp(x))) * a[h];
    if (minimum < 0.f) g = fmaxf(minimum, fminf(g, 0.f));
    out[t][h].decay = ref_scalar_exp(g);
    for (int j = 0; j < R; ++j)
        out[t][h].beta[j] = 1.f / (1.f + ref_scalar_exp(-rows[t].beta[j*HEADS+h]));
}

__global__ void gdp_finish(activations * rows, const float * norm, float eps) {
    const int j = blockIdx.x*V + threadIdx.x;
    auto & b = rows[blockIdx.y];
    const float v = b.output[j] * gdp_silu(b.gate[j]);
    double ss = 0;
    #pragma unroll
    for (int i = 0; i < V; ++i) ss += __shfl(v*v, i, V);
    b.output[j] = (v * (1.f / sqrtf(float(ss / V) + eps))) * norm[j];
}

// For incoming state S, the step innovations are D = U - W S.
// Solve the unit-lower system directly for [W | U]. The coefficient
// from j to i is -beta_i * decay(j,i) * dot(k_i,k_j). Products exclude
// the source token, so no inverse decay or division by zero is needed.
template<int B>
__global__ void gdp_prepare(const gdp_input (*in)[HEADS], int n, wy_tile<B> (*tiles)[HEADS]) {
    constexpr int L = R*B;
    __shared__ float x[L][STATE+V+1], q[B][STATE+1], lower[L][L+1];
    __shared__ float a[B], beta[L], p[B];
    const int h = blockIdx.x, t0 = blockIdx.y*B, tid = threadIdx.x;
    const int len = min(B, n-t0), steps = R*len;
    auto & f = tiles[blockIdx.y][h];
    if (tid < len) a[tid] = in[t0+tid][h].decay;
    if (tid < steps) beta[tid] = in[t0+tid/R][h].beta[tid%R];
    for (int i = tid; i < steps*STATE; i += blockDim.x) {
        const int j = i / STATE, d = i % STATE;
        x[j][d] = in[t0+j/R][h].x[j%R][d];
    }
    for (int i = tid; i < len*STATE; i += blockDim.x)
        q[i/STATE][i%STATE] = in[t0+i/STATE][h].x[R][i%STATE];
    __syncthreads();
    if (tid < len) {
        float prod = 1.f;
        for (int j = 0; j <= tid; ++j) prod *= a[j];
        f.prefix[tid] = p[tid] = prod;
    }
    for (int i = tid; i < steps*STATE; i += blockDim.x) {
        const int j = i / STATE, d = i % STATE;
        float prod = 1.f;
        for (int t = j/R+1; t < len; ++t) prod *= a[t];
        f.kt[j][d] = x[j][d] * prod;
    }
    for (int i = tid; i < (steps+len)*L; i += blockDim.x) {
        const int r = i/L, j = i%L;
        const bool query = r >= steps;
        const int t = query ? r-steps : r/R;
        if (j >= (query ? (t+1)*R : r)) continue;
        const float * v = query ? q[t] : x[r];
        float prod = 1.f;
        for (int k = j/R+1; k <= t; ++k) prod *= a[k];
        float dot[order::wy_chains] = {};
        #pragma unroll 8
        for (int d = 0; d < STATE; ++d) dot[d%2] = fmaf(v[d], x[j][d], dot[d%2]);
        const float g = (dot[0]+dot[1]) * prod;
        if (query) f.qk[j][t] = g;
        else lower[r][j] = -beta[r] * g;
    }
    __syncthreads();
    // Each of the 192 independent right-hand sides belongs to one
    // thread. Recycle its key column for solved W coefficients.
    if (tid < STATE+V) {
        for (int i = 0; i < steps; ++i) {
            float z = tid < STATE ? (beta[i] * p[i/R]) * x[i][tid]
                                  : beta[i] * in[t0+i/R][h].v[i%R][tid-STATE];
            for (int j = 0; j < i; ++j) z = fmaf(lower[i][j], x[j][tid], z);
            x[i][tid] = z;
            if (tid >= STATE) f.u[tid-STATE][i] = z;
        }
    }
    __syncthreads();
    for (int i = tid; i < STATE*4*B; i += blockDim.x) {
        const int d = i/(4*B), col = i%(4*B);
        f.wq[d][col] = col < steps ? x[col][d] : col >= L && col-L < len ? q[col-L][d] : 0.f;
    }
}

// Keep one tile of value columns in registers for the whole prompt.
// Each lane computes a full W or Q dot. Reuse LDS for the decayed
// keys once the group has finished the incoming-state multiplication.
template<int B, int Columns>
__global__ void gdp_scan(const wy_tile<B> (*tiles)[HEADS], int n, int skip, bool flush,
                         float * state, activations * rows, float * final, int group, float * checkpoint) {
    constexpr int L = R*B, T = 4*B;
    __shared__ union alignas(16) { float wq[STATE][4*B]; float kt[L][STATE]; } data;
    __shared__ float s[Columns][STATE], delta[Columns][L+1], qk[L][B];
    static_assert(B == 8 && order::wy_chains == 2);
    const int tid = threadIdx.x, lane = tid%T, c = tid/T;
    const int h = blockIdx.x, v = blockIdx.y*Columns+c;
    float z[STATE/T];
    #pragma unroll
    for (int i = 0; i < STATE/T; ++i) z[i] = state[(h*STATE+i*T+lane)*V+v];
    for (int b = 0; b*B < n; ++b) {
        // Save the incoming state even for a cut partway through this
        // group. On restore its prepared prefix is replayed with the
        // new suffix, in the original WY order.
        if (b == group) {
            #pragma unroll
            for (int i = 0; i < STATE/T; ++i) checkpoint[(h*STATE+i*T+lane)*V+v] = z[i];
        }
        const auto & f = tiles[b][h];
        const int len = min(B, n-b*B), steps = R*len;
        for (int i = tid; i < STATE*B; i += T*Columns)
            ((float4*)data.wq)[i] = ((const float4*)f.wq)[i];
        for (int i = tid; i < steps*B; i += T*Columns)
            if (i%B < len && i/B < (i%B+1)*R) qk[i/B][i%B] = f.qk[i/B][i%B];
        #pragma unroll
        for (int i = 0; i < STATE/T; ++i) s[c][i*T+lane] = z[i];
        __syncthreads();
        float a[order::wy_chains] = {};
        #pragma unroll 16
        for (int d = 0; d < STATE; ++d) a[d%2] = fmaf(data.wq[d][lane], s[c][d], a[d%2]);
        const float dot = a[0]+a[1];
        if (lane < steps) delta[c][lane] = f.u[v][lane] - dot;
        __syncthreads();
        for (int i = tid; i < steps*(STATE/4); i += T*Columns)
            ((float4*)data.kt)[i] = ((const float4*)f.kt)[i];
        if (lane >= L && lane < L+len) {
            const int t = lane-L, row = b*B+t-skip;
            float y = f.prefix[t] * dot;
            for (int j = 0; j < (t+1)*R; ++j) y = fmaf(qk[j][t], delta[c][j], y);
            if (row >= 0) rows[row].output[h*V+v] = y * (1.f / sqrtf(float(STATE)));
        }
        __syncthreads();
        // The P-1 checkpoint has the complete groups before the last
        // one, plus that group's prepared inputs except its last row.
        if (final && b*B+len == n) {
            #pragma unroll
            for (int i = 0; i < STATE/T; ++i) state[(h*STATE+i*T+lane)*V+v] = z[i];
        }
        if (flush || len == B) {
            const float scale = f.prefix[len-1];
            #pragma unroll
            for (int i = 0; i < STATE/T; ++i) z[i] *= scale;
            #pragma unroll 4
            for (int j = 0; j < steps; ++j) {
                const float u = delta[c][j];
                #pragma unroll
                for (int i = 0; i < STATE/T; ++i) z[i] = fmaf(data.kt[j][i*T+lane], u, z[i]);
            }
        }
        __syncthreads();
    }
    if (final) state = final;
    #pragma unroll
    for (int i = 0; i < STATE/T; ++i) state[(h*STATE+i*T+lane)*V+v] = z[i];
}

inline void fast_gdp(engine_card & k, const ref_layer & l, const hparams & hp, int m, int skip, bool last,
                     bool stage = false, int mid = -1) {
    const int n = m + skip;
    const int slot = int(l.pending - k.tails);
    if (m) {
        gdp_conv<<<dim3((1+2*R)*HEADS, m), WAVE>>>(k.rows, l.history, l.conv, k.gdp_rows+skip);
        gdp_history<<<(CHANNELS+255)/256, 256>>>(k.rows, m, l.history, stage ? k.final_history[slot] : nullptr,
                                                mid, mid >= 0 ? k.mid_history[slot] : nullptr);
        gdp_controls<<<(m*HEADS+255)/256, 256>>>(k.rows, m, l.dt, l.a, hp.ssm_decay_min, k.gdp_rows+skip);
    }
    if (!n) return;
    gdp_prepare<WY><<<dim3(HEADS, (n+WY-1)/WY), 256>>>(k.gdp_rows, n, k.wy);
    constexpr int columns = 16, lanes = 4*WY;
    gdp_scan<WY, columns><<<dim3(HEADS, V/columns), lanes*columns>>>(
        k.wy, n, skip, last, l.state, k.rows, stage ? k.final_state[slot] : nullptr,
        mid >= 0 ? (skip+mid)/WY : -1, mid >= 0 ? k.mid_state[slot] : nullptr);
    if (m) gdp_finish<<<dim3(HEADS, m), V>>>(k.rows, l.norm, hp.rms_eps);
}

// Preserve only the scan output across replay. The reference has its
// own state/history and consumes the same unmodified projections.
__global__ void gdp_copy_outputs(activations * rows, bool restore) {
    const int i = blockIdx.x*V + threadIdx.x;
    auto & row = rows[blockIdx.y];
    if (restore) row.output[i] = row.saved_gdp[i];
    else row.saved_gdp[i] = row.output[i];
}

__global__ void gdp_compare(activations * rows, int m, const float * state, const float * history,
                            const float * reference, int * error) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m*VO + NS + NH) return;
    const float x = i < m*VO ? rows[i/VO].saved_gdp[i%VO] : i < m*VO+NS ? state[i-m*VO] : history[i-m*VO-NS];
    const float y = i < m*VO ? rows[i/VO].output[i%VO] : reference[i-m*VO];
    if (__float_as_uint(x) != __float_as_uint(y)) atomicMin(error, i);
}

inline ref_layer gdp_snapshot(engine_card & k, ref_layer l) {
    ref_check(hipMemcpyAsync(k.gdp_snapshot, l.state, NS*sizeof(float), hipMemcpyDeviceToDevice), "snapshot state");
    ref_check(hipMemcpyAsync(k.gdp_snapshot+NS, l.history, NH*sizeof(float), hipMemcpyDeviceToDevice), "snapshot history");
    l.state = k.gdp_snapshot;
    l.history = k.gdp_snapshot+NS;
    return l;
}
