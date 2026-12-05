// Everything the qwen4 headers include from outside the arch, at global scope: the
// system, HIP and shared quartz headers. The arch's TUs include this first, then
// their own headers inside namespace q40, where the include guards make the nested
// includes no-ops, so no qwen4 symbol can collide with another arch's in libquartz.so.
// vision/qwen3vl.h joins in phase 7, when the Qwen4 mmproj encoder is known.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <rocprim/block/block_radix_sort.hpp>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "arch.h"
#include "core/cards.h"
#include "core/env.h"
#include "core/nc.h"
#include "core/prefix_cache.h"
#include "core/sampler.h"
#include "core/seq_store.h"
#include "core/seq_swap.h"
#include "core/seq_rows.h"
#include "kernels/gemv.h"
#include "kernels/dev.h"
#include "kernels/pf_gemm.h"
#include "kernels/topk.h"
#include "kernels/xchg.h"
#include "loader.h"
#include "gguf.h"
#include "preflight.h"
