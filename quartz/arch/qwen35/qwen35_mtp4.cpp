#ifndef QZ_XCHECK
#include "qwen35_mtp_compile.h"

template __global__ void q35::qz_mtp<4>(qz_barrier_state *, q35::qz_trunk_args, const int *);
#endif
