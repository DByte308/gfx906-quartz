#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/nc.h"
#include "gguf.h"
#include "kernels/gemv.h"
#include "kernels/xchg.h"

namespace q35 {

#include "qwen35_hparams.h"

#define QZ_MTP_KERNELS_ONLY
#include "qwen35_device.hip"
#undef QZ_MTP_KERNELS_ONLY

#include "qwen35_mtp.hip"

} // namespace q35
