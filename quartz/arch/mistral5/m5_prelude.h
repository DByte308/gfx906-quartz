// Shared and system headers stay at global scope, outside namespace m5.
#pragma once

#include <hip/hip_fp16.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "arch.h"
#include "gguf.h"
#include "core/cards.h"
#include "core/nc.h"
#include "core/seq_rows.h"
#include "core/sampler.h"
#include "core/spec_accept.h"
#include "loader.h"
#include "preflight.h"
#include "stb/stb_image.h"   // implementation in vision/qwen3vl.cpp
#include "vision/mtmd_client.h"

#include "m5_order.h"
