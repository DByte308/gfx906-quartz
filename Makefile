# quartz: inference engine for two (or four: make tp4) MI50 (gfx906) cards
BIN       ?= build/bin
ROCM_PATH ?= /opt/rocm
HIPCC     ?= $(shell command -v hipcc 2>/dev/null || echo $(ROCM_PATH)/bin/hipcc)
UNI       := third_party/llama-unicode

ARCH    := --offload-arch=gfx906
CXXFLAGS := -O2 -std=c++17 $(ARCH)
INC     := -I quartz -I $(UNI) -I third_party
# Optional structured output. Only an enabled build can fetch dependencies.
# Remake the included marker before expanding the source globs on a clean tree.
.DEFAULT_GOAL := all
XGRAMMAR ?= 0
XG_REV := 8f9a1279fdbed47739bd75b4099d1d059a1ce3e0
XG := build/xgrammar-$(XG_REV)
ifeq ($(XGRAMMAR),1)
INC += -DQZ_XGRAMMAR
ifneq ($(MAKECMDGOALS),clean)
$(XG)/ready.mk:
	@mkdir -p build
	@set -eu; dir=$$(mktemp -d build/xgrammar.XXXXXXXX); \
	trap 'rm -rf "$$dir"' EXIT; \
	git init -q "$$dir"; \
	git -C "$$dir" fetch --depth=1 https://github.com/mlc-ai/xgrammar.git $(XG_REV); \
	git -C "$$dir" checkout -q --detach $(XG_REV); \
	git -C "$$dir" submodule update --init --depth=1 3rdparty/dlpack; \
	touch "$$dir/ready.mk"; mv -T "$$dir" "$(XG)" || test -f "$@"
include $(XG)/ready.mk
endif
# XGrammar is plain C++, without a device pass or TVM bindings.
XG_CXX  ?= $(firstword $(wildcard $(ROCM_PATH)/llvm/bin/clang++ $(ROCM_PATH)/lib/llvm/bin/clang++) c++)
XG_INC  := -I $(XG)/include -I $(XG)/3rdparty/picojson -I $(XG)/3rdparty/dlpack/include
XG_DEF  := -DXGRAMMAR_LOG_CUSTOMIZE=1 -DXGRAMMAR_ENABLE_CPPTRACE=0
XG_SRC  := $(wildcard $(XG)/cpp/*.cc) $(wildcard $(XG)/cpp/support/*.cc) $(wildcard $(XG)/cpp/converter_ext/*.cc)
endif
ENGINE  := quartz/loader.cpp $(wildcard quartz/core/*.cpp) $(wildcard quartz/vision/*.cpp) $(wildcard quartz/arch/*/*.cpp)
UNICODE := $(UNI)/unicode.cpp $(UNI)/unicode-data.cpp
SOURCES := quartz/capi.cpp quartz/tokapi.cpp $(ENGINE) $(UNICODE)
ifneq ($(XGRAMMAR),1)
SOURCES := $(filter-out quartz/core/schema.cpp,$(SOURCES))
endif
XG_CPP  := quartz/core/schema.cpp
OBJECTS := $(addprefix $(BIN)/obj/,$(SOURCES:.cpp=.o) $(XG_SRC:.cc=.o))
DEPS    := $(OBJECTS:.o=.d)
CONFIG  := $(BIN)/obj/build-config

.PHONY: all lib tp4 tp4_tp kvq8 tp4-kvq8 mtmd clean FORCE
.DELETE_ON_ERROR:
all: lib
lib: $(BIN)/libquartz.so

# the 4-card library (QZ_TP=4): the arch code built for four cards, into build/tp4.
# XCHECK=1: the fan-out check build (core/xcheck.h), into build/tp4chk
ifeq ($(XCHECK),1)
tp4:
	$(MAKE) BIN=build/tp4chk CXXFLAGS="$(CXXFLAGS) -DQZ_NC=4 -DQZ_XCHECK" lib
else
tp4:
	$(MAKE) BIN=build/tp4 CXXFLAGS="$(CXXFLAGS) -DQZ_NC=4" lib
endif

# Qwen4 with a Q8_0 attention KV cache (half the KV memory), into build/kvq8 (two cards) and
# build/tp4-kvq8 (four)
kvq8:
	$(MAKE) BIN=build/kvq8 CXXFLAGS="$(CXXFLAGS) -DQZ_QWEN4_KV_Q8" lib
tp4-kvq8:
	$(MAKE) BIN=build/tp4-kvq8 CXXFLAGS="$(CXXFLAGS) -DQZ_NC=4 -DQZ_QWEN4_KV_Q8" lib

# Qwen4 on four cards as one 4-way tensor-parallel group (Q4_TP 4, no stages), into build/tp4_tp
tp4_tp:
	$(MAKE) BIN=build/tp4_tp CXXFLAGS="$(CXXFLAGS) -DQZ_NC=4 -DQZ_QWEN4_TP4" lib

# NemoChonk's image encoder: a separate CPU program over llama.cpp's libmtmd, which is
# fetched into build/ (or point LLAMA_CPP at a checkout of that commit)
LLAMA_CPP ?= build/llama.cpp
LLAMA_REV := d3b8b1d7ade42f50a92ff964f469385b182dc79b
mtmd:
	@[ -d $(LLAMA_CPP) ] || { git init -q $(LLAMA_CPP) && \
		git -C $(LLAMA_CPP) fetch --depth 1 https://github.com/ggml-org/llama.cpp $(LLAMA_REV) && \
		git -C $(LLAMA_CPP) checkout -q --detach FETCH_HEAD; } || { rm -rf $(LLAMA_CPP); exit 1; }
	cmake -S helpers/mtmd -B build/mtmd/cmake -DLLAMA_CPP=$(abspath $(LLAMA_CPP)) -DCMAKE_BUILD_TYPE=Release
	cmake --build build/mtmd/cmake --target quartz-mtmd -j $(shell nproc)
	cp build/mtmd/cmake/quartz-mtmd build/mtmd/quartz-mtmd

# Structured output on the CPU, with a real vocabulary (tests/schema.cpp)
ifeq ($(XGRAMMAR),1)
SCHEMA_TEST := tests/schema.cpp quartz/core/schema.cpp quartz/tokapi.cpp $(UNICODE) $(XG_SRC)
build/schema_test: $(SCHEMA_TEST:%=build/schema_obj/%.o)
	$(XG_CXX) $^ -lpthread -o $@
build/schema_obj/%.o: %
	@mkdir -p $(@D)
	$(XG_CXX) -O2 -std=c++17 $(XG_DEF) $(INC) $(XG_INC) -MMD -MP -c $< -o $@
-include $(SCHEMA_TEST:%=build/schema_obj/%.d)
else
.PHONY: build/schema_test
build/schema_test:
	$(MAKE) XGRAMMAR=1 $@
endif

# Rebuild cached objects if the compiler or flags change in this output directory.
quote = '$(subst ','"'"',$(1))'
write_config = printf '%s\n' $(foreach var,HIPCC CXXFLAGS INC SOURCES XG_CXX XG_SRC,$(call quote,$($(var))))

ifeq ($(shell $(write_config) | cmp -s - "$(CONFIG)" && echo match),)
$(CONFIG): FORCE
endif
$(CONFIG):
	@mkdir -p $(@D)
	@$(write_config) > $@.tmp && mv -f $@.tmp $@

# The Qwen4 decode kernels read and write the same buffers through different types (int8
# activations as uint4 / unsigned int, floats as float4): with strict aliasing the optimizer
# may reorder those accesses, and q4_verify<3, sparse> computed wrong rows in some layouts
# (deterministic, layout dependent: QZ_Q4_MSCHK T3 differed from T2).
$(BIN)/obj/quartz/arch/qwen4/%.o: override CXXFLAGS += -fno-strict-aliasing
$(BIN)/obj/quartz/arch/mistral5/%.o: override CXXFLAGS += -fno-strict-aliasing
$(BIN)/obj/quartz/arch/agnes/%.o: override CXXFLAGS += -fno-strict-aliasing

XG_BUILD = @mkdir -p $(@D) && $(XG_CXX) -O2 -std=c++17 -fPIC $(XG_DEF) $(INC) $(XG_INC) \
	-MMD -MP -MF $(@:.o=.d) -MT $@ -c $< -o $@
$(XG_CPP:%.cpp=$(BIN)/obj/%.o): $(BIN)/obj/%.o: %.cpp $(CONFIG) Makefile
	$(XG_BUILD)
$(BIN)/obj/$(XG)/%.o: $(XG)/%.cc $(CONFIG) Makefile
	$(XG_BUILD)

$(BIN)/obj/%.o: %.cpp $(CONFIG) Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(CXXFLAGS) -fPIC $(INC) -MMD -MP -MF $(@:.o=.d) -MT $@ -c $< -o $@

# libquartz: decode, sampling, C API, tokenizer, unicode tables, image encoder (rocBLAS)
$(BIN)/libquartz.so: $(OBJECTS)
	$(HIPCC) $(CXXFLAGS) -shared $^ -lrocblas -o $@

-include $(DEPS)

clean:
	rm -rf build
