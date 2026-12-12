# quartz: inference engine for two (or four: make tp4) MI50 (gfx906) cards
BIN       ?= build/bin
ROCM_PATH ?= /opt/rocm
HIPCC     ?= $(shell command -v hipcc 2>/dev/null || echo $(ROCM_PATH)/bin/hipcc)
UNI       := third_party/llama-unicode

ARCH    := --offload-arch=gfx906
CXXFLAGS := -O2 -std=c++17 $(ARCH)
INC     := -I quartz -I $(UNI) -I third_party
ENGINE  := quartz/loader.cpp $(wildcard quartz/core/*.cpp) $(wildcard quartz/vision/*.cpp) $(wildcard quartz/arch/*/*.cpp)
UNICODE := $(UNI)/unicode.cpp $(UNI)/unicode-data.cpp
SOURCES := quartz/capi.cpp quartz/tokapi.cpp $(ENGINE) $(UNICODE)
OBJECTS := $(addprefix $(BIN)/obj/,$(SOURCES:.cpp=.o))
DEPS    := $(OBJECTS:.o=.d)
CONFIG  := $(BIN)/obj/build-config

.PHONY: all lib tp4 tp4_tp clean FORCE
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

# True 4-way tensor-parallel build for Qwen4 (Q4_TP=4, Q4_PP=1), into build/tp4_tp.
tp4_tp:
	$(MAKE) BIN=build/tp4_tp CXXFLAGS="$(CXXFLAGS) -DQZ_NC=4 -DQZ_QWEN4_TP4" lib

# Rebuild cached objects if the compiler or flags change in this output directory.
quote = '$(subst ','"'"',$(1))'
write_config = printf '%s\n' $(foreach var,HIPCC CXXFLAGS INC SOURCES,$(call quote,$($(var))))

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

$(BIN)/obj/%.o: %.cpp $(CONFIG) Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(CXXFLAGS) -fPIC $(INC) -MMD -MP -MF $(@:.o=.d) -MT $@ -c $< -o $@

# libquartz: decode, sampling, C API, tokenizer, unicode tables, image encoder (rocBLAS)
$(BIN)/libquartz.so: $(OBJECTS)
	$(HIPCC) $(CXXFLAGS) -shared $^ -lrocblas -o $@

-include $(DEPS)

clean:
	rm -rf build
