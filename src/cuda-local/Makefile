ROOT := ../..
CUDA ?= /usr/local/cuda
# Any GPU architecture works. "native" targets the GPUs in the build machine.
ARCH ?= native
BUILD ?= $(ROOT)/build/cuda-local
# Honor caller overrides while using g++ for the default C++ compiler.
ifeq ($(origin CXX),default)
CXX := g++
endif
NVCC := $(CUDA)/bin/nvcc
override CPPFLAGS += -I$(ROOT)/include -I$(CUDA)/include
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
NVFLAGS := -std=c++17 -O2 -arch=$(ARCH) -ccbin $(CXX) -Xcompiler=-Wall,-Wextra,-fPIC
LIBS := -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lcuda -lpthread
OBJECTS := $(addprefix $(BUILD)/,host.o kernels.o stripe.o kvstore.o)
EXAMPLES := $(addprefix $(BUILD)/,read write stripe_io kvstore_check)

.PHONY: all
all: $(BUILD)/libmflashkv_cuda_local.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.cu Makefile | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/cuda-local/%.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_cuda_local.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_cuda_local.a
	$(CXX) $(LDFLAGS) $^ $(LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)
