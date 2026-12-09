ROOT := ../..
ROCM ?= /opt/rocm
# RDNA4 (Radeon RX 9070 family). A space-separated list builds a fat binary.
ARCH ?= gfx1201
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/hip/$(subst $(space),+,$(strip $(ARCH)))
HIPCC := $(ROCM)/bin/hipcc
override CPPFLAGS += -I$(ROOT)/include -I$(ROCM)/include
HIPFLAGS := -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP $(foreach a,$(ARCH),--offload-arch=$(a))
LIBS := -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lhsa-runtime64 -lpthread
OBJECTS := $(addprefix $(BUILD)/,host.o kernels.o stripe.o kvstore.o)
EXAMPLES := $(addprefix $(BUILD)/,read write stripe_io kvstore_check)

.PHONY: all
all: $(BUILD)/libmflashkv_hip.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: %.cpp Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/hip/%.cc Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_hip.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_hip.a
	$(HIPCC) $(LDFLAGS) $(foreach a,$(ARCH),--offload-arch=$(a)) $^ $(LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)
