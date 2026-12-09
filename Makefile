.DEFAULT_GOAL := help
.PHONY: help cuda cuda-local hip ascend ascend950 all examples target target-hbm test probe clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build the CUDA same-host (no NIC) library and examples"
	@echo "make hip                       Build the AMD HIP library and read/write examples"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target TRANSPORT=verbs    Build the SSD target for CUDA"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target TRANSPORT=local    Build the SSD target for a GPU on the same host"
	@echo "make test                      Run the same-host protocol and the KV block cache tests"
	@echo "make probe                     Build the CPU-only probe of the same-host SSD target"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda cuda-local hip ascend:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make cuda-local', 'make hip' or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
test:
	mkdir -p build/test
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude tests/local_protocol_test.cc -pthread -o build/test/local_protocol_test
	build/test/local_protocol_test
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude tests/kvcache_test.cc -pthread -o build/test/kvcache_test
	build/test/kvcache_test
probe:
	mkdir -p build/test
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude tests/local_host_probe.cc -pthread -o build/test/local_host_probe
clean:
	rm -rf build
