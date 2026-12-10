# Quick builds without CMake. Override the GPU target with e.g. `make ARCH=sm_80`.
NVCC   ?= nvcc
ARCH   ?= sm_75
CXX    ?= g++
NVFLAGS = -O3 -std=c++17 -lineinfo -arch=$(ARCH) -Iinclude -Icsrc

.PHONY: all lib example cputest torch clean

all: lib example

lib: build/libwarpgate.so

build/libwarpgate.so: csrc/warpgate_kernels.cu csrc/warpgate_core.h include/warpgate_cuda.h include/warpgate_format.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC,-fvisibility=hidden -shared -o $@ $<

example: build/warpgate_capi_example

build/warpgate_capi_example: examples/capi_roundtrip.cu build/libwarpgate.so
	$(NVCC) $(NVFLAGS) -o $@ $< -Lbuild -lwarpgate -Xlinker -rpath,'$$ORIGIN'

# CPU-only verification of the shared bit-level core + numpy reference (no GPU needed)
cputest:
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Iinclude -Icsrc -o build/core_harness tests/cpu/core_harness.cpp
	./build/core_harness selftest
	python3 tests/cpu/test_reference_cpu.py build/core_harness

torch:
	pip install --no-build-isolation -v .

clean:
	rm -rf build dist *.egg-info warpgate_torch/_C*.so
