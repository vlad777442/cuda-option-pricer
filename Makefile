# RTX A4500 = Ampere GA102 = sm_86.  Override with: make ARCH=sm_80 (A100)
NVCC ?= nvcc
ARCH ?= sm_86
CXX  ?= g++

# -lineinfo maps SASS back to source lines in Nsight Compute (no runtime cost).
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler "-O3 -march=native -pthread"
ifeq ($(FAST),1)
  # Experiment: fast intrinsics (__expf, __logf, flush-to-zero). Check accuracy afterwards.
  NVCCFLAGS += --use_fast_math
endif

HEADERS = $(wildcard common/*.h cpu/*.h bench/*.h bench/*.cuh kernels/*.cuh)

all: pricer cpu_test

pricer: main.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) main.cu -o $@ -lcurand

cpu_test: tests/cpu_test.cpp cpu/reference.h common/params.h
	$(CXX) -O3 -std=c++17 -march=native -pthread tests/cpu_test.cpp -o $@

# Register/shared-memory usage and spills per kernel. Useful for occupancy questions.
resources: main.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v main.cu -o pricer -lcurand 2>&1 | grep -E "Compiling|registers|spill"

# Dump SASS, e.g. to check that the FP32 path has no double-precision instructions.
sass: pricer
	cuobjdump -sass pricer > pricer.sass && echo "wrote pricer.sass"

clean:
	rm -f pricer cpu_test pricer.sass

.PHONY: all clean resources sass
