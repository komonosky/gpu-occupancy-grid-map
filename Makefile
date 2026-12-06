NVCC ?= nvcc

# Match the compiler settings used for the CPU/GPU comparison benchmarks.
NVCCFLAGS ?= -O2 -std=c++17 --fmad=false -Xcompiler=-ffp-contract=off

TARGET := occupancy_gpu
SOURCES := gpu_world.cpp kernel.cu
HEADERS := kernel.h point2d.h

.DEFAULT_GOAL := all
.PHONY: all run clean
.DELETE_ON_ERROR:

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS) $(lastword $(MAKEFILE_LIST))
	$(NVCC) $(NVCCFLAGS) $(SOURCES) -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	$(RM) -- $(TARGET)
