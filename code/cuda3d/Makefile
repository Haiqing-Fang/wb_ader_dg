NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
NVCCFLAGS := -O3 -arch=sm_80 -std=c++17 -Xcompiler "-Wall -Wextra -O3 -fopenmp" -Iinclude

TARGET    := wb_ader3d_gpu
SRCS      := src/main.cu src/kernels3d.cu
HEADERS   := include/dg_basis3d.hpp include/mesh3d.hpp include/solver3d.cuh

all: $(TARGET)

$(TARGET): $(SRCS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all clean
