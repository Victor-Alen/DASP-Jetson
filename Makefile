#compilers
NVCC = /usr/local/cuda-12.6/bin/nvcc
# /usr/local/cuda-12.0/bin/nvcc
GCC = /home/victor/anaconda3/envs/dasp/bin/gcc
# /usr/local/gcc-12.2/bin/gcc
GENCODE_FLAGS = -gencode arch=compute_87,code=sm_87

NVCCVERSION = $(shell $(NVCC) --version | grep release | sed -n -E 's/.* ([0-9]+\.[0-9]+).*/\1/p')
GCC_BIN_DIR = $(shell dirname ${GCC})
GCCVERSION = $(shell ${GCC} --version | grep ^gcc | sed 's/^.* //g')

NVCC_FLAGS = -O3 -ccbin $(GCC_BIN_DIR) -m64 $(GENCODE_FLAGS)

CUDA_LIBS = -lcusparse -lcublas
LIBS =  -lineinfo $(CUDA_LIBS)

#options
OPTIONS = -Xcompiler -fopenmp-simd

REQUIRED_VERSION = 12.0

all: check_version double half benchmark_fixed_size

check_version:
	@echo "Checking NVCC version: $(NVCCVERSION) >= $(REQUIRED_VERSION)"
	@echo "Checking GCC version: $(GCCVERSION) >= $(REQUIRED_VERSION)"
	@echo "Version check passed"

double:
	$(NVCC) $(NVCC_FLAGS) src/main_f64.cu -o spmv_double  -D f64 $(OPTIONS) $(LIBS) 

half:
	$(NVCC) $(NVCC_FLAGS) src/main_f16.cu -o spmv_half $(OPTIONS) $(LIBS) 

benchmark_fixed_size:
	$(NVCC) $(NVCC_FLAGS) src/benchmark_fixed_size.cu -o benchmark_fixed_size $(OPTIONS) $(LIBS) -std=c++14

simple_test:
	$(NVCC) $(NVCC_FLAGS) src/simple_test.cu -o simple_test $(OPTIONS) $(LIBS) -std=c++14

clean:
	rm -rf spmv_double
	rm -rf spmv_half
	rm -rf benchmark_fixed_size