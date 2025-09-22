# DASP Fixed-Size Matrix Multiplication Benchmark

这个benchmark用于测试DASP库在固定尺寸矩阵乘法上的性能，参照SpinFer的接口设计。

## 测试配置

- **矩阵尺寸**: M=8192, K=29568
- **批次大小**: 1
- **Split K**: 7
- **稀疏度**: 40%, 50%, 60%, 70%

## 快速开始

### 1. 运行完整基准测试（所有稀疏度）

```bash
./run_fixed_size_benchmark.sh
```

### 2. 运行单个测试

```bash
./run_fixed_size_benchmark.sh 8192 29568 1 7 50
```

参数说明：
- `M`: 矩阵行数 (8192)
- `K`: 矩阵列数 (29568) 
- `Batch_size`: 批次大小 (1)
- `Split_K`: Split K参数 (7)
- `Sparsity`: 稀疏度百分比 (40-70)

### 3. 编译单独的benchmark程序

```bash
make benchmark_fixed_size
./benchmark_fixed_size 8192 29568 1 7 50
```

## 输出文件

运行完成后，结果保存在 `results/fixed_size_benchmark/` 目录下：

- `dasp_fixed_size_results.csv`: 原始性能数据
- `output_*.log`: 每个稀疏度的详细日志
- `performance_comparison.pdf/png`: 性能对比图
- `execution_time_comparison.pdf/png`: 执行时间对比图
- `bandwidth_comparison.pdf/png`: 带宽对比图
- `benchmark_summary.txt`: 结果摘要报告

## 性能指标

benchmark会测量以下性能指标：

### DASP性能
- 预处理时间 (ms)
- 执行时间 (ms)
- 总时间 (ms)
- 性能 (GFLOPS)
- 内存带宽 (GB/s)

### cuSPARSE性能
- 预处理时间 (ms)
- 执行时间 (ms)
- 总时间 (ms)
- 性能 (GFLOPS)
- 内存带宽 (GB/s)

### 对比指标
- 加速比 (Speedup)
- GFLOPS比率

## 结果示例

```
Results Summary:
=================
Matrix Size: 8192 x 29568
Batch Size: 1
Split K: 7

Sparsity | DASP GFLOPS | cuSPARSE GFLOPS | Speedup | GFLOPS Ratio
---------|-------------|-----------------|---------|--------------
      40 |       125.4 |           98.7  |   1.27x |         1.27x
      50 |       142.8 |          105.3  |   1.36x |         1.36x
      60 |       158.9 |          112.1  |   1.42x |         1.42x
      70 |       175.2 |          118.6  |   1.48x |         1.48x
```

## 自定义配置

### 修改测试参数

编辑 `run_fixed_size_benchmark.sh` 中的默认参数：

```bash
# 默认参数
DEFAULT_M=8192
DEFAULT_K=29568
DEFAULT_BATCH_SIZE=1
DEFAULT_SPLIT_K=7
DEFAULT_SPARSITIES=(40 50 60 70)
```

### 修改矩阵生成

编辑 `src/benchmark_fixed_size.cu` 中的 `generate_sparse_matrix()` 函数来自定义矩阵生成策略。

## 依赖要求

- CUDA 12.0+
- GCC 12.0+
- cuSPARSE
- cuBLAS
- Python 3 (用于生成图表)
- Matplotlib (用于生成图表)

## 故障排除

### 编译错误
```bash
# 清理并重新编译
make clean
make benchmark_fixed_size
```

### 运行时错误
检查CUDA环境：
```bash
nvidia-smi
nvcc --version
```

### 内存不足
如果遇到内存不足，可以：
1. 减小矩阵尺寸
2. 增加系统内存
3. 使用更小的批次大小

## 与SpinFer的对比

这个benchmark参照了SpinFer的接口设计：

| 特性 | DASP | SpinFer |
|------|------|---------|
| 算法类型 | SpMV | SpMM |
| 数据类型 | half | half |
| 分块策略 | 按行长度 | 按tile+bitmap |
| 主要接口 | `spmv_all()` | `SpMM_SplitK_API_bitmap_v3()` |

## 扩展功能

### 添加新的稀疏度测试
在 `run_fixed_size_benchmark.sh` 中修改：
```bash
DEFAULT_SPARSITIES=(30 40 50 60 70 80 90)
```

### 添加新的矩阵尺寸测试
创建新的测试脚本或修改现有脚本中的参数。

### 添加其他库的对比
在 `src/benchmark_fixed_size.cu` 中添加其他库的测试函数。

