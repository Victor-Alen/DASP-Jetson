#!/bin/bash

# DASP Fixed-Size Matrix Multiplication Benchmark Script
# 测试固定尺寸矩阵乘法的性能

# 配置参数
M=29568
K=8192
BATCH_SIZE=1
SPLIT_K=7
SPARSITIES=(1 5 10 20 30 )

# 编译benchmark程序
echo "Compiling benchmark program..."
cd ..
make clean
make benchmark_fixed_size

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi

echo "Compilation successful!"
echo ""

# 创建结果目录
mkdir -p results/fixed_size_benchmark
cd results/fixed_size_benchmark

# 创建结果文件
RESULT_FILE="dasp_fixed_size_results.csv"
echo "M,K,Batch_Size,Split_K,Sparsity,DASP_Pre_Time,DASP_Exec_Time,DASP_Total_Time,DASP_GFLOPS,DASP_Bandwidth,cuSPARSE_Pre_Time,cuSPARSE_Exec_Time,cuSPARSE_Total_Time,cuSPARSE_GFLOPS,cuSPARSE_Bandwidth,Speedup,GFLOPS_Ratio" > $RESULT_FILE

echo "Starting benchmark tests..."
echo "Matrix Size: ${M} x ${K}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Split K: ${SPLIT_K}"
echo "Sparsities: ${SPARSITIES[@]}"
echo ""

# 运行测试
for sparsity in "${SPARSITIES[@]}"; do
    echo "=========================================="
    echo "Testing with ${sparsity}% sparsity..."
    echo "=========================================="
    
    # 运行benchmark并捕获输出
    ../../benchmark_fixed_size $M $K $BATCH_SIZE $SPLIT_K $sparsity > "output_${sparsity}.log" 2>&1
    
    # 从输出中提取性能数据（在对应结果区块内解析）
    dasp_pre=$(awk '/^DASP Results:/{f=1;next} f && /Preprocessing time:/{print $3; f=0}' "output_${sparsity}.log")
    dasp_exec=$(awk '/^DASP Results:/{f=1;next} f && /Execution time:/{print $3; f=0}' "output_${sparsity}.log")
    dasp_total=$(awk '/^DASP Results:/{f=1;next} f && /Total time:/{print $3; f=0}' "output_${sparsity}.log")
    dasp_gflops=$(awk '/^DASP Results:/{f=1;next} f && /Performance:/{print $2; f=0}' "output_${sparsity}.log")
    dasp_bandwidth=$(awk '/^DASP Results:/{f=1;next} f && /Bandwidth:/{print $2; f=0}' "output_${sparsity}.log")

    cu_pre=$(awk '/^cuSPARSE Results:/{f=1;next} f && /Preprocessing time:/{print $3; f=0}' "output_${sparsity}.log")
    cu_exec=$(awk '/^cuSPARSE Results:/{f=1;next} f && /Execution time:/{print $3; f=0}' "output_${sparsity}.log")
    cu_total=$(awk '/^cuSPARSE Results:/{f=1;next} f && /Total time:/{print $3; f=0}' "output_${sparsity}.log")
    cu_gflops=$(awk '/^cuSPARSE Results:/{f=1;next} f && /Performance:/{print $2; f=0}' "output_${sparsity}.log")
    cu_bandwidth=$(awk '/^cuSPARSE Results:/{f=1;next} f && /Bandwidth:/{print $2; f=0}' "output_${sparsity}.log")

    # 修正 Speedup/GFLOPS Ratio 列（去掉末尾的 x）
    speedup=$(awk '/Speedup:/{print $(NF)}' "output_${sparsity}.log" | tr -d 'x')
    gflops_ratio=$(awk '/GFLOPS ratio:/{print $(NF)}' "output_${sparsity}.log" | tr -d 'x')
    
    # 写入CSV文件
    echo "${M},${K},${BATCH_SIZE},${SPLIT_K},${sparsity},${dasp_pre},${dasp_exec},${dasp_total},${dasp_gflops},${dasp_bandwidth},${cu_pre},${cu_exec},${cu_total},${cu_gflops},${cu_bandwidth},${speedup},${gflops_ratio}" >> $RESULT_FILE
    
    echo "Completed ${sparsity}% sparsity test"
    echo ""
done

echo "=========================================="
echo "Benchmark completed!"
echo "Results saved to: $RESULT_FILE"
echo "=========================================="

# 显示结果摘要
echo ""
echo "Results Summary:"
echo "================="
echo "Matrix Size: ${M} x ${K}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Split K: ${SPLIT_K}"
echo ""
echo "Sparsity | DASP GFLOPS | cuSPARSE GFLOPS | Speedup | GFLOPS Ratio"
echo "---------|-------------|-----------------|---------|--------------"

for sparsity in "${SPARSITIES[@]}"; do
    dasp_gflops=$(awk '/^DASP Results:/{f=1;next} f && /Performance:/{print $2; f=0}' "output_${sparsity}.log")
    cu_gflops=$(awk '/^cuSPARSE Results:/{f=1;next} f && /Performance:/{print $2; f=0}' "output_${sparsity}.log")
    speedup=$(awk '/Speedup:/{print $(NF)}' "output_${sparsity}.log" | tr -d 'x')
    gflops_ratio=$(awk '/GFLOPS ratio:/{print $(NF)}' "output_${sparsity}.log" | tr -d 'x')
    
    printf "%8d | %11s | %15s | %7s | %12s\n" $sparsity $dasp_gflops $cu_gflops $speedup $gflops_ratio
done

echo ""
echo "Detailed logs saved in: output_*.log files"
echo "CSV results saved in: $RESULT_FILE"

