#!/bin/bash

echo "DASP Fixed-Size Matrix Multiplication Benchmark (Small Matrices)"
echo "================================================================="
echo ""

# 配置参数 - 使用较小的矩阵尺寸
M=1024
K=2048
BATCH_SIZE=1
SPLIT_K=7
SPARSITIES=(40 50 60 70)

echo "Test Configuration:"
echo "  Matrix Size: ${M} x ${K}"
echo "  Batch Size: ${BATCH_SIZE}"
echo "  Split K: ${SPLIT_K}"
echo "  Sparsities: ${SPARSITIES[*]}%"
echo ""

# 编译
echo "Compiling benchmark program..."
make benchmark_fixed_size

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi

echo "Compilation successful!"
echo ""

# 创建结果目录
mkdir -p results/small_benchmark
cd results/small_benchmark

# 创建结果文件
RESULT_FILE="dasp_small_results.csv"
echo "M,K,Batch_Size,Split_K,Sparsity,DASP_Pre_Time,DASP_Exec_Time,DASP_Total_Time,DASP_GFLOPS,DASP_Bandwidth,cuSPARSE_Pre_Time,cuSPARSE_Exec_Time,cuSPARSE_Total_Time,cuSPARSE_GFLOPS,cuSPARSE_Bandwidth,Speedup,GFLOPS_Ratio" > $RESULT_FILE

echo "Starting benchmark tests..."
echo ""

# 运行测试
for sparsity in "${SPARSITIES[@]}"; do
    echo "=========================================="
    echo "Testing with ${sparsity}% sparsity..."
    echo "=========================================="
    
    # 运行benchmark
    ../../benchmark_fixed_size $M $K $BATCH_SIZE $SPLIT_K $sparsity > "output_${sparsity}.log" 2>&1
    
    # 检查是否成功运行
    if [ $? -eq 0 ]; then
        echo "? Test completed successfully"
        
        # 从输出中提取性能数据
        dasp_pre=$(grep "Preprocessing time:" "output_${sparsity}.log" | grep "DASP Results" -A 10 | grep "Preprocessing time:" | awk '{print $3}' | head -1)
        dasp_exec=$(grep "Execution time:" "output_${sparsity}.log" | grep "DASP Results" -A 10 | grep "Execution time:" | awk '{print $3}' | head -1)
        dasp_total=$(grep "Total time:" "output_${sparsity}.log" | grep "DASP Results" -A 10 | grep "Total time:" | awk '{print $3}' | head -1)
        dasp_gflops=$(grep "Performance:" "output_${sparsity}.log" | grep "DASP Results" -A 10 | grep "Performance:" | awk '{print $2}' | head -1)
        dasp_bandwidth=$(grep "Bandwidth:" "output_${sparsity}.log" | grep "DASP Results" -A 10 | grep "Bandwidth:" | awk '{print $2}' | head -1)
        
        cu_pre=$(grep "Preprocessing time:" "output_${sparsity}.log" | grep "cuSPARSE Results" -A 10 | grep "Preprocessing time:" | awk '{print $3}' | head -1)
        cu_exec=$(grep "Execution time:" "output_${sparsity}.log" | grep "cuSPARSE Results" -A 10 | grep "Execution time:" | awk '{print $3}' | head -1)
        cu_total=$(grep "Total time:" "output_${sparsity}.log" | grep "cuSPARSE Results" -A 10 | grep "Total time:" | awk '{print $3}' | head -1)
        cu_gflops=$(grep "Performance:" "output_${sparsity}.log" | grep "cuSPARSE Results" -A 10 | grep "Performance:" | awk '{print $2}' | head -1)
        cu_bandwidth=$(grep "Bandwidth:" "output_${sparsity}.log" | grep "cuSPARSE Results" -A 10 | grep "Bandwidth:" | awk '{print $2}' | head -1)
        
        speedup=$(grep "Speedup:" "output_${sparsity}.log" | awk '{print $4}' | head -1)
        gflops_ratio=$(grep "GFLOPS ratio:" "output_${sparsity}.log" | awk '{print $4}' | head -1)
        
        # 写入CSV文件
        echo "${M},${K},${BATCH_SIZE},${SPLIT_K},${sparsity},${dasp_pre},${dasp_exec},${dasp_total},${dasp_gflops},${dasp_bandwidth},${cu_pre},${cu_exec},${cu_total},${cu_gflops},${cu_bandwidth},${speedup},${gflops_ratio}" >> $RESULT_FILE
        
        # 显示结果
        echo "DASP Performance: ${dasp_gflops} GFLOPS, ${dasp_exec} ms"
        echo "cuSPARSE Performance: ${cu_gflops} GFLOPS, ${cu_exec} ms"
        echo "Speedup: ${speedup}x"
        echo "GFLOPS Ratio: ${gflops_ratio}x"
    else
        echo "? Test failed! Check output_${sparsity}.log for details"
    fi
    
    echo ""
done

echo "=========================================="
echo "Benchmark completed!"
echo "Results saved to: $RESULT_FILE"
echo "=========================================="

# 显示结果摘要
if [ -f "$RESULT_FILE" ] && [ $(wc -l < "$RESULT_FILE") -gt 1 ]; then
    echo ""
    echo "Results Summary:"
    echo "================="
    echo "Matrix Size: ${M} x ${K}"
    echo "Batch Size: ${BATCH_SIZE}"
    echo "Split K: ${SPLIT_K}"
    echo ""
    echo "Sparsity | DASP GFLOPS | cuSPARSE GFLOPS | Speedup | GFLOPS Ratio"
    echo "---------|-------------|-----------------|---------|--------------"
    
    # 读取CSV并显示摘要
    tail -n +2 "$RESULT_FILE" | while IFS=',' read -r m k batch split sparsity dasp_pre dasp_exec dasp_total dasp_gflops dasp_bandwidth cu_pre cu_exec cu_total cu_gflops cu_bandwidth speedup gflops_ratio; do
        printf "%8s | %11s | %15s | %7s | %12s\n" "$sparsity" "$dasp_gflops" "$cu_gflops" "$speedup" "$gflops_ratio"
    done
fi

echo ""
echo "Detailed logs saved in: output_*.log files"
echo "CSV results saved in: $RESULT_FILE"

