#!/bin/bash

# DASP Fixed-Size Matrix Multiplication Benchmark
# 运行固定尺寸矩阵乘法的基准测试

echo "DASP Fixed-Size Matrix Multiplication Benchmark"
echo "=============================================="
echo ""

# 检查参数
if [ $# -ne 0 ] && [ $# -ne 5 ]; then
    echo "Usage: $0 [M K Batch_size Split_K Sparsity]"
    echo "Example: $0 8192 29568 1 7 50"
    echo "If no parameters provided, will use default values and test all sparsities"
    exit 1
fi

# 默认参数
DEFAULT_M=8192
DEFAULT_K=29568
DEFAULT_BATCH_SIZE=1
DEFAULT_SPLIT_K=7
DEFAULT_SPARSITIES=(40 50 60 70)

# 使用提供的参数或默认值
if [ $# -eq 5 ]; then
    M=$1
    K=$2
    BATCH_SIZE=$3
    SPLIT_K=$4
    SPARSITY=$5
    SPARSITIES=($SPARSITY)
    echo "Using provided parameters: M=$M, K=$K, Batch_size=$BATCH_SIZE, Split_K=$SPLIT_K, Sparsity=$SPARSITY"
else
    M=$DEFAULT_M
    K=$DEFAULT_K
    BATCH_SIZE=$DEFAULT_BATCH_SIZE
    SPLIT_K=$DEFAULT_SPLIT_K
    SPARSITIES=(${DEFAULT_SPARSITIES[@]})
    echo "Using default parameters: M=$M, K=$K, Batch_size=$BATCH_SIZE, Split_K=$SPLIT_K"
    echo "Testing sparsities: ${SPARSITIES[*]}%"
fi

echo ""

# 编译程序
echo "Compiling benchmark program..."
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
        
        # 从输出中提取性能数据（简化版本）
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

# 如果安装了Python，尝试生成图表
if command -v python3 &> /dev/null; then
    echo ""
    echo "Generating performance charts..."
    python3 ../../script/plot_fixed_size_results.py
    if [ $? -eq 0 ]; then
        echo "Charts generated successfully!"
    else
        echo "Failed to generate charts. Please check the Python script."
    fi
else
    echo ""
    echo "Python3 not found. Skipping chart generation."
    echo "To generate charts, install Python3 and run: python3 script/plot_fixed_size_results.py"
fi

