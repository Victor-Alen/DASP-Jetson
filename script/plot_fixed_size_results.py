#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DASP Fixed-Size Matrix Multiplication Benchmark Results Plotter
生成固定尺寸矩阵乘法基准测试的性能图表
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import sys

def load_results(csv_file):
    """加载CSV结果文件"""
    try:
        df = pd.read_csv(csv_file)
        return df
    except FileNotFoundError:
        print(f"Error: Results file {csv_file} not found!")
        return None
    except Exception as e:
        print(f"Error loading results: {e}")
        return None

def plot_performance_comparison(df, output_dir):
    """绘制性能对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 子图1: GFLOPS对比
    sparsities = df['Sparsity'].values
    dasp_gflops = df['DASP_GFLOPS'].values
    cusparse_gflops = df['cuSPARSE_GFLOPS'].values
    
    x = np.arange(len(sparsities))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, dasp_gflops, width, label='DASP', color='#ee6a5b', edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x + width/2, cusparse_gflops, width, label='cuSPARSE', color='#f6b654', edgecolor='black', linewidth=1.5)
    
    ax1.set_xlabel('Sparsity (%)', fontsize=12)
    ax1.set_ylabel('Performance (GFLOPS)', fontsize=12)
    ax1.set_title('Performance Comparison: DASP vs cuSPARSE', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(sparsities)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}', ha='center', va='bottom', fontsize=10)
    
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}', ha='center', va='bottom', fontsize=10)
    
    # 子图2: 加速比
    speedup = df['Speedup'].values
    gflops_ratio = df['GFLOPS_Ratio'].values
    
    ax2_twin = ax2.twinx()
    
    line1 = ax2.plot(sparsities, speedup, 'o-', color='#2E8B57', linewidth=2, markersize=8, label='Speedup (Time)')
    line2 = ax2_twin.plot(sparsities, gflops_ratio, 's-', color='#FF6347', linewidth=2, markersize=8, label='GFLOPS Ratio')
    
    ax2.set_xlabel('Sparsity (%)', fontsize=12)
    ax2.set_ylabel('Speedup (Time)', fontsize=12, color='#2E8B57')
    ax2_twin.set_ylabel('GFLOPS Ratio', fontsize=12, color='#FF6347')
    ax2.set_title('DASP Performance Gains', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='upper left')
    
    # 添加数值标签
    for i, (s, g) in enumerate(zip(speedup, gflops_ratio)):
        ax2.annotate(f'{s:.2f}x', (sparsities[i], s), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=10, color='#2E8B57')
        ax2_twin.annotate(f'{g:.2f}x', (sparsities[i], g), textcoords="offset points", 
                         xytext=(0,-15), ha='center', fontsize=10, color='#FF6347')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_execution_time(df, output_dir):
    """绘制执行时间对比图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sparsities = df['Sparsity'].values
    dasp_time = df['DASP_Exec_Time'].values
    cusparse_time = df['cuSPARSE_Exec_Time'].values
    
    x = np.arange(len(sparsities))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, dasp_time, width, label='DASP', color='#ee6a5b', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, cusparse_time, width, label='cuSPARSE', color='#f6b654', edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Sparsity (%)', fontsize=12)
    ax.set_ylabel('Execution Time (ms)', fontsize=12)
    ax.set_title('Execution Time Comparison: DASP vs cuSPARSE', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(sparsities)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'execution_time_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'execution_time_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_bandwidth_comparison(df, output_dir):
    """绘制带宽对比图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sparsities = df['Sparsity'].values
    dasp_bandwidth = df['DASP_Bandwidth'].values
    cusparse_bandwidth = df['cuSPARSE_Bandwidth'].values
    
    x = np.arange(len(sparsities))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, dasp_bandwidth, width, label='DASP', color='#ee6a5b', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, cusparse_bandwidth, width, label='cuSPARSE', color='#f6b654', edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Sparsity (%)', fontsize=12)
    ax.set_ylabel('Bandwidth (GB/s)', fontsize=12)
    ax.set_title('Memory Bandwidth Comparison: DASP vs cuSPARSE', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(sparsities)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.1f}', ha='center', va='bottom', fontsize=10)
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.1f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bandwidth_comparison.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'bandwidth_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_report(df, output_dir):
    """生成结果摘要报告"""
    report_file = os.path.join(output_dir, 'benchmark_summary.txt')
    
    with open(report_file, 'w') as f:
        f.write("DASP Fixed-Size Matrix Multiplication Benchmark Summary\n")
        f.write("=" * 60 + "\n\n")
        
        # 测试配置
        f.write("Test Configuration:\n")
        f.write(f"  Matrix Size: {df['M'].iloc[0]} x {df['K'].iloc[0]}\n")
        f.write(f"  Batch Size: {df['Batch_Size'].iloc[0]}\n")
        f.write(f"  Split K: {df['Split_K'].iloc[0]}\n")
        f.write(f"  Sparsities: {', '.join(map(str, df['Sparsity'].values))}%\n\n")
        
        # 性能统计
        f.write("Performance Statistics:\n")
        f.write("-" * 30 + "\n")
        
        for _, row in df.iterrows():
            sparsity = row['Sparsity']
            f.write(f"\nSparsity {sparsity}%:\n")
            f.write(f"  DASP:      {row['DASP_GFLOPS']:.2f} GFLOPS, {row['DASP_Exec_Time']:.2f} ms\n")
            f.write(f"  cuSPARSE:  {row['cuSPARSE_GFLOPS']:.2f} GFLOPS, {row['cuSPARSE_Exec_Time']:.2f} ms\n")
            f.write(f"  Speedup:   {row['Speedup']:.2f}x\n")
            f.write(f"  GFLOPS Ratio: {row['GFLOPS_Ratio']:.2f}x\n")
        
        # 平均性能
        f.write(f"\nAverage Performance:\n")
        f.write(f"  DASP Average GFLOPS: {df['DASP_GFLOPS'].mean():.2f}\n")
        f.write(f"  cuSPARSE Average GFLOPS: {df['cuSPARSE_GFLOPS'].mean():.2f}\n")
        f.write(f"  Average Speedup: {df['Speedup'].mean():.2f}x\n")
        f.write(f"  Average GFLOPS Ratio: {df['GFLOPS_Ratio'].mean():.2f}x\n")
        
        # 最佳性能
        best_dasp_idx = df['DASP_GFLOPS'].idxmax()
        best_speedup_idx = df['Speedup'].idxmax()
        
        f.write(f"\nBest Performance:\n")
        f.write(f"  Best DASP GFLOPS: {df.loc[best_dasp_idx, 'DASP_GFLOPS']:.2f} at {df.loc[best_dasp_idx, 'Sparsity']}% sparsity\n")
        f.write(f"  Best Speedup: {df.loc[best_speedup_idx, 'Speedup']:.2f}x at {df.loc[best_speedup_idx, 'Sparsity']}% sparsity\n")
    
    print(f"Summary report saved to: {report_file}")

def main():
    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, '..', 'results', 'fixed_size_benchmark')
    csv_file = os.path.join(results_dir, 'dasp_fixed_size_results.csv')
    
    # 检查结果文件是否存在
    if not os.path.exists(csv_file):
        print(f"Error: Results file {csv_file} not found!")
        print("Please run the benchmark script first: ./benchmark_fixed_size.sh")
        sys.exit(1)
    
    # 加载结果
    print("Loading benchmark results...")
    df = load_results(csv_file)
    if df is None:
        sys.exit(1)
    
    print(f"Loaded {len(df)} test results")
    print(f"Matrix size: {df['M'].iloc[0]} x {df['K'].iloc[0]}")
    print(f"Sparsities tested: {', '.join(map(str, df['Sparsity'].values))}%")
    
    # 生成图表
    print("\nGenerating performance comparison charts...")
    plot_performance_comparison(df, results_dir)
    plot_execution_time(df, results_dir)
    plot_bandwidth_comparison(df, results_dir)
    
    # 生成摘要报告
    print("Generating summary report...")
    generate_summary_report(df, results_dir)
    
    print(f"\nAll results and charts saved to: {results_dir}")
    print("Files generated:")
    print("  - dasp_fixed_size_results.csv (raw data)")
    print("  - performance_comparison.pdf/png")
    print("  - execution_time_comparison.pdf/png")
    print("  - bandwidth_comparison.pdf/png")
    print("  - benchmark_summary.txt")

if __name__ == "__main__":
    main()
