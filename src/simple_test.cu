#include "dasp_f16.h"
#include <iostream>

int main() {
    std::cout << "Testing DASP benchmark..." << std::endl;
    
    // 测试小矩阵
    int M = 100;
    int K = 200;
    int sparsity = 50;
    
    std::cout << "Matrix size: " << M << " x " << K << std::endl;
    std::cout << "Sparsity: " << sparsity << "%" << std::endl;
    
    // 生成测试数据
    half* dense_A = (half*)malloc(sizeof(half) * M * K);
    half* X_val = (half*)malloc(sizeof(half) * K);
    
    // 初始化矩阵A（简单模式）
    for (int i = 0; i < M * K; i++) {
        if (i % 2 == 0) {
            dense_A[i] = __float2half(1.0f);
        } else {
            dense_A[i] = __float2half(0.0f);
        }
    }
    
    // 初始化向量X
    for (int i = 0; i < K; i++) {
        X_val[i] = __float2half(1.0f);
    }
    
    std::cout << "Data initialized successfully" << std::endl;
    
    // 转换为CSR格式
    half* csrVal;
    int* csrColIdx;
    int* csrRowPtr;
    int nnz = 0;
    
    // 计算非零元素数量
    for (int i = 0; i < M * K; i++) {
        if (__half2float(dense_A[i]) != 0.0f) {
            nnz++;
        }
    }
    
    std::cout << "Non-zero elements: " << nnz << std::endl;
    
    // 分配内存
    csrVal = (half*)malloc(sizeof(half) * nnz);
    csrColIdx = (int*)malloc(sizeof(int) * nnz);
    csrRowPtr = (int*)malloc(sizeof(int) * (M + 1));
    
    // 转换格式
    int nnz_idx = 0;
    csrRowPtr[0] = 0;
    
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            int idx = i * K + j;
            if (__half2float(dense_A[idx]) != 0.0f) {
                csrVal[nnz_idx] = dense_A[idx];
                csrColIdx[nnz_idx] = j;
                nnz_idx++;
            }
        }
        csrRowPtr[i + 1] = nnz_idx;
    }
    
    std::cout << "CSR conversion completed" << std::endl;
    
    // 分配结果内存
    half* Y_dasp = (half*)malloc(sizeof(half) * M);
    half* Y_cusparse = (half*)malloc(sizeof(half) * M);
    int* new_order = (int*)malloc(sizeof(int) * M);
    
    // 创建临时文件
    char temp_filename[] = "/tmp/test_matrix.mtx";
    FILE* fp = fopen(temp_filename, "w");
    if (fp) {
        fprintf(fp, "%%MatrixMarket matrix coordinate real general\n");
        fprintf(fp, "%d %d %d\n", M, K, nnz);
        for (int i = 0; i < M; i++) {
            for (int j = csrRowPtr[i]; j < csrRowPtr[i+1]; j++) {
                fprintf(fp, "%d %d %.6f\n", i+1, csrColIdx[j]+1, __half2float(csrVal[j]));
            }
        }
        fclose(fp);
        std::cout << "Matrix file created: " << temp_filename << std::endl;
    } else {
        std::cout << "Failed to create matrix file" << std::endl;
        return -1;
    }
    
    // 测试DASP
    std::cout << "Testing DASP..." << std::endl;
    double dasp_pre_time = 0, dasp_spmv_time = 0, dasp_spmv_gflops = 0, dasp_spmv_bandwidth = 0;
    int NUM = 4;
    int block_longest = 256;
    double threshold = 0.75;
    
    try {
        spmv_all(temp_filename, csrVal, csrRowPtr, csrColIdx, X_val, Y_dasp, new_order, 
                 M, K, nnz, NUM, threshold, block_longest,
                 &dasp_pre_time, &dasp_spmv_time, &dasp_spmv_gflops, &dasp_spmv_bandwidth);
        std::cout << "DASP completed successfully" << std::endl;
        std::cout << "DASP Performance: " << dasp_spmv_gflops << " GFLOPS" << std::endl;
    } catch (...) {
        std::cout << "DASP failed" << std::endl;
    }
    
    // 清理内存
    free(dense_A);
    free(X_val);
    free(csrVal);
    free(csrColIdx);
    free(csrRowPtr);
    free(Y_dasp);
    free(Y_cusparse);
    free(new_order);
    
    // 删除临时文件
    remove(temp_filename);
    
    std::cout << "Test completed" << std::endl;
    return 0;
}

