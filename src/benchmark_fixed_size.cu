#include "dasp_f16.h"
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>

// cuSPARSE SpMV实现
__host__
void cusparse_spmv_all(MAT_VAL_TYPE *cu_ValA, MAT_PTR_TYPE *cu_RowPtrA, int *cu_ColIdxA, 
                       MAT_VAL_TYPE *cu_ValX, MAT_VAL_TYPE *cu_ValY, int rowA, int colA, MAT_PTR_TYPE nnzA,
                       long long int data_origin1, long long int data_origin2, double *pre_time, double *cu_time, double *cu_gflops, double *cu_bandwidth1, double *cu_bandwidth2)
{
    struct timeval t1, t2;

    // 显存安全检查（粗略估算）
    size_t freeBytes = 0, totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    size_t approx_need = 0;
    approx_need += (size_t)nnzA * sizeof(MAT_VAL_TYPE); // dA_val
    approx_need += (size_t)nnzA * sizeof(int);         // dA_cid
    approx_need += ((size_t)rowA + 1) * sizeof(MAT_PTR_TYPE); // dA_rpt
    approx_need += (size_t)colA * sizeof(MAT_VAL_TYPE); // dX
    approx_need += (size_t)rowA * sizeof(MAT_VAL_TYPE); // dY
    size_t safe_need = (size_t)((double)approx_need * 1.3);   // 30% 余量
    if (safe_need > (size_t)(freeBytes * 0.8)) {
        printf("[cuSPARSE] Skipped: estimated GPU memory need ~ %.2f MB, free ~ %.2f MB.\n",
               safe_need / 1024.0 / 1024.0, freeBytes / 1024.0 / 1024.0);
        *pre_time = *cu_time = *cu_gflops = *cu_bandwidth1 = *cu_bandwidth2 = 0.0;
        return;
    }

    MAT_VAL_TYPE *dA_val, *dX, *dY;
    int *dA_cid;
    MAT_PTR_TYPE *dA_rpt;
    float alpha = 1.0, beta = 0.0;

    if (cudaMalloc((void **)&dA_val, sizeof(MAT_VAL_TYPE) * nnzA) != cudaSuccess) {
        printf("[cuSPARSE] cudaMalloc dA_val failed.\n"); return; }
    if (cudaMalloc((void **)&dA_cid, sizeof(int) * nnzA) != cudaSuccess) {
        printf("[cuSPARSE] cudaMalloc dA_cid failed.\n"); cudaFree(dA_val); return; }
    if (cudaMalloc((void **)&dA_rpt, sizeof(MAT_PTR_TYPE) * (rowA + 1)) != cudaSuccess) {
        printf("[cuSPARSE] cudaMalloc dA_rpt failed.\n"); cudaFree(dA_val); cudaFree(dA_cid); return; }
    if (cudaMalloc((void **)&dX, sizeof(MAT_VAL_TYPE) * colA) != cudaSuccess) {
        printf("[cuSPARSE] cudaMalloc dX failed.\n"); cudaFree(dA_val); cudaFree(dA_cid); cudaFree(dA_rpt); return; }
    if (cudaMalloc((void **)&dY, sizeof(MAT_VAL_TYPE) * rowA) != cudaSuccess) {
        printf("[cuSPARSE] cudaMalloc dY failed.\n"); cudaFree(dA_val); cudaFree(dA_cid); cudaFree(dA_rpt); cudaFree(dX); return; }

    cudaMemcpy(dA_val, cu_ValA, sizeof(MAT_VAL_TYPE) * nnzA, cudaMemcpyHostToDevice);
    cudaMemcpy(dA_cid, cu_ColIdxA, sizeof(int) * nnzA, cudaMemcpyHostToDevice);
    cudaMemcpy(dA_rpt, cu_RowPtrA, sizeof(MAT_PTR_TYPE) * (rowA + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, cu_ValX, sizeof(MAT_VAL_TYPE) * colA, cudaMemcpyHostToDevice);

    cusparseHandle_t     handle = NULL;
    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecX, vecY;
    void*                dBuffer = NULL;
    size_t               bufferSize = 0;

    gettimeofday(&t1, NULL);
    cusparseCreate(&handle);
    cusparseCreateCsr(&matA, rowA, colA, nnzA, dA_rpt, dA_cid, dA_val,
                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F);
    cusparseCreateDnVec(&vecX, colA, dX, CUDA_R_16F);
    cusparseCreateDnVec(&vecY, rowA, dY, CUDA_R_16F);
    cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                            CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize);
    if (cudaMalloc(&dBuffer, bufferSize) != cudaSuccess) {
        printf("[cuSPARSE] cudaMalloc dBuffer (%.2f MB) failed.\n", bufferSize/1024.0/1024.0);
        cudaFree(dA_val); cudaFree(dA_cid); cudaFree(dA_rpt); cudaFree(dX); cudaFree(dY);
        cusparseDestroySpMat(matA);
        cusparseDestroyDnVec(vecX);
        cusparseDestroyDnVec(vecY);
        cusparseDestroy(handle);
        return;
    }
    gettimeofday(&t2, NULL);
    *pre_time = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    // 动态迭代次数（内存/时间安全模式）
    int warmup_iters = 10;
    int measure_iters = 100;
    {
        const double problem_scale = static_cast<double>(rowA) * static_cast<double>(colA);
        if (problem_scale > 1.0e8) {           // 超大规模，强安全模式
            warmup_iters = 1;
            measure_iters = 10;
        } else if (problem_scale > 1.0e7) {    // 大规模，温和安全模式
            warmup_iters = 5;
            measure_iters = 50;
        }
    }

    for (int i = 0; i < warmup_iters; ++i)
    {
        cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                    CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);
    }
    cudaDeviceSynchronize();

    gettimeofday(&t1, NULL);
    for (int i = 0; i < measure_iters; ++i)
    {
        cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                    CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);
    }
    cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    *cu_time = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    *cu_time = *cu_time / 1000.0;

    cudaMemcpy(cu_ValY, dY, sizeof(MAT_VAL_TYPE) * rowA, cudaMemcpyDeviceToHost);

    *cu_gflops = (2.0 * nnzA) / (*cu_time * 1e6);
    *cu_bandwidth1 = data_origin1 / (*cu_time * 1e6);
    *cu_bandwidth2 = data_origin2 / (*cu_time * 1e6);

    cudaFree(dA_val);
    cudaFree(dA_cid);
    cudaFree(dA_rpt);
    cudaFree(dX);
    cudaFree(dY);
    cudaFree(dBuffer);
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cusparseDestroy(handle);
}

// 生成指定稀疏度的随机稀疏矩阵（按概率设置非零，避免大规模shuffle和溢出）
void generate_sparse_matrix(half* A, int M, int K, int sparsity_percent) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    std::uniform_real_distribution<float> val_dis(-1.0f, 1.0f);

    const float zero_ratio = static_cast<float>(sparsity_percent) / 100.0f;  // 0元素占比
    const float nonzero_ratio = 1.0f - zero_ratio;                            // 非零占比

    const size_t total_elements = static_cast<size_t>(M) * static_cast<size_t>(K);

    for (size_t idx = 0; idx < total_elements; ++idx) {
        if (prob(gen) < nonzero_ratio) {
            A[idx] = __float2half(val_dis(gen));
        } else {
            A[idx] = __float2half(0.0f);
        }
    }
}

// 生成随机向量
void generate_random_vector(half* vec, int length) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (int i = 0; i < length; i++) {
        vec[i] = __float2half(dis(gen));
    }
}

// 将稠密矩阵转换为CSR格式
void dense_to_csr(const half* dense_A, int M, int K, int sparsity_percent,
                  half** csrVal, int** csrColIdx, int** csrRowPtr, int* nnz) {
    
    // 计算非零元素数量
    *nnz = 0;
    for (int i = 0; i < M * K; i++) {
        if (__half2float(dense_A[i]) != 0.0f) {
            (*nnz)++;
        }
    }
    
    // 分配内存
    *csrVal = (half*)malloc(sizeof(half) * (*nnz));
    *csrColIdx = (int*)malloc(sizeof(int) * (*nnz));
    *csrRowPtr = (int*)malloc(sizeof(int) * (M + 1));
    
    // 转换格式
    int nnz_idx = 0;
    (*csrRowPtr)[0] = 0;
    
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            int idx = i * K + j;
            if (__half2float(dense_A[idx]) != 0.0f) {
                (*csrVal)[nnz_idx] = dense_A[idx];
                (*csrColIdx)[nnz_idx] = j;
                nnz_idx++;
            }
        }
        (*csrRowPtr)[i + 1] = nnz_idx;
    }
}

// 验证结果（不重排）
// f16路径数值误差较大，参考主程序f16验证阈值设为1.0
int verify_results(half* result1, half* result2, int length, float tolerance = 1.0f) {
    for (int i = 0; i < length; i++) {
        float diff = fabs(__half2float(result1[i]) - __half2float(result2[i]));
        if (diff > tolerance) {
            printf("Error at position %d: %.6f vs %.6f (diff: %.6f)\n", 
                   i, __half2float(result1[i]), __half2float(result2[i]), diff);
            return -1;
        }
    }
    return 0;
}

// 验证结果（按照DASP返回的new_order进行对齐：比较 cuSPARSE[new_order[i]] 与 DASP[i]）
int verify_results_with_order(half* cusp_val, half* dasp_val, int* new_order, int length, float tolerance = 1.0f) {
    for (int i = 0; i < length; i++) {
        int cusp_idx = new_order[i];
        float a = __half2float(cusp_val[cusp_idx]);
        float b = __half2float(dasp_val[i]);
        float diff = fabs(a - b);
        if (diff > tolerance) {
            printf("Error at position %d (mapped %d): %.6f vs %.6f (diff: %.6f)\n", 
                   i, cusp_idx, a, b, diff);
            return -1;
        }
    }
    return 0;
}

// 基准测试函数
void benchmark_fixed_size(int M, int K, int batch_size, int split_k, int sparsity_percent) {
    printf("\n=== Benchmark Configuration ===\n");
    printf("Matrix Size: %d x %d\n", M, K);
    printf("Batch Size: %d\n", batch_size);
    printf("Split K: %d\n", split_k);
    printf("Sparsity: %d%%\n", sparsity_percent);
    printf("================================\n\n");
    
    // 生成测试数据
    half* dense_A = (half*)malloc(sizeof(half) * M * K);
    half* X_val = (half*)malloc(sizeof(half) * K * batch_size);
    
    generate_sparse_matrix(dense_A, M, K, sparsity_percent);
    generate_random_vector(X_val, K * batch_size);
    
    // 转换为CSR格式
    half* csrVal;
    int* csrColIdx;
    int* csrRowPtr;
    int nnz;
    
    dense_to_csr(dense_A, M, K, sparsity_percent, &csrVal, &csrColIdx, &csrRowPtr, &nnz);
    
    // 按定义：sparsity 表示0元素占比
    const float zero_ratio_report = 100.0f * (1.0f - (float)nnz / (float)(M * K));
    printf("Generated sparse matrix: %d x %d with %d non-zeros (Zero Ratio: %.2f%%)\n", 
           M, K, nnz, zero_ratio_report);
    
    // 分配结果内存
    half* Y_dasp = (half*)malloc(sizeof(half) * M * batch_size);
    half* Y_cusparse = (half*)malloc(sizeof(half) * M * batch_size);
    int* new_order = (int*)malloc(sizeof(int) * M);
    
    // 初始化参数
    int NUM = 4;
    int block_longest = 256;
    double threshold = 0.75;
    
    // 测试DASP
    printf("\n--- Testing DASP ---\n");
    double dasp_pre_time = 0, dasp_spmv_time = 0, dasp_spmv_gflops = 0, dasp_spmv_bandwidth = 0;
    
    // 创建临时文件名（DASP需要文件输入）
    char temp_filename[] = "/tmp/temp_matrix.mtx";
    
    // 将CSR矩阵写入临时文件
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
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    spmv_all(temp_filename, csrVal, csrRowPtr, csrColIdx, X_val, Y_dasp, new_order, 
             M, K, nnz, NUM, threshold, block_longest,
             &dasp_pre_time, &dasp_spmv_time, &dasp_spmv_gflops, &dasp_spmv_bandwidth);
    auto end = std::chrono::high_resolution_clock::now();
    
    double total_dasp_time = std::chrono::duration<double, std::milli>(end - start).count();
    
    printf("DASP Results:\n");
    printf("  Preprocessing time: %.4f ms\n", dasp_pre_time);
    printf("  Execution time: %.4f ms\n", dasp_spmv_time);
    printf("  Total time: %.4f ms\n", total_dasp_time);
    printf("  Performance: %.4f GFlop/s\n", dasp_spmv_gflops);
    printf("  Bandwidth: %.4f GB/s\n", dasp_spmv_bandwidth);
    
    // 测试cuSPARSE
    printf("\n--- Testing cuSPARSE ---\n");
    double cu_pre_time = 0, cu_time = 0, cu_gflops = 0, cu_bandwidth1 = 0, cu_bandwidth2 = 0;
    long long int data_origin1 = (nnz + K + M) * sizeof(half) + nnz * sizeof(int) + (M + 1) * sizeof(int);
    long long int data_origin2 = (nnz + nnz + M) * sizeof(half) + nnz * sizeof(int) + (M + 1) * sizeof(int);
    
    start = std::chrono::high_resolution_clock::now();
    cusparse_spmv_all(csrVal, csrRowPtr, csrColIdx, X_val, Y_cusparse, M, K, nnz, 
                     data_origin1, data_origin2, &cu_pre_time, &cu_time, &cu_gflops, &cu_bandwidth1, &cu_bandwidth2);
    end = std::chrono::high_resolution_clock::now();
    
    double total_cu_time = std::chrono::duration<double, std::milli>(end - start).count();
    
    printf("cuSPARSE Results:\n");
    printf("  Preprocessing time: %.4f ms\n", cu_pre_time);
    printf("  Execution time: %.4f ms\n", cu_time);
    printf("  Total time: %.4f ms\n", total_cu_time);
    printf("  Performance: %.4f GFlop/s\n", cu_gflops);
    printf("  Bandwidth: %.4f GB/s\n", cu_bandwidth1);
    
    // 验证结果
    printf("\n--- Verification ---\n");
    // DASP内部会进行行重排，new_order用于将cuSPARSE结果对齐到DASP的行序
    int verify_result = verify_results_with_order(Y_cusparse, Y_dasp, new_order, M, 1.0f);
    if (verify_result == 0) {
        printf("? Results match within tolerance\n");
    } else {
        printf("? Results do not match!\n");
    }
    
    // 性能比较
    printf("\n--- Performance Comparison ---\n");
    printf("DASP vs cuSPARSE Speedup: %.2fx\n", cu_time / dasp_spmv_time);
    printf("DASP vs cuSPARSE GFLOPS ratio: %.2fx\n", dasp_spmv_gflops / cu_gflops);
    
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
}

int main(int argc, char** argv) {
    if (argc != 6) {
        printf("Usage: %s <M> <K> <Batch_size> <Split_K> <Sparsity>\n", argv[0]);
        printf("Example: %s 8192 29568 1 7 50\n", argv[0]);
        return -1;
    }
    
    int M = atoi(argv[1]);
    int K = atoi(argv[2]);
    int batch_size = atoi(argv[3]);
    int split_k = atoi(argv[4]);
    int sparsity = atoi(argv[5]);
    
    printf("DASP Fixed-Size Matrix Multiplication Benchmark\n");
    printf("===============================================\n");
    
    benchmark_fixed_size(M, K, batch_size, split_k, sparsity);
    
    return 0;
}
