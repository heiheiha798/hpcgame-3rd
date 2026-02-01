#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <omp.h>

#define NB 256  // Panel块大小
#define GEMM_BLK 64  // GEMM分块大小

// 快速行交换
static inline void swap_rows(double * __restrict A, int n, int r1, int r2) {
    double *row1 = A + (size_t)r1 * n;
    double *row2 = A + (size_t)r2 * n;
    #pragma omp simd
    for (int j = 0; j < n; j++) {
        double tmp = row1[j];
        row1[j] = row2[j];
        row2[j] = tmp;
    }
}

// Panel LU分解
static void panel_lu(double * __restrict A, int *ipiv, int n, int k0, int nb) {
    int kend = std::min(k0 + nb, n);
    
    for (int k = k0; k < kend; k++) {
        // 找主元
        int pivot = k;
        double max_val = fabs(A[(size_t)k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double val = fabs(A[(size_t)i * n + k]);
            if (val > max_val) {
                max_val = val;
                pivot = i;
            }
        }
        ipiv[k] = pivot;
        
        if (pivot != k) {
            swap_rows(A, n, k, pivot);
        }
        
        double akk = A[(size_t)k * n + k];
        if (fabs(akk) < 1e-15) continue;
        
        double inv_akk = 1.0 / akk;
        
        // 更新当前列 + 更新panel内trailing矩阵（融合循环）
        #pragma omp parallel for schedule(static) if(n - k > 512)
        for (int i = k + 1; i < n; i++) {
            double *row_i = A + (size_t)i * n;
            row_i[k] *= inv_akk;
            double lik = row_i[k];
            double *row_k = A + (size_t)k * n;
            #pragma omp simd
            for (int j = k + 1; j < kend; j++) {
                row_i[j] -= lik * row_k[j];
            }
        }
    }
}

// 优化GEMM：使用分块提高缓存利用率
static void blocked_gemm(double * __restrict A, int n, int kend, int k0, int nb) {
    int M = n - kend;
    int N = n - kend;
    int K = nb;
    
    if (M <= 0 || N <= 0 || K <= 0) return;
    
    // 按行分块，每个线程处理一组行
    #pragma omp parallel
    {
        // 每个线程有自己的局部缓冲区
        double local_L[GEMM_BLK];
        
        #pragma omp for schedule(static)
        for (int ii = 0; ii < M; ii += GEMM_BLK) {
            int iend = std::min(ii + GEMM_BLK, M);
            
            for (int kk = 0; kk < K; kk += GEMM_BLK) {
                int kkend = std::min(kk + GEMM_BLK, K);
                
                for (int i = ii; i < iend; i++) {
                    int row_idx = kend + i;
                    double *row_i = A + (size_t)row_idx * n;
                    
                    // 预加载L21的一行到局部
                    for (int k = kk; k < kkend; k++) {
                        local_L[k - kk] = row_i[k0 + k];
                    }
                    
                    for (int k = kk; k < kkend; k++) {
                        double lik = local_L[k - kk];
                        double *row_k = A + (size_t)(k0 + k) * n;
                        #pragma omp simd
                        for (int j = kend; j < n; j++) {
                            row_i[j] -= lik * row_k[j];
                        }
                    }
                }
            }
        }
    }
}

// 分块LU分解
static void blocked_lu(double * __restrict A, int *ipiv, int n) {
    for (int k0 = 0; k0 < n; k0 += NB) {
        int nb = std::min(NB, n - k0);
        int kend = k0 + nb;
        
        // 1. Panel LU分解
        panel_lu(A, ipiv, n, k0, nb);
        
        if (kend >= n) break;
        
        // 2. TRSM: 求解 L11 * U12 = A12
        for (int k = k0; k < kend; k++) {
            double *row_k = A + (size_t)k * n;
            #pragma omp parallel for schedule(static)
            for (int j = kend; j < n; j++) {
                double sum = row_k[j];
                for (int i = k0; i < k; i++) {
                    sum -= A[(size_t)k * n + i] * A[(size_t)i * n + j];
                }
                row_k[j] = sum;
            }
        }
        
        // 3. GEMM: A22 -= L21 * U12
        blocked_gemm(A, n, kend, k0, nb);
    }
}

// 前向替换
static void forward_sub(double *A, double *b, int n, int *ipiv) {
    for (int i = 0; i < n; i++) {
        if (ipiv[i] != i) {
            double tmp = b[i];
            b[i] = b[ipiv[i]];
            b[ipiv[i]] = tmp;
        }
    }
    for (int i = 0; i < n; i++) {
        double sum = b[i];
        for (int j = 0; j < i; j++) {
            sum -= A[(size_t)i * n + j] * b[j];
        }
        b[i] = sum;
    }
}

// 后向替换
static void backward_sub(double *A, double *b, int n) {
    for (int i = n - 1; i >= 0; i--) {
        double sum = b[i];
        for (int j = i + 1; j < n; j++) {
            sum -= A[(size_t)i * n + j] * b[j];
        }
        b[i] = sum / A[(size_t)i * n + i];
    }
}

void my_solver(int n, double *A, double *b) {
    int *ipiv = (int*)aligned_alloc(64, n * sizeof(int));
    
    blocked_lu(A, ipiv, n);
    forward_sub(A, b, n, ipiv);
    backward_sub(A, b, n);
    
    free(ipiv);
}
