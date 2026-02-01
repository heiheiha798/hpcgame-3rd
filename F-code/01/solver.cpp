#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <omp.h>

#define NB 256  // Panel块大小

static inline void swap_rows(double *A, int n, int r1, int r2) {
    double *row1 = A + r1 * n;
    double *row2 = A + r2 * n;
    #pragma omp parallel for simd schedule(static)
    for (int j = 0; j < n; j++) {
        double tmp = row1[j];
        row1[j] = row2[j];
        row2[j] = tmp;
    }
}

// Panel LU分解
static void panel_lu(double *A, int *ipiv, int n, int k0, int nb) {
    int kend = std::min(k0 + nb, n);
    
    for (int k = k0; k < kend; k++) {
        // 找主元
        int pivot = k;
        double max_val = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double val = fabs(A[i * n + k]);
            if (val > max_val) {
                max_val = val;
                pivot = i;
            }
        }
        ipiv[k] = pivot;
        
        if (pivot != k) {
            swap_rows(A, n, k, pivot);
        }
        
        double akk = A[k * n + k];
        if (fabs(akk) < 1e-15) continue;
        
        double inv_akk = 1.0 / akk;
        
        // 更新当前列
        #pragma omp parallel for schedule(static) if(n - k > 512)
        for (int i = k + 1; i < n; i++) {
            A[i * n + k] *= inv_akk;
        }
        
        // 更新panel内的trailing矩阵
        #pragma omp parallel for schedule(static) if(n - k > 512)
        for (int i = k + 1; i < n; i++) {
            double lik = A[i * n + k];
            double *row_i = A + i * n;
            double *row_k = A + k * n;
            #pragma omp simd
            for (int j = k + 1; j < kend; j++) {
                row_i[j] -= lik * row_k[j];
            }
        }
    }
}

// 分块LU分解
static void blocked_lu(double *A, int *ipiv, int n) {
    for (int k0 = 0; k0 < n; k0 += NB) {
        int nb = std::min(NB, n - k0);
        
        // 1. Panel LU分解
        panel_lu(A, ipiv, n, k0, nb);
        
        int kend = k0 + nb;
        if (kend >= n) break;
        
        // 2. TRSM: 求解 L11 * U12 = A12
        for (int k = k0; k < kend; k++) {
            double *row_k = A + k * n;
            #pragma omp parallel for schedule(static)
            for (int j = kend; j < n; j++) {
                double sum = row_k[j];
                for (int i = k0; i < k; i++) {
                    sum -= A[k * n + i] * A[i * n + j];
                }
                row_k[j] = sum;
            }
        }
        
        // 3. GEMM: A22 -= L21 * U12
        // 优化：按行遍历L21，利用缓存
        #pragma omp parallel for schedule(static)
        for (int i = kend; i < n; i++) {
            double *row_i = A + i * n;
            for (int k = k0; k < kend; k++) {
                double lik = row_i[k];
                double *row_k = A + k * n;
                #pragma omp simd
                for (int j = kend; j < n; j++) {
                    row_i[j] -= lik * row_k[j];
                }
            }
        }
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
            sum -= A[i * n + j] * b[j];
        }
        b[i] = sum;
    }
}

// 后向替换
static void backward_sub(double *A, double *b, int n) {
    for (int i = n - 1; i >= 0; i--) {
        double sum = b[i];
        for (int j = i + 1; j < n; j++) {
            sum -= A[i * n + j] * b[j];
        }
        b[i] = sum / A[i * n + i];
    }
}

void my_solver(int n, double *A, double *b) {
    int *ipiv = (int*)aligned_alloc(64, n * sizeof(int));
    
    blocked_lu(A, ipiv, n);
    forward_sub(A, b, n, ipiv);
    backward_sub(A, b, n);
    
    free(ipiv);
}
