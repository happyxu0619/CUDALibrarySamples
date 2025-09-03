
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>
#include <algorithm>
#include <assert.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>  
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>
#include <thrust/inner_product.h>

#include "cudss.h"
#include "random_utils.h"

/*
    This example demonstrates basic usage of cuDSS APIs for solving
    a system of linear algebraic equations with a sparse matrix:
                                Ax = b,
    where:
        A is the sparse input matrix,
        b is the (dense) right-hand side vector (or a matrix),
        x is the (dense) solution vector (or a matrix).
*/

#define CUDSS_EXAMPLE_FREE \
    do { \
        free(csr_offsets_h); \
        free(csr_columns_h); \
        free(csr_values_h); \
        cudaFree(csr_offsets_d); \
        cudaFree(csr_columns_d); \
        cudaFree(csr_values_d); \
        cudaFree(newton_sol_values_d); \
        cudaFree(rhs_values_d); \
    } while(0);

#define CUDA_CALL_AND_CHECK(call, msg) \
    do { \
        cuda_error = call; \
        if (cuda_error != cudaSuccess) { \
            printf("Example FAILED: CUDA API returned error = %d, details: " #msg "\n", cuda_error); \
            CUDSS_EXAMPLE_FREE; \
            return -1; \
        } \
    } while(0);


#define CUDSS_CALL_AND_CHECK(call, status, msg) \
    do { \
        status = call; \
        if (status != CUDSS_STATUS_SUCCESS) { \
            printf("Example FAILED: CUDSS call ended unsuccessfully with status = %d, details: " #msg "\n", status); \
            CUDSS_EXAMPLE_FREE; \
            return -2; \
        } \
    } while(0);


// 定义一个设备函数：计算 x * log(x)，并处理 x <= 0 的情况
struct x_log_x
{
    __device__
    double operator()(const double& x) const
    {
        return (x > 1e-16) ? x * log(x) : 0.0;
    }
};


void print_vector(const std::string& name, const std::vector<double>& vec) {
    std::cout << name << ": ";
    for (const auto& value : vec) {
        std::cout << value << " ";
    }
    std::cout << std::endl;
}


int main (int argc, char *argv[]) {
    printf("---------------------------------------------------------\n");
    printf("cuDSS newton method: with equal constraints\n");
    printf("---------------------------------------------------------\n");
    cudaError_t cuda_error = cudaSuccess;
    cudssStatus_t status = CUDSS_STATUS_SUCCESS;

    double ALPHA = 0.01;
    double BETA = 0.5;   
    int MAXITERS = 10;
    double NTTOL = 1e-7;
    // 变量数量
    const int n = 5;
    // 约束行数
    const int p = 3;

    // const int seed = 1;
    // optk::RandomGenerator random_generator;
    // random_generator.setSeed(seed);
    // std::vector<double> x_0 = random_generator.generateUniformRealVector(n);
    // std::vector<std::vector<double>> A;
    // for (int i = 0; i < p; ++i) {
    //     A.emplace_back(random_generator.generateUniformRealVector(n, 0.0, 2.0));
    // }

    std::vector<double> x_0 = {0.67, 0.42, 0.56, 0.14, 0.20};
    std::vector<std::vector<double>> A = {
        {0.83, 1.44, 0.00, 0.60, 0.29},
        {0.18, 0.37, 0.69, 0.79, 1.08},
        {0.84, 1.37, 0.41, 1.76, 0.05}
    };
    printf("----------------------随机数据准备完成-----------------------\n");

    int hessian_rows = n + p;
    int hessian_nnz = n + n * p;

    int *csr_offsets_h = NULL;
    int *csr_columns_h = NULL;
    double *csr_values_h = NULL;

    int *csr_offsets_d = NULL;
    int *csr_columns_d = NULL;
    double *csr_values_d = NULL;
    double *newton_sol_values_d = NULL, *rhs_values_d = NULL;

    /* Allocate host memory for the sparse input matrix hessian,
       right-hand side x and solution b*/
    csr_offsets_h = (int*)malloc((hessian_rows + 1) * sizeof(int));
    csr_columns_h = (int*)malloc(hessian_nnz * sizeof(int));
    csr_values_h = (double*)malloc(hessian_nnz * sizeof(double));
    if (!csr_offsets_h || ! csr_columns_h || !csr_values_h) {
        printf("Error: host memory allocation failed\n");
        return -1;
    }

    // Initialize csr_offsets_h
    for (int i = 0; i < n; ++i) {
      csr_offsets_h[i] = (p + 1) * i;
    }
    for (int i = n; i <= hessian_rows; ++i) {
        csr_offsets_h[i] = hessian_nnz;            
    }      

    // Initialize csr_columns_h, csr_values_h
    int nnz_index = 0;
    for (int i = 0; i < n; ++i) {
        csr_columns_h[nnz_index] = i;
        csr_values_h[nnz_index++] = 1.0 / x_0[i];
        for (int j = 0; j < p; ++j) {
            csr_columns_h[nnz_index] = j + n;
            csr_values_h[nnz_index++] = A[j][i];
        }
    }

    printf("----------------------host数据准备完成-----------------------\n");


    /* Allocate device memory for hessian, x and b */
    CUDA_CALL_AND_CHECK(cudaMalloc(&csr_offsets_d, (hessian_rows + 1) * sizeof(int)),
                        "cudaMalloc for csr_offsets");
    CUDA_CALL_AND_CHECK(cudaMalloc(&csr_columns_d, hessian_nnz * sizeof(int)),
                        "cudaMalloc for csr_columns");
    CUDA_CALL_AND_CHECK(cudaMalloc(&csr_values_d, hessian_nnz * sizeof(double)),
                        "cudaMalloc for csr_values");
    CUDA_CALL_AND_CHECK(cudaMalloc(&rhs_values_d, hessian_rows * sizeof(double)),
                        "cudaMalloc for b_values");
    CUDA_CALL_AND_CHECK(cudaMalloc(&newton_sol_values_d, hessian_rows * sizeof(double)),
                        "cudaMalloc for x_values");

    /* Copy host memory to device for hessian and b */
    CUDA_CALL_AND_CHECK(cudaMemcpy(csr_offsets_d, csr_offsets_h, (hessian_rows + 1) * sizeof(int),
                        cudaMemcpyHostToDevice), "cudaMemcpy for csr_offsets");
    CUDA_CALL_AND_CHECK(cudaMemcpy(csr_columns_d, csr_columns_h, hessian_nnz * sizeof(int),
                        cudaMemcpyHostToDevice), "cudaMemcpy for csr_columns");
    CUDA_CALL_AND_CHECK(cudaMemcpy(csr_values_d, csr_values_h, hessian_nnz * sizeof(double),
                        cudaMemcpyHostToDevice), "cudaMemcpy for csr_values");

    thrust::device_vector<double> grad(n);
    // 存储v_ptr和rhs
    thrust::device_ptr<double> v_ptr(newton_sol_values_d);
    thrust::device_ptr<double> rhs_ptr(rhs_values_d);
    thrust::device_ptr<double> csr_values_ptr(csr_values_d);
    // 存储x, x + tv
    thrust::device_vector<double> d_x(x_0.begin(), x_0.end());
    double* d_x_ptr = thrust::raw_pointer_cast(d_x.data());
    thrust::device_vector<double> xtv(n);
    thrust::device_vector<double> log_term(n);
    printf("----------------------device数据准备完成-----------------------\n");

    /* Create a CUDA stream */
    cudaStream_t stream = NULL;
    CUDA_CALL_AND_CHECK(cudaStreamCreate(&stream), "cudaStreamCreate");
    /* Creating the cuDSS library handle */
    cudssHandle_t handle;
    CUDSS_CALL_AND_CHECK(cudssCreate(&handle), status, "cudssCreate");
    /* (optional) Setting the custom stream for the library handle */
    CUDSS_CALL_AND_CHECK(cudssSetStream(handle, stream), status, "cudssSetStream");

    /* Creating cuDSS solver configuration and data objects */
    cudssConfig_t solverConfig;
    cudssData_t solverData;
    CUDSS_CALL_AND_CHECK(cudssConfigCreate(&solverConfig), status, "cudssConfigCreate");
    CUDSS_CALL_AND_CHECK(cudssDataCreate(handle, &solverData), status, "cudssDataCreate");

    /* Create matrix objects for the right-hand side b and solution x (as dense matrices). */
    cudssMatrix_t kkt_sol, kkt_rhs;
    int64_t nrows = hessian_rows, ncols = hessian_rows;
    int ldb = nrows, ldx = ncols;
    CUDSS_CALL_AND_CHECK(cudssMatrixCreateDn(&kkt_rhs, nrows, 1, ldb, rhs_values_d, CUDA_R_64F,
                         CUDSS_LAYOUT_COL_MAJOR), status, "cudssMatrixCreateDn for b");
    CUDSS_CALL_AND_CHECK(cudssMatrixCreateDn(&kkt_sol, ncols, 1, ldx, newton_sol_values_d, CUDA_R_64F,
                         CUDSS_LAYOUT_COL_MAJOR), status, "cudssMatrixCreateDn for x");

    /* Create a matrix object for the sparse input matrix. */
    cudssMatrix_t kkt_matrix;
    cudssMatrixType_t mtype     = CUDSS_MTYPE_SYMMETRIC;
    cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;
    cudssIndexBase_t base       = CUDSS_BASE_ZERO;
    CUDSS_CALL_AND_CHECK(cudssMatrixCreateCsr(&kkt_matrix, nrows, ncols, hessian_nnz, csr_offsets_d, NULL,
                         csr_columns_d, csr_values_d, CUDA_R_32I, CUDA_R_64F, mtype, mview,
                         base), status, "cudssMatrixCreateCsr");
    printf("----------------------cudss数据构建完成-----------------------\n");
    
    std::vector<double> t_values;
    std::vector<double> f_values;
    std::vector<double> fprime_values;
    for (size_t i = 0; i < MAXITERS; i++) {
        double val = thrust::transform_reduce(d_x.begin(), d_x.end(), x_log_x(),                      
            0.0, thrust::plus<double>());
        f_values.emplace_back(val);
        
        // 更新rhs
        thrust::transform(d_x.begin(), d_x.end(), grad.begin(), 
            [=] __device__ (double x) { return 1.0 + ::log(x); });
        thrust::transform(grad.begin(), grad.end(), rhs_ptr,
            [=] __device__ (double g) { return -g; });
        thrust::fill(rhs_ptr + n, rhs_ptr + n + p, 0.0);
        // 更新hessian
        thrust::for_each(
            thrust::make_counting_iterator(0),
            thrust::make_counting_iterator(n),
            [=] __device__ (int i) {
                csr_values_d[i * (p + 1)] = 1.0 / d_x_ptr[i];
            }
        );

        /* Symbolic factorization */
        CUDSS_CALL_AND_CHECK(cudssExecute(handle, CUDSS_PHASE_ANALYSIS, solverConfig, solverData,
                            kkt_matrix, kkt_sol, kkt_rhs), status, "cudssExecute for analysis");
        /* Factorization */
        CUDSS_CALL_AND_CHECK(cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, solverConfig,
                            solverData, kkt_matrix, kkt_sol, kkt_rhs), status, "cudssExecute for factor");
        /* Solving */
        CUDSS_CALL_AND_CHECK(cudssExecute(handle, CUDSS_PHASE_SOLVE, solverConfig, solverData,
                            kkt_matrix, kkt_sol, kkt_rhs), status, "cudssExecute for solve");
        printf("----------------------device求解完成-----------------------\n");

        double fprime = thrust::inner_product(grad.begin(), grad.end(), v_ptr, 0.0);
        fprime_values.emplace_back(fprime);
        printf("fprime=%1.6e\n", fprime);
        if (std::abs(fprime) < NTTOL) {
            break;
        }

        double t = 1.0;
        int count = 0;
        while (true && count++ < 10) {
            thrust::transform(d_x.begin(), d_x.end(), v_ptr, xtv.begin(),
                [=] __device__ (double x, double v) { return x + t * v; });

            std::vector<double> h_x(n);
            thrust::copy(d_x.begin(), d_x.end(), h_x.begin());
            print_vector("h_x", h_x);

            std::vector<double> h_v(n+p);
            thrust::copy(v_ptr, v_ptr + n + p, h_v.begin()); 
            print_vector("h_v", h_v);

            std::vector<double> h_xtv(n);
            thrust::copy(xtv.begin(), xtv.end(), h_xtv.begin());
            print_vector("h_xtv", h_xtv);

            double min_val = *thrust::min_element(xtv.begin(), xtv.end());
            printf("count=%d, min_val=%f, t=%f\n", count, min_val, t);
            if (min_val > 1e-8) {
                break;
            }
            t *= BETA;
        }
        printf("可行 t=%f\n", t);

        count = 0;
        while (true && count++ < 10) {
            thrust::transform(d_x.begin(), d_x.end(), v_ptr, xtv.begin(), 
                [=] __device__ (double x, double v) { return x + t * v; });
            thrust::transform(xtv.begin(), xtv.end(), log_term.begin(),
                [] __device__ (double a) {
                    return a > 1e-16 ? a * log(a) : 0.0;
                });
            double res = thrust::reduce(log_term.begin(), log_term.end(), 0.0, thrust::plus<double>());
            double right = val + t * ALPHA * fprime;
            printf("count=%d, res=%f, right=%f, t=%f\n", count, res, right, t);
            if (res < right) {
                break;
            }
            t *= BETA;
        }
        printf("line search t=%f\n", t);
        
        t_values.emplace_back(t);
        thrust::transform(d_x.begin(), d_x.end(), v_ptr, d_x.begin(),
            [=] __device__ (double x, double v) { return x + t * v; });
    }

    /* Destroying opaque objects, matrix wrappers and the cuDSS library handle */
    CUDSS_CALL_AND_CHECK(cudssMatrixDestroy(kkt_matrix), status, "cudssMatrixDestroy for A");
    CUDSS_CALL_AND_CHECK(cudssMatrixDestroy(kkt_rhs), status, "cudssMatrixDestroy for b");
    CUDSS_CALL_AND_CHECK(cudssMatrixDestroy(kkt_sol), status, "cudssMatrixDestroy for x");
    CUDSS_CALL_AND_CHECK(cudssDataDestroy(handle, solverData), status, "cudssDataDestroy");
    CUDSS_CALL_AND_CHECK(cudssConfigDestroy(solverConfig), status, "cudssConfigDestroy");
    CUDSS_CALL_AND_CHECK(cudssDestroy(handle), status, "cudssHandleDestroy");

    CUDA_CALL_AND_CHECK(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    printf("----------------------device数据同步完成-----------------------\n");
    
    print_vector("fprime_values", fprime_values);
    print_vector("f_values", f_values);
    print_vector("t_values", t_values);
    /* Release the data allocated on the user side */
    CUDSS_EXAMPLE_FREE;
}
