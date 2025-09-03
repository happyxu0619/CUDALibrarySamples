
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>
#include <algorithm>
#include <assert.h>
#include <thrust/device_ptr.h>  
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>
#include <thrust/inner_product.h>

#include "random_utils.h"
#include "cudss_state.h"
#include "solve_state.h"

double ALPHA = 0.01;
double BETA = 0.5;   
int MAXITERS = 10;
double NTTOL = 1e-7;

// 变量数量
const int n = 5;
// 约束行数
const int p = 3;

const int seed = 1;
optk::RandomGenerator random_generator(seed);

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

std::vector<double> initX() {
    // return random_generator.generateUniformRealVector(n);
    return {0.67, 0.42, 0.56, 0.14, 0.20};
}

std::vector<std::vector<double>> initA() {
    // std::vector<std::vector<double>> A;
    // for (int i = 0; i < p; ++i) {
    //     A.emplace_back(random_generator.generateUniformRealVector(n, 0.0, 2.0));
    // }
    // return A;
    return {
        {0.83, 1.44, 0.00, 0.60, 0.29},
        {0.18, 0.37, 0.69, 0.79, 1.08},
        {0.84, 1.37, 0.41, 1.76, 0.05}
    };
}

int main (int argc, char *argv[]) {
    printf("---------------------------------------------------------\n");
    printf("cuDSS newton method: with equal constraints\n");
    printf("---------------------------------------------------------\n");

    std::vector<double> x_0 = initX();
    std::vector<std::vector<double>> A = initA();
    printf("----------------------随机数据准备完成-----------------------\n");

    optk::SolveState solve_state(n, p, x_0, A);
    double* csr_values_ptr_d = thrust::raw_pointer_cast(solve_state.csr_values_vector_d.data());
    double * x_ptr_d = thrust::raw_pointer_cast(solve_state.x_vector_d.data());
    printf("----------------------device数据准备完成-----------------------\n");

    int kkt_row_num = n + p;
    int kkt_nnz = n + n * p;
    optk::CudssState cudss_state(kkt_row_num, kkt_nnz, 
                                thrust::raw_pointer_cast(solve_state.rhs_vector_d.data()), 
                                thrust::raw_pointer_cast(solve_state.kkt_sol_vector_d.data()),
                                thrust::raw_pointer_cast(solve_state.csr_offsets_vector_d.data()), 
                                thrust::raw_pointer_cast(solve_state.csr_columns_vector_d.data()),
                                csr_values_ptr_d);
    printf("----------------------cudss数据构建完成-----------------------\n");

    std::vector<double> t_values;
    std::vector<double> f_values;
    std::vector<double> fprime_values;
    for (size_t i = 0; i < MAXITERS; i++) {
        printf("开始迭代, i=%d\n", i);
        double val = thrust::transform_reduce(solve_state.x_vector_d.begin(), 
            solve_state.x_vector_d.end(), x_log_x(), 0.0, thrust::plus<double>());
        f_values.emplace_back(val);
        
        // 更新rhs = [-grad, 0]
        thrust::transform(solve_state.x_vector_d.begin(), solve_state.x_vector_d.end(), 
            solve_state.rhs_vector_d.begin(), 
            [=] __device__ (double x) { return -(1.0 + ::log(x)); });
        thrust::fill(solve_state.rhs_vector_d.begin() + n, solve_state.rhs_vector_d.begin() + n + p, 0.0);
        // 更新hessian
        if (i > 0) {
            thrust::for_each(
                thrust::make_counting_iterator(0),
                thrust::make_counting_iterator(n),
                [=] __device__ (int i) {
                    csr_values_ptr_d[i * (p + 1)] = 1.0 / x_ptr_d[i];
                }
            );
        }

        cudss_state.solve(i == 0);
        printf("----------------------device求解完成-----------------------\n");

        // fprime = v @ grad
        double fprime = - thrust::inner_product(solve_state.kkt_sol_vector_d.begin(), 
                                                solve_state.kkt_sol_vector_d.begin() + n, 
                                                solve_state.rhs_vector_d.begin(), 0.0);
        fprime_values.emplace_back(fprime);
        printf("fprime=%1.6e\n", fprime);
        if (std::abs(fprime) < NTTOL) {
            break;
        }

        double t = 1.0;
        int count = 0;
        while (true && count++ < 10) {
            thrust::transform(solve_state.x_vector_d.begin(), solve_state.x_vector_d.end(), 
                solve_state.kkt_sol_vector_d.begin(), solve_state.xtv.begin(),
                [=] __device__ (double x, double v) { return x + t * v; });
            double min_val = *thrust::min_element(solve_state.xtv.begin(), solve_state.xtv.end());
            printf("count=%d, min_val=%f, t=%f\n", count, min_val, t);
            if (min_val > 1e-8) {
                break;
            }
            t *= BETA;
        }
        printf("可行 t=%f\n", t);

        count = 0;
        while (true && count++ < 10) {
            thrust::transform(solve_state.x_vector_d.begin(), solve_state.x_vector_d.end(), 
                                solve_state.kkt_sol_vector_d.begin(), solve_state.xtv.begin(), 
                                [=] __device__ (double x, double v) { return x + t * v; });
            thrust::transform(solve_state.xtv.begin(), solve_state.xtv.end(), solve_state.log_term.begin(),
                [] __device__ (double a) {
                    return a > 1e-16 ? a * log(a) : 0.0;
                });
            double res = thrust::reduce(solve_state.log_term.begin(), solve_state.log_term.end(), 
                                        0.0, thrust::plus<double>());
            double right = val + t * ALPHA * fprime;
            printf("count=%d, res=%f, right=%f, t=%f\n", count, res, right, t);
            if (res < right) {
                break;
            }
            t *= BETA;
        }
        printf("line search t=%f\n", t);
        
        t_values.emplace_back(t);
        thrust::transform(solve_state.x_vector_d.begin(), solve_state.x_vector_d.end(),
                            solve_state.kkt_sol_vector_d.begin(), solve_state.x_vector_d.begin(),
                            [=] __device__ (double x, double v) { return x + t * v; });
    }
    printf("----------------------newton求解完成-----------------------\n");
    
    /* Destroying opaque objects, matrix wrappers and the cuDSS library handle */
    cudss_state.destory();

    print_vector("fprime_values", fprime_values);
    print_vector("f_values", f_values);
    print_vector("t_values", t_values);
}