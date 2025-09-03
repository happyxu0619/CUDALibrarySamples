#pragma once

#include <vector>
#include <thrust/device_vector.h>


namespace optk {
class SolveState{
public:
    const int n;
    const int p;
    const int kkt_row_num;
    const int kkt_nnz;

    thrust::device_vector<int>    csr_offsets_vector_d;
    thrust::device_vector<int>    csr_columns_vector_d;
    thrust::device_vector<double> csr_values_vector_d;
    thrust::device_vector<double> rhs_vector_d;
    thrust::device_vector<double> kkt_sol_vector_d;
    thrust::device_vector<double> x_vector_d;
    thrust::device_vector<double> xtv;
    thrust::device_vector<double> log_term;

    // 构造函数
    SolveState(int n, int p,
                std::vector<double>& x, 
                std::vector<std::vector<double>>& A) 
        : n(n)
        , p(p)
        , kkt_row_num(n + p)      
        , kkt_nnz(n + n * p)       
        , csr_offsets_vector_d(kkt_row_num + 1)
        , csr_columns_vector_d(kkt_nnz)
        , csr_values_vector_d(kkt_nnz)
        , rhs_vector_d(kkt_row_num)
        , kkt_sol_vector_d(kkt_row_num)
        , x_vector_d(x.begin(), x.end())
        , xtv(n)
        , log_term(n)
    {
        // 初始化 KKT 矩阵结构（假设这些是全局常量或静态已知）
        std::vector<int>    csr_offsets_h(kkt_row_num + 1);
        std::vector<int>    csr_columns_h(kkt_nnz);
        std::vector<double> csr_values_h(kkt_nnz);
        initKKTMatrix(csr_offsets_h, csr_columns_h, csr_values_h, x, A);

        // 拷贝到设备
        csr_offsets_vector_d = csr_offsets_h;
        csr_columns_vector_d = csr_columns_h;
        csr_values_vector_d  = csr_values_h;
    }

    __host__ ~SolveState() {}

private:
    void initKKTMatrix(std::vector<int>& csr_offsets_h, 
                        std::vector<int>& csr_columns_h, 
                        std::vector<double>& csr_values_h, 
                        std::vector<double>& x_0, 
                        std::vector<std::vector<double>>& A) {

        // Initialize csr_offsets_h
        for (int i = 0; i < n; ++i) {
            csr_offsets_h[i] = (p + 1) * i;
        }
        for (int i = n; i <= kkt_row_num; ++i) {
            csr_offsets_h[i] = kkt_nnz;            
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
    }
};

} // namespace optk