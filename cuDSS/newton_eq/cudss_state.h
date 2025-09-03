#pragma once

#include <stdio.h>
#include <cuda_runtime.h>
#include <cudss.h>

namespace optk {
class CudssState {
    public:
        cudaStream_t stream;
        cudssHandle_t handle;
        cudssConfig_t solverConfig;
        cudssData_t solverData;
        cudssMatrix_t kkt_sol;
        cudssMatrix_t kkt_rhs;
        cudssMatrix_t kkt_matrix;


        CudssState(int kkt_row_num, int kkt_nnz, double* rhs_ptr, double* kkt_sol_ptr, 
                    int* csr_offsets_ptr, int* csr_columns_ptr, double* csr_values_ptr) {
            /* Creating the cuDSS library handle */
            /* Create a CUDA stream */
            cudaStreamCreate(&stream);
            /* Creating the cuDSS library handle */
            cudssCreate(&handle);
            /* (optional) Setting the custom stream for the library handle */
            cudssSetStream(handle, stream);
            /* Creating cuDSS solver configuration and data objects */
            cudssConfigCreate(&solverConfig);
            cudssDataCreate(handle, &solverData);

            /* Create matrix objects for the right-hand side b and solution x (as dense matrices). */
            int64_t nrows = kkt_row_num, ncols = kkt_row_num;
            int ldb = nrows, ldx = ncols;
            cudssMatrixCreateDn(&kkt_rhs, nrows, 1, ldb, rhs_ptr, 
                                    CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR);
            cudssMatrixCreateDn(&kkt_sol, ncols, 1, ldx, kkt_sol_ptr, 
                                    CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR);

            /* Create a matrix object for the sparse input matrix. */
            cudssMatrixType_t mtype     = CUDSS_MTYPE_SYMMETRIC;
            cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;
            cudssIndexBase_t base       = CUDSS_BASE_ZERO;
            cudssMatrixCreateCsr(&kkt_matrix, nrows, ncols, kkt_nnz, 
                                    csr_offsets_ptr, NULL, csr_columns_ptr, csr_values_ptr, 
                                    CUDA_R_32I, CUDA_R_64F, mtype, mview, base);
        } 
    
        void solve(const bool first_time);

        void destory();
};

} // namespace optk