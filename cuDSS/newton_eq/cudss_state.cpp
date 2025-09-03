
#include "cudss_state.h"

#define CUDSS_CALL_AND_CHECK(call, status, msg) \
    do { \
        status = call; \
        if (status != CUDSS_STATUS_SUCCESS) { \
            printf("Example FAILED: CUDSS call ended unsuccessfully with status = %d, details: " #msg "\n", status); \
            return; \
        } \
    } while(0);

namespace optk {
    void CudssState::solve(const bool first_time) {
        if (first_time) {
            /* Symbolic factorization */
            cudssExecute(handle, CUDSS_PHASE_ANALYSIS, solverConfig, 
                solverData, kkt_matrix, kkt_sol, kkt_rhs);
        }
        /* Factorization */
        cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, solverConfig, 
            solverData, kkt_matrix, kkt_sol, kkt_rhs);
        /* Solving */
        cudssExecute(handle, CUDSS_PHASE_SOLVE, solverConfig, 
            solverData, kkt_matrix, kkt_sol, kkt_rhs);
    }

    void CudssState::destory() {
        cudssStatus_t status = CUDSS_STATUS_SUCCESS;
        CUDSS_CALL_AND_CHECK(cudssMatrixDestroy(kkt_matrix), status, "cudssMatrixDestroy for A");
        CUDSS_CALL_AND_CHECK(cudssMatrixDestroy(kkt_rhs), status, "cudssMatrixDestroy for b");
        CUDSS_CALL_AND_CHECK(cudssMatrixDestroy(kkt_sol), status, "cudssMatrixDestroy for x");
        CUDSS_CALL_AND_CHECK(cudssDataDestroy(handle, solverData), status, "cudssDataDestroy");
        CUDSS_CALL_AND_CHECK(cudssConfigDestroy(solverConfig), status, "cudssConfigDestroy");
        CUDSS_CALL_AND_CHECK(cudssDestroy(handle), status, "cudssHandleDestroy");
    }
}