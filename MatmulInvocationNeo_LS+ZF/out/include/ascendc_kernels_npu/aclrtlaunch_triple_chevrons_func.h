
#ifndef HEADER_ACLRTLAUNCH_MATMUL_LS_CUSTOM_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_MATMUL_LS_CUSTOM_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_matmul_LS_custom(uint32_t blockDim, void* stream, void* pilots, void* lsMatrix, void* rxReal, void* rxImag, void* eqReal, void* eqImag, void* workspace, void* tilingGm);

inline uint32_t matmul_LS_custom(uint32_t blockDim, void* hold, void* stream, void* pilots, void* lsMatrix, void* rxReal, void* rxImag, void* eqReal, void* eqImag, void* workspace, void* tilingGm)
{
    (void)hold;
    return aclrtlaunch_matmul_LS_custom(blockDim, stream, pilots, lsMatrix, rxReal, rxImag, eqReal, eqImag, workspace, tilingGm);
}

#endif
