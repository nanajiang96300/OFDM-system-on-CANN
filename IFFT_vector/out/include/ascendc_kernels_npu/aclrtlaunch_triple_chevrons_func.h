
#ifndef HEADER_ACLRTLAUNCH_MATMUL_CUSTOM_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_MATMUL_CUSTOM_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_matmul_custom(uint32_t blockDim, void* stream, void* input, void* constants, void* output, void* workspace, void* tiling);

inline uint32_t matmul_custom(uint32_t blockDim, void* hold, void* stream, void* input, void* constants, void* output, void* workspace, void* tiling)
{
    (void)hold;
    return aclrtlaunch_matmul_custom(blockDim, stream, input, constants, output, workspace, tiling);
}

#endif
