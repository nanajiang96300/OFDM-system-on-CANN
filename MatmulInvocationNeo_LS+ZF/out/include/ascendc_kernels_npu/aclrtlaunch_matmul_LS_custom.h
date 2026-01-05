#ifndef HEADER_ACLRTLAUNCH_MATMUL_LS_CUSTOM_H
#define HEADER_ACLRTLAUNCH_MATMUL_LS_CUSTOM_H
#include "acl/acl_base.h"

#ifndef ACLRT_LAUNCH_KERNEL
#define ACLRT_LAUNCH_KERNEL(kernel_func) aclrtlaunch_##kernel_func
#endif

extern "C" uint32_t aclrtlaunch_matmul_LS_custom(uint32_t blockDim, aclrtStream stream, void* pilots, void* lsMatrix, void* rxReal, void* rxImag, void* eqReal, void* eqImag, void* workspace, void* tilingGm);
#endif
