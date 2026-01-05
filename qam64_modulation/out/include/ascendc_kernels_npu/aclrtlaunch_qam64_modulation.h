#ifndef HEADER_ACLRTLAUNCH_QAM64_MODULATION_H
#define HEADER_ACLRTLAUNCH_QAM64_MODULATION_H
#include "acl/acl_base.h"

#ifndef ACLRT_LAUNCH_KERNEL
#define ACLRT_LAUNCH_KERNEL(kernel_func) aclrtlaunch_##kernel_func
#endif

extern "C" uint32_t aclrtlaunch_qam64_modulation(uint32_t blockDim, aclrtStream stream, void* input_bits, void* output_real, void* output_imag);
#endif
