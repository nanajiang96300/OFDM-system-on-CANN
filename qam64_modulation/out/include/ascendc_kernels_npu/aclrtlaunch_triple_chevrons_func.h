
#ifndef HEADER_ACLRTLAUNCH_QAM64_MODULATION_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_QAM64_MODULATION_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_qam64_modulation(uint32_t blockDim, void* stream, void* input_bits, void* output_real, void* output_imag);

inline uint32_t qam64_modulation(uint32_t blockDim, void* hold, void* stream, void* input_bits, void* output_real, void* output_imag)
{
    (void)hold;
    return aclrtlaunch_qam64_modulation(blockDim, stream, input_bits, output_real, output_imag);
}

#endif
