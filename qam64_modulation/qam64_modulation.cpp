/**
 * @file qam64_modulation_vectorized.cpp
 * QAM64调制算子 - AI Core向量化优化版本
 */

#include "kernel_operator.h"

// 常量定义
constexpr int32_t BITS_PER_SYMBOL = 6;
constexpr int32_t NUM_SYMBOLS_PER_BATCH = 240;
constexpr int32_t BATCH_SIZE = 1024;
constexpr int32_t TOTAL_SYMBOLS = BATCH_SIZE * NUM_SYMBOLS_PER_BATCH;
constexpr int32_t TOTAL_BITS = TOTAL_SYMBOLS * BITS_PER_SYMBOL;

constexpr int32_t USE_CORE_NUM = 8;
constexpr int32_t BLOCK_LENGTH = TOTAL_SYMBOLS / USE_CORE_NUM;
constexpr int32_t TILE_NUM = 4;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM;

constexpr float NORMALIZATION_FACTOR = 1.0f / 6.48074069840786f;

// ?? 向量化参数
constexpr int32_t VECTOR_LENGTH = 64;  // 一次处理64个符号
constexpr int32_t NUM_VECTORS_PER_TILE = TILE_LENGTH / VECTOR_LENGTH;

class KernelQAM64Modulation {
public:
    __aicore__ inline KernelQAM64Modulation() {}
    
    __aicore__ inline void Init(GM_ADDR input_bits, GM_ADDR output_real, 
                               GM_ADDR output_imag, AscendC::TPipe *pipe)
    {
        // 设置全局内存缓冲区
        inputBitsGm.SetGlobalBuffer((__gm__ uint8_t *)input_bits + BLOCK_LENGTH * BITS_PER_SYMBOL * AscendC::GetBlockIdx(), 
                                   BLOCK_LENGTH * BITS_PER_SYMBOL);
        outputRealGm.SetGlobalBuffer((__gm__ half *)output_real + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        outputImagGm.SetGlobalBuffer((__gm__ half *)output_imag + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        
        // ?? 优化：调整缓冲区大小以匹配向量化
        pipe->InitBuffer(inQueueBits, BUFFER_NUM, TILE_LENGTH * BITS_PER_SYMBOL * sizeof(uint8_t));
        pipe->InitBuffer(outQueueReal, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe->InitBuffer(outQueueImag, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe->InitBuffer(tempBuf, TILE_LENGTH * sizeof(half) * 2);
        
        // ?? 新增：向量化查找表缓冲区
        pipe->InitBuffer(grayLutBuf, 8 * sizeof(half));  // 8个星座点的查找表
        
        this->pipe = pipe;
        
        // ?? 初始化向量化查找表
        InitGrayLookupTable();
    }
    
    __aicore__ inline void Process() {
        int32_t loopCount = TILE_NUM * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            ComputeVectorized(i);  // 使用向量化计算
            CopyOut(i);
        }
    }

private:
    // 向量化查找表初始化
    __aicore__ inline void InitGrayLookupTable() {
        AscendC::LocalTensor<half> grayLut = grayLutBuf.Get<half>(8);
        
        // 预计算归一化后的星座点值
        const int8_t gray_levels[8] = {-7, -5, -3, -1, 1, 3, 5, 7};
        for (int i = 0; i < 8; ++i) {
            grayLut.SetValue(i, static_cast<half>(gray_levels[i] * NORMALIZATION_FACTOR));
        }
    }
    
    // 向量化数据搬入
    __aicore__ inline void CopyIn(int32_t progress) {
        AscendC::LocalTensor<uint8_t> bitsLocal = inQueueBits.AllocTensor<uint8_t>();
        
        // 使用向量化拷贝
        AscendC::DataCopy(bitsLocal, inputBitsGm[progress * TILE_LENGTH * BITS_PER_SYMBOL], 
                         TILE_LENGTH * BITS_PER_SYMBOL);
        
        inQueueBits.EnQue(bitsLocal);
    }
    
    // 向量化QAM64调制计算
    __aicore__ inline void ComputeVectorized(int32_t progress) {
        AscendC::LocalTensor<uint8_t> bitsLocal = inQueueBits.DeQue<uint8_t>();
        AscendC::LocalTensor<half> outputRealLocal = outQueueReal.AllocTensor<half>();
        AscendC::LocalTensor<half> outputImagLocal = outQueueImag.AllocTensor<half>();
        AscendC::LocalTensor<half> grayLut = grayLutBuf.Get<half>(8);
        
        // 使用向量化临时缓冲区
        AscendC::LocalTensor<half> temp = tempBuf.Get<half>(TILE_LENGTH * 2);
        AscendC::LocalTensor<half> iLevels = temp;
        AscendC::LocalTensor<half> qLevels = temp[TILE_LENGTH];
        
        // 向量化处理：每次处理VECTOR_LENGTH个符号
        for (int32_t vec_idx = 0; vec_idx < NUM_VECTORS_PER_TILE; ++vec_idx) {
            int32_t symbol_start = vec_idx * VECTOR_LENGTH;
            ProcessSymbolVector(bitsLocal, iLevels, qLevels, grayLut, symbol_start, VECTOR_LENGTH);
        }
        
        // 向量化拷贝到输出
        AscendC::DataCopy(outputRealLocal, iLevels, TILE_LENGTH);
        AscendC::DataCopy(outputImagLocal, qLevels, TILE_LENGTH);
        
        outQueueReal.EnQue(outputRealLocal);
        outQueueImag.EnQue(outputImagLocal);
        inQueueBits.FreeTensor(bitsLocal);
    }
    
  
    __aicore__ inline void ProcessSymbolVector(AscendC::LocalTensor<uint8_t>& bitsLocal,
                                             AscendC::LocalTensor<half>& iLevels,
                                             AscendC::LocalTensor<half>& qLevels,
                                             AscendC::LocalTensor<half>& grayLut,
                                             int32_t start_symbol, int32_t num_symbols) {
        // 使用循环展开和向量化思想处理多个符号
        #pragma unroll(4)  // 建议编译器展开循环
        for (int32_t i = 0; i < num_symbols; i += 4) {  // 每次处理4个符号
            int32_t symbol_idx = start_symbol + i;
            
           
            uint8_t bits[4][6];  // 4个符号，每个符号6比特
            
            // 批量加载比特数据
            for (int32_t sym = 0; sym < 4 && (i + sym) < num_symbols; ++sym) {
                int32_t bitStart = (symbol_idx + sym) * BITS_PER_SYMBOL;
                for (int32_t bit = 0; bit < BITS_PER_SYMBOL; ++bit) {
                    bits[sym][bit] = bitsLocal.GetValue(bitStart + bit);
                }
            }
            
            //  批量计算I、Q索引
            for (int32_t sym = 0; sym < 4 && (i + sym) < num_symbols; ++sym) {
                uint8_t iIndex = (bits[sym][0] << 2) | (bits[sym][1] << 1) | bits[sym][2];
                uint8_t qIndex = (bits[sym][3] << 2) | (bits[sym][4] << 1) | bits[sym][5];
                
              
                half iValue = grayLut.GetValue(iIndex);
                half qValue = grayLut.GetValue(qIndex);
                
                iLevels.SetValue(symbol_idx + sym, iValue);
                qLevels.SetValue(symbol_idx + sym, qValue);
            }
        }
    }
    
   
    __aicore__ inline void ExtractBitsVectorized(AscendC::LocalTensor<uint8_t>& bitsLocal,
                                               uint8_t bits[][6], 
                                               int32_t start_symbol, int32_t num_symbols) {
        //尝试连续内存访问模式
        for (int32_t sym = 0; sym < num_symbols; ++sym) {
            int32_t bitStart = (start_symbol + sym) * BITS_PER_SYMBOL;
            
           
            uint8_t bit0 = bitsLocal.GetValue(bitStart);
            uint8_t bit1 = bitsLocal.GetValue(bitStart + 1);
            uint8_t bit2 = bitsLocal.GetValue(bitStart + 2);
            uint8_t bit3 = bitsLocal.GetValue(bitStart + 3);
            uint8_t bit4 = bitsLocal.GetValue(bitStart + 4);
            uint8_t bit5 = bitsLocal.GetValue(bitStart + 5);
            
            bits[sym][0] = bit0; bits[sym][1] = bit1; bits[sym][2] = bit2;
            bits[sym][3] = bit3; bits[sym][4] = bit4; bits[sym][5] = bit5;
        }
    }
    
    __aicore__ inline void CopyOut(int32_t progress) {
        AscendC::LocalTensor<half> outputRealLocal = outQueueReal.DeQue<half>();
        AscendC::LocalTensor<half> outputImagLocal = outQueueImag.DeQue<half>();
        
        // ?? 向量化拷贝输出
        AscendC::DataCopy(outputRealGm[progress * TILE_LENGTH], outputRealLocal, TILE_LENGTH);
        AscendC::DataCopy(outputImagGm[progress * TILE_LENGTH], outputImagLocal, TILE_LENGTH);
        
        outQueueReal.FreeTensor(outputRealLocal);
        outQueueImag.FreeTensor(outputImagLocal);
    }

private:
    AscendC::TPipe *pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueBits;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueReal, outQueueImag;
    AscendC::TBuf<> tempBuf;
    AscendC::TBuf<> grayLutBuf;
    AscendC::GlobalTensor<uint8_t> inputBitsGm;
    AscendC::GlobalTensor<half> outputRealGm, outputImagGm;
};

extern "C" __global__ __aicore__ void qam64_modulation(GM_ADDR input_bits, 
                                                     GM_ADDR output_real, 
                                                     GM_ADDR output_imag)
{
    AscendC::TPipe pipe;
    KernelQAM64Modulation op;
    op.Init(input_bits, output_real, output_imag, &pipe);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void qam64_modulation_do(uint32_t block_dim, void *stream, 
                        uint8_t *input_bits, 
                        uint8_t *output_real, 
                        uint8_t *output_imag)
{
    qam64_modulation<<<block_dim, nullptr, stream>>>(input_bits, output_real, output_imag);
}
#endif