#include "kernel_operator.h"

// 基础常量定义
constexpr int32_t NUM_SUBCARRIERS = 256;
constexpr int32_t BATCH_SIZE = 1192; 
constexpr int32_t USE_CORE_NUM = 8;

// 计算得出的常量
constexpr int32_t BATCH_PER_CORE = BATCH_SIZE / USE_CORE_NUM;        // 149
constexpr int32_t BLOCK_LENGTH = BATCH_PER_CORE * NUM_SUBCARRIERS;  // 38144
constexpr int32_t TILE_LENGTH = NUM_SUBCARRIERS;                    // 256 (1个Batch)
constexpr int32_t BUFFER_NUM = 2;                                   // 双缓冲

class KernelZFEqualization {
public:
    __aicore__ inline KernelZFEqualization() {}
    
    __aicore__ inline void Init(GM_ADDR h_real, GM_ADDR h_imag, 
                                GM_ADDR y_real, GM_ADDR y_imag,
                                GM_ADDR x_hat_real, GM_ADDR x_hat_imag,
                                AscendC::TPipe *pipe)
    {
        m_pipe = pipe; // 保存 pipe 指针
        
        // 计算每个核的起始偏移
        int32_t blockOffset = BLOCK_LENGTH * AscendC::GetBlockIdx();
        
        // 全局内存绑定
        hRealGm.SetGlobalBuffer((__gm__ half *)h_real + blockOffset, BLOCK_LENGTH);
        hImagGm.SetGlobalBuffer((__gm__ half *)h_imag + blockOffset, BLOCK_LENGTH);
        yRealGm.SetGlobalBuffer((__gm__ half *)y_real + blockOffset, BLOCK_LENGTH);
        yImagGm.SetGlobalBuffer((__gm__ half *)y_imag + blockOffset, BLOCK_LENGTH);
        xHatRealGm.SetGlobalBuffer((__gm__ half *)x_hat_real + blockOffset, BLOCK_LENGTH);
        xHatImagGm.SetGlobalBuffer((__gm__ half *)x_hat_imag + blockOffset, BLOCK_LENGTH);
        
        // 队列初始化
        uint32_t dataSize = TILE_LENGTH * sizeof(half);
        m_pipe->InitBuffer(inQueueHReal, BUFFER_NUM, dataSize);
        m_pipe->InitBuffer(inQueueHImag, BUFFER_NUM, dataSize);
        m_pipe->InitBuffer(inQueueYReal, BUFFER_NUM, dataSize);
        m_pipe->InitBuffer(inQueueYImag, BUFFER_NUM, dataSize);
        
        m_pipe->InitBuffer(outQueueXHatReal, BUFFER_NUM, dataSize);
        m_pipe->InitBuffer(outQueueXHatImag, BUFFER_NUM, dataSize);
        
        // 【关键修改】临时缓冲区扩容
        // 我们需要 5 个独立变量: magSq, recip, numR, numI, aux
        // 5 * 256 * 2 = 2560 bytes，给大一点 8 倍安全
        m_pipe->InitBuffer(tempBuf, dataSize * 8); 
    }
    
    __aicore__ inline void Process() {
        int32_t loopCount = BATCH_PER_CORE; 
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> hRealLocal = inQueueHReal.AllocTensor<half>();
        AscendC::LocalTensor<half> hImagLocal = inQueueHImag.AllocTensor<half>();
        AscendC::LocalTensor<half> yRealLocal = inQueueYReal.AllocTensor<half>();
        AscendC::LocalTensor<half> yImagLocal = inQueueYImag.AllocTensor<half>();
        
        AscendC::DataCopy(hRealLocal, hRealGm[progress * TILE_LENGTH], TILE_LENGTH);
        AscendC::DataCopy(hImagLocal, hImagGm[progress * TILE_LENGTH], TILE_LENGTH);
        AscendC::DataCopy(yRealLocal, yRealGm[progress * TILE_LENGTH], TILE_LENGTH);
        AscendC::DataCopy(yImagLocal, yImagGm[progress * TILE_LENGTH], TILE_LENGTH);
        
        inQueueHReal.EnQue(hRealLocal);
        inQueueHImag.EnQue(hImagLocal);
        inQueueYReal.EnQue(yRealLocal);
        inQueueYImag.EnQue(yImagLocal);
    }
    
    __aicore__ inline void Compute(int32_t progress)
    {
        // 1. 取数据
        AscendC::LocalTensor<half> hR = inQueueHReal.DeQue<half>();
        AscendC::LocalTensor<half> hI = inQueueHImag.DeQue<half>();
        AscendC::LocalTensor<half> yR = inQueueYReal.DeQue<half>();
        AscendC::LocalTensor<half> yI = inQueueYImag.DeQue<half>();
        
        AscendC::LocalTensor<half> xR = outQueueXHatReal.AllocTensor<half>();
        AscendC::LocalTensor<half> xI = outQueueXHatImag.AllocTensor<half>();
        
        // 2. 【关键修改】分配独立的中间变量，杜绝内存踩踏
        AscendC::LocalTensor<half> tmp = tempBuf.Get<half>();
        AscendC::LocalTensor<half> magSq = tmp[0];              // 分母 |H|^2
        AscendC::LocalTensor<half> recip = tmp[TILE_LENGTH];    // 倒数 1/Denom
        AscendC::LocalTensor<half> numR  = tmp[TILE_LENGTH*2];  // 分子实部
        AscendC::LocalTensor<half> numI  = tmp[TILE_LENGTH*3];  // 分子虚部
        AscendC::LocalTensor<half> aux   = tmp[TILE_LENGTH*4];  // 辅助变量 (乘法中间结果)
        
        // --- 算法逻辑: X = Y / H = (Y * conj(H)) / (|H|^2 + eps) ---
        
        // Step A: 计算分母 Denominator = |H|^2 + eps
        // magSq = hR^2 + hI^2
        AscendC::Mul(magSq, hR, hR, TILE_LENGTH);
        AscendC::Mul(aux,   hI, hI, TILE_LENGTH);
        AscendC::Add(magSq, magSq, aux, TILE_LENGTH);
        
        // 加 Epsilon (1e-3) 防止除零和溢出
        AscendC::Adds(magSq, magSq, (half)1e-3, TILE_LENGTH);
        
        // 求倒数
        AscendC::Reciprocal(recip, magSq, TILE_LENGTH);
        
        // Step B: 计算分子 Numerator = Y * conj(H)
        // 分子实部: numR = yR*hR + yI*hI
        AscendC::Mul(numR, yR, hR, TILE_LENGTH);
        AscendC::Mul(aux,  yI, hI, TILE_LENGTH);
        AscendC::Add(numR, numR, aux, TILE_LENGTH);
        
        // 分子虚部: numI = yI*hR - yR*hI
        AscendC::Mul(numI, yI, hR, TILE_LENGTH);
        AscendC::Mul(aux,  yR, hI, TILE_LENGTH);
        AscendC::Sub(numI, numI, aux, TILE_LENGTH);
        
        // Step C: 最终除法 Result = Num * Recip
        AscendC::Mul(xR, numR, recip, TILE_LENGTH);
        AscendC::Mul(xI, numI, recip, TILE_LENGTH);
        
        // 3. 存结果 & 释放
        outQueueXHatReal.EnQue(xR);
        outQueueXHatImag.EnQue(xI);
        
        inQueueHReal.FreeTensor(hR);
        inQueueHImag.FreeTensor(hI);
        inQueueYReal.FreeTensor(yR);
        inQueueYImag.FreeTensor(yI);
    }
    
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> xR = outQueueXHatReal.DeQue<half>();
        AscendC::LocalTensor<half> xI = outQueueXHatImag.DeQue<half>();
        
        AscendC::DataCopy(xHatRealGm[progress * TILE_LENGTH], xR, TILE_LENGTH);
        AscendC::DataCopy(xHatImagGm[progress * TILE_LENGTH], xI, TILE_LENGTH);
        
        outQueueXHatReal.FreeTensor(xR);
        outQueueXHatImag.FreeTensor(xI);
    }

private:
    AscendC::TPipe *m_pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueHReal, inQueueHImag;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueYReal, inQueueYImag;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueXHatReal, outQueueXHatImag;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tempBuf;
    
    AscendC::GlobalTensor<half> hRealGm, hImagGm, yRealGm, yImagGm;
    AscendC::GlobalTensor<half> xHatRealGm, xHatImagGm;
};

extern "C" __global__ __aicore__ void zf_equalization(GM_ADDR h_real, GM_ADDR h_imag,
                                                      GM_ADDR y_real, GM_ADDR y_imag,
                                                      GM_ADDR x_hat_real, GM_ADDR x_hat_imag)
{
    AscendC::TPipe pipe;
    KernelZFEqualization op;
    op.Init(h_real, h_imag, y_real, y_imag, x_hat_real, x_hat_imag, &pipe);
    op.Process();
}