#include "kernel_operator.h"
#include "matmul_custom_tiling.h"

using namespace AscendC;

constexpr int32_t FFT_N  = 256;
// gen_data 中定义 PAD_LEN = 128, STAGES = 8
// 实部总大小 = 8 * 128 * 2 = 2048 字节
constexpr uint32_t CONST_HALF_SIZE = 8 * 128; // 1024 个 half
constexpr uint32_t CONST_BYTES  = 4096;       // 1024实部 + 1024虚部 = 2048个half = 4096 bytes

constexpr uint32_t VEC_LEN = 64;

class FftKernel {
public:
    __aicore__ inline FftKernel() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR constants, GM_ADDR output, GM_ADDR tilingGm)
    {
        // 1. 获取 Tiling
        __gm__ uint8_t* tptr = (__gm__ uint8_t*)tilingGm;
        __gm__ FftTilingData* t = (__gm__ FftTilingData*)(tptr + FFT_TILING_OFFSET);

        m_totalBatch   = t->totalBatch;
        m_batchPerCore = t->batchPerCore;
        m_tileNum      = t->tileNum;
        m_batchPerTile = t->batchPerTile;

        uint32_t coreIdx = GetBlockIdx();
        uint32_t coreOffsetElem = coreIdx * m_batchPerCore * FFT_N * 2;

        // 2. 设置 Global Buffer
        gm_in.SetGlobalBuffer((__gm__ half*)input + coreOffsetElem, m_batchPerCore * FFT_N * 2);
        gm_const.SetGlobalBuffer((__gm__ uint8_t*)constants, CONST_BYTES);
        gm_out.SetGlobalBuffer((__gm__ half*)output + coreOffsetElem, m_batchPerCore * FFT_N * 2);

        // 3. Init Pipe
        pipe.InitBuffer(constQueue, 1, CONST_BYTES);
        
        uint32_t tileBytes = m_batchPerTile * FFT_N * 2 * sizeof(half);
        pipe.InitBuffer(inQueue, 2, tileBytes);
        pipe.InitBuffer(outQueue, 2, tileBytes); 

        pipe.InitBuffer(tmpBuf, (3 * VEC_LEN) * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        LoadConstants();
        PipeBarrier<PIPE_MTE2>();

        LocalTensor<uint8_t> constLocal = constQueue.DeQue<uint8_t>();
        
        // 【关键】布局匹配 gen_data.py
        // tw_r 指向 Offset 0
        // tw_i 指向 Offset 2048 (即 1024个half之后)
        tw_r = constLocal.ReinterpretCast<half>(); 
        tw_i = constLocal[CONST_HALF_SIZE * sizeof(half)].ReinterpretCast<half>(); 

        int32_t loopCount = m_tileNum;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        
        constQueue.FreeTensor(constLocal);
    }

private:
    __aicore__ inline void LoadConstants()
    {
        LocalTensor<uint8_t> constLocal = constQueue.AllocTensor<uint8_t>();
        DataCopy(constLocal, gm_const, CONST_BYTES);
        constQueue.EnQue(constLocal);
    }

    __aicore__ inline void CopyIn(int32_t index)
    {
        LocalTensor<half> inLocal = inQueue.AllocTensor<half>();
        uint32_t tileBaseBatch = index * m_batchPerTile;
        uint32_t curBatch = (tileBaseBatch + m_batchPerTile > m_batchPerCore) ? 
                            (m_batchPerCore - tileBaseBatch) : m_batchPerTile;
        uint32_t tileOffsetElem = tileBaseBatch * FFT_N * 2;
        uint32_t copyLen = curBatch * FFT_N * 2;
        DataCopy(inLocal, gm_in[tileOffsetElem], copyLen);
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute(int32_t index)
    {
        LocalTensor<half> inLocal = inQueue.DeQue<half>();
        LocalTensor<half> zLocal = outQueue.AllocTensor<half>(); 
        uint32_t tileBaseBatch = index * m_batchPerTile;
        uint32_t curBatch = (tileBaseBatch + m_batchPerTile > m_batchPerCore) ? 
                            (m_batchPerCore - tileBaseBatch) : m_batchPerTile;

        LocalTensor<half> scratch = tmpBuf.Get<half>();
        FftBatchOptimized(inLocal, zLocal, scratch, curBatch);

        inQueue.FreeTensor(inLocal);
        outQueue.EnQue(zLocal); 
    }

    __aicore__ inline void CopyOut(int32_t index)
    {
        LocalTensor<half> zLocalReady = outQueue.DeQue<half>();
        uint32_t tileBaseBatch = index * m_batchPerTile;
        uint32_t curBatch = (tileBaseBatch + m_batchPerTile > m_batchPerCore) ? 
                            (m_batchPerCore - tileBaseBatch) : m_batchPerTile;
        uint32_t tileOffsetElem = tileBaseBatch * FFT_N * 2;
        uint32_t copyLen = curBatch * FFT_N * 2;
        DataCopy(gm_out[tileOffsetElem], zLocalReady, copyLen);
        outQueue.FreeTensor(zLocalReady);
    }

    __aicore__ inline void FftBatchOptimized(LocalTensor<half>& inLocal, LocalTensor<half>& zLocal, LocalTensor<half>& scratch, uint32_t curBatch)
    {
        LocalTensor<half> t_re = scratch;
        LocalTensor<half> t_im = scratch[VEC_LEN];
        LocalTensor<half> aux  = scratch[2 * VEC_LEN];

        // ----------------------------------------
        // Part 1: Stage 0 ~ 5 (标量/向量混合)
        // ----------------------------------------
        for (uint32_t s = 0; s < 6; ++s) {
            uint32_t m = 1u << (s + 1);
            uint32_t half_m = 1u << s;
            uint32_t len = half_m; 
            
            // 【关键】简单直接的索引：每级固定间隔 128
            LocalTensor<half> wsr = tw_r[s * 128];
            LocalTensor<half> wsi = tw_i[s * 128];

            // 标量处理 Stage 0/1 (保持不变，安全第一)
            if (s <= 1) { 
                for (uint32_t b = 0; b < curBatch; ++b) {
                    uint32_t offset = b * FFT_N * 2;
                    LocalTensor<half> real = inLocal[offset];
                    LocalTensor<half> imag = inLocal[offset + FFT_N];

                    for (uint32_t k = 0; k < FFT_N; k += m) {
                        for (uint32_t i = 0; i < len; ++i) {
                            // 标量读取 twiddle (简单！不需要stride)
                            half w_r_h = wsr.GetValue(i); 
                            half w_i_h = wsi.GetValue(i);
                            
                            half u_r_h = real.GetValue(k + i);
                            half u_i_h = imag.GetValue(k + i);
                            half v_r_h = real.GetValue(k + half_m + i);
                            half v_i_h = imag.GetValue(k + half_m + i);

                            float ur = static_cast<float>(u_r_h); float ui = static_cast<float>(u_i_h);
                            float vr = static_cast<float>(v_r_h); float vi = static_cast<float>(v_i_h);
                            float wr = static_cast<float>(w_r_h); float wi = static_cast<float>(w_i_h);

                            float t_re_f = vr * wr - vi * wi;
                            float t_im_f = vr * wi + vi * wr;

                            real.SetValue(k + half_m + i, static_cast<half>(ur - t_re_f));
                            imag.SetValue(k + half_m + i, static_cast<half>(ui - t_im_f));
                            real.SetValue(k + i, static_cast<half>(ur + t_re_f));
                            imag.SetValue(k + i, static_cast<half>(ui + t_im_f));
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>(); 
                continue; 
            }

            // Stage 2~5: 向量处理
            // 现在 twiddle 也是连续的了，可以直接用 Mul
            for (uint32_t b = 0; b < curBatch; ++b) {
                uint32_t offset = b * FFT_N * 2;
                LocalTensor<half> real = inLocal[offset];
                LocalTensor<half> imag = inLocal[offset + FFT_N];

                for (uint32_t k = 0; k < FFT_N; k += m) {
                    LocalTensor<half> u_r = real[k];
                    LocalTensor<half> u_i = imag[k];
                    LocalTensor<half> v_r = real[k + half_m];
                    LocalTensor<half> v_i = imag[k + half_m];
                    
                    // wsr[0] 指向 w_m^0, w_m^1... 刚好对齐，且长度够
                    LocalTensor<half> w_r = wsr[0]; 
                    LocalTensor<half> w_i = wsi[0];

                    Mul(t_re, v_r, w_r, len);
                    Mul(aux,  v_i, w_i, len);
                    Sub(t_re, t_re, aux, len);

                    Mul(t_im, v_r, w_i, len);
                    Mul(aux,  v_i, w_r, len);
                    Add(t_im, t_im, aux, len);

                    Sub(v_r, u_r, t_re, len);
                    Sub(v_i, u_i, t_im, len);
                    Add(u_r, u_r, t_re, len);
                    Add(u_i, u_i, t_im, len);
                }
            }
            PipeBarrier<PIPE_V>(); 
        }

        // ----------------------------------------
        // Part 2: Stage 6 (len=64)
        // ----------------------------------------
        {
            uint32_t s = 6;
            uint32_t m = 128;
            uint32_t half_m = 64;
            LocalTensor<half> wsr = tw_r[s * 128];
            LocalTensor<half> wsi = tw_i[s * 128];

            for (uint32_t b = 0; b < curBatch; ++b) {
                uint32_t offset = b * FFT_N * 2;
                LocalTensor<half> real = inLocal[offset];
                LocalTensor<half> imag = inLocal[offset + FFT_N];

                for (uint32_t k = 0; k < FFT_N; k += m) {
                    LocalTensor<half> u_r = real[k];
                    LocalTensor<half> u_i = imag[k];
                    LocalTensor<half> v_r = real[k + half_m];
                    LocalTensor<half> v_i = imag[k + half_m];
                    LocalTensor<half> w_r = wsr[0];
                    LocalTensor<half> w_i = wsi[0];

                    Mul(t_re, v_r, w_r, 64);
                    Mul(aux,  v_i, w_i, 64);
                    Sub(t_re, t_re, aux, 64);

                    Mul(t_im, v_r, w_i, 64);
                    Mul(aux,  v_i, w_r, 64);
                    Add(t_im, t_im, aux, 64);

                    Sub(v_r, u_r, t_re, 64);
                    Sub(v_i, u_i, t_im, 64);
                    Add(u_r, u_r, t_re, 64);
                    Add(u_i, u_i, t_im, 64);
                }
            }
            PipeBarrier<PIPE_V>();
        }

        // ----------------------------------------
        // Part 3: Stage 7 (len=64, Unrolled)
        // ----------------------------------------
        {
            uint32_t s = 7;
            LocalTensor<half> wsr = tw_r[s * 128];
            LocalTensor<half> wsi = tw_i[s * 128];

            for (uint32_t b = 0; b < curBatch; ++b) {
                uint32_t offset = b * FFT_N * 2;
                LocalTensor<half> real = inLocal[offset];
                LocalTensor<half> imag = inLocal[offset + FFT_N];
                LocalTensor<half> z_real = zLocal[offset];
                LocalTensor<half> z_imag = zLocal[offset + FFT_N];

                // Unrolled Block 1: 0~63
                {
                    LocalTensor<half> src_v_r = real[128];
                    LocalTensor<half> src_v_i = imag[128];
                    LocalTensor<half> w_r = wsr[0]; // 前64个twiddle
                    LocalTensor<half> w_i = wsi[0];
                    
                    Mul(t_re, src_v_r, w_r, 64);
                    Mul(aux,  src_v_i, w_i, 64);
                    Sub(t_re, t_re, aux, 64);
                    
                    Mul(t_im, src_v_r, w_i, 64);
                    Mul(aux,  src_v_i, w_r, 64);
                    Add(t_im, t_im, aux, 64);

                    LocalTensor<half> src_u_r = real[0];
                    LocalTensor<half> src_u_i = imag[0];
                    LocalTensor<half> z_v_r = z_real[128];
                    LocalTensor<half> z_v_i = z_imag[128];
                    LocalTensor<half> z_u_r = z_real[0];
                    LocalTensor<half> z_u_i = z_imag[0];

                    Sub(z_v_r, src_u_r, t_re, 64);
                    Sub(z_v_i, src_u_i, t_im, 64);
                    Add(z_u_r, src_u_r, t_re, 64);
                    Add(z_u_i, src_u_i, t_im, 64);
                }

                // Unrolled Block 2: 64~127
                {
                    LocalTensor<half> src_v_r = real[192];
                    LocalTensor<half> src_v_i = imag[192];
                    LocalTensor<half> w_r = wsr[64]; // 后64个twiddle
                    LocalTensor<half> w_i = wsi[64];
                    
                    Mul(t_re, src_v_r, w_r, 64);
                    Mul(aux,  src_v_i, w_i, 64);
                    Sub(t_re, t_re, aux, 64);
                    
                    Mul(t_im, src_v_r, w_i, 64);
                    Mul(aux,  src_v_i, w_r, 64);
                    Add(t_im, t_im, aux, 64);

                    LocalTensor<half> src_u_r = real[64];
                    LocalTensor<half> src_u_i = imag[64];
                    LocalTensor<half> z_v_r = z_real[192];
                    LocalTensor<half> z_v_i = z_imag[192];
                    LocalTensor<half> z_u_r = z_real[64];
                    LocalTensor<half> z_u_i = z_imag[64];

                    Sub(z_v_r, src_u_r, t_re, 64);
                    Sub(z_v_i, src_u_i, t_im, 64);
                    Add(z_u_r, src_u_r, t_re, 64);
                    Add(z_u_i, src_u_i, t_im, 64);
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }
    
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> constQueue; 
    TQue<QuePosition::VECIN, 2> inQueue;    
    TQue<QuePosition::VECOUT, 2> outQueue;  
    TBuf<QuePosition::VECCALC> tmpBuf;      

    GlobalTensor<uint8_t> gm_const;
    GlobalTensor<half> gm_in;
    GlobalTensor<half> gm_out;

    LocalTensor<half> tw_r;
    LocalTensor<half> tw_i;

    uint32_t m_totalBatch;
    uint32_t m_batchPerCore;
    uint32_t m_tileNum;
    uint32_t m_batchPerTile;
};

extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR input, GM_ADDR constants, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    FftKernel op;
    op.Init(input, constants, output, tiling);
    op.Process();
}
