#include "kernel_operator.h"
#include "matmul_custom_tiling.h"

using namespace AscendC;

constexpr int32_t FFT_N  = 256;
constexpr int32_t STAGES = 8;
constexpr uint32_t PAD_LEN = 128;
constexpr uint32_t CONST_HALF_SIZE = STAGES * PAD_LEN; 
constexpr uint32_t CONST_BYTES  = 4096; 
constexpr uint32_t VEC_LEN = 64;

// IFFT 归一化因子: 1.0 / 256
constexpr float IFFT_SCALE = 1.0f / 256.0f;
constexpr half IFFT_SCALE_H = (half)0.00390625;

class FftKernel {
public:
    __aicore__ inline FftKernel() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR constants, GM_ADDR output, GM_ADDR tilingGm)
    {
        __gm__ uint8_t* tptr = (__gm__ uint8_t*)tilingGm;
        __gm__ FftTilingData* t = (__gm__ FftTilingData*)(tptr + FFT_TILING_OFFSET);

        m_totalBatch   = t->totalBatch;
        m_batchPerCore = t->batchPerCore;
        m_tileNum      = t->tileNum;
        m_batchPerTile = t->batchPerTile;

        uint32_t coreIdx = GetBlockIdx();
        uint32_t coreOffsetElem = coreIdx * m_batchPerCore * FFT_N * 2;

        gm_in.SetGlobalBuffer((__gm__ half*)input + coreOffsetElem, m_batchPerCore * FFT_N * 2);
        gm_const.SetGlobalBuffer((__gm__ uint8_t*)constants, CONST_BYTES);
        gm_out.SetGlobalBuffer((__gm__ half*)output + coreOffsetElem, m_batchPerCore * FFT_N * 2);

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
        IfftBatchOptimized(inLocal, zLocal, scratch, curBatch);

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

    __aicore__ inline void IfftBatchOptimized(LocalTensor<half>& inLocal, LocalTensor<half>& zLocal, LocalTensor<half>& scratch, uint32_t curBatch)
    {
        LocalTensor<half> t_re = scratch;
        LocalTensor<half> t_im = scratch[VEC_LEN];
        LocalTensor<half> aux  = scratch[2 * VEC_LEN];

        for (uint32_t s = 0; s < 6; ++s) {
            uint32_t m = 1u << (s + 1);
            uint32_t half_m = 1u << s;
            uint32_t len = half_m; 
            
            LocalTensor<half> wsr = tw_r[s * PAD_LEN];
            LocalTensor<half> wsi = tw_i[s * PAD_LEN];

            if (s <= 1) { 
                for (uint32_t b = 0; b < curBatch; ++b) {
                    uint32_t offset = b * FFT_N * 2;
                    LocalTensor<half> real = inLocal[offset];
                    LocalTensor<half> imag = inLocal[offset + FFT_N];

                    for (uint32_t k = 0; k < FFT_N; k += m) {
                        for (uint32_t i = 0; i < len; ++i) {
                            half w_r_h = wsr.GetValue(i); 
                            half w_i_h = wsi.GetValue(i);
                            half u_r_h = real.GetValue(k + i);
                            half u_i_h = imag.GetValue(k + i);
                            half v_r_h = real.GetValue(k + half_m + i);
                            half v_i_h = imag.GetValue(k + half_m + i);

                            float ur = static_cast<float>(u_r_h); 
                            float ui = static_cast<float>(u_i_h);
                            float vr = static_cast<float>(v_r_h); 
                            float vi = static_cast<float>(v_i_h);
                            float wr = static_cast<float>(w_r_h); 
                            float wi = static_cast<float>(w_i_h);

                            float t_re_f = vr * wr + vi * wi; 
                            float t_im_f = vi * wr - vr * wi; 

                            float new_vr_f = ur - t_re_f;
                            float new_vi_f = ui - t_im_f;
                            float new_ur_f = ur + t_re_f;
                            float new_ui_f = ui + t_im_f;

                            real.SetValue(k + half_m + i, static_cast<half>(new_vr_f));
                            imag.SetValue(k + half_m + i, static_cast<half>(new_vi_f));
                            real.SetValue(k + i, static_cast<half>(new_ur_f));
                            imag.SetValue(k + i, static_cast<half>(new_ui_f));
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>(); 
                continue; 
            }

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

                    Mul(t_re, v_r, w_r, len);
                    Mul(aux,  v_i, w_i, len);
                    Add(t_re, t_re, aux, len);

                    Mul(t_im, v_i, w_r, len);  
                    Mul(aux,  v_r, w_i, len);  
                    Sub(t_im, t_im, aux, len);

                    Sub(v_r, u_r, t_re, len);
                    Sub(v_i, u_i, t_im, len);
                    Add(u_r, u_r, t_re, len);
                    Add(u_i, u_i, t_im, len);
                }
            }
            PipeBarrier<PIPE_V>(); 
        }

        {
            uint32_t s = 6;
            uint32_t m = 128;
            uint32_t half_m = 64;
            LocalTensor<half> wsr = tw_r[s * PAD_LEN];
            LocalTensor<half> wsi = tw_i[s * PAD_LEN];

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
                    Add(t_re, t_re, aux, 64);

                    Mul(t_im, v_i, w_r, 64);
                    Mul(aux,  v_r, w_i, 64);
                    Sub(t_im, t_im, aux, 64);

                    Sub(v_r, u_r, t_re, 64);
                    Sub(v_i, u_i, t_im, 64);
                    Add(u_r, u_r, t_re, 64);
                    Add(u_i, u_i, t_im, 64);
                }
            }
            PipeBarrier<PIPE_V>();
        }

        {
            uint32_t s = 7;
            LocalTensor<half> wsr = tw_r[s * PAD_LEN];
            LocalTensor<half> wsi = tw_i[s * PAD_LEN];

            for (uint32_t b = 0; b < curBatch; ++b) {
                uint32_t offset = b * FFT_N * 2;
                LocalTensor<half> real = inLocal[offset];
                LocalTensor<half> imag = inLocal[offset + FFT_N];
                LocalTensor<half> z_real = zLocal[offset];
                LocalTensor<half> z_imag = zLocal[offset + FFT_N];

                {
                    LocalTensor<half> src_v_r = real[128];
                    LocalTensor<half> src_v_i = imag[128];
                    LocalTensor<half> w_r = wsr[0]; 
                    LocalTensor<half> w_i = wsi[0];
                    
                    Mul(t_re, src_v_r, w_r, 64);
                    Mul(aux,  src_v_i, w_i, 64);
                    Add(t_re, t_re, aux, 64);
                    
                    Mul(t_im, src_v_i, w_r, 64);
                    Mul(aux,  src_v_r, w_i, 64);
                    Sub(t_im, t_im, aux, 64);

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

                    Muls(z_v_r, z_v_r, IFFT_SCALE_H, 64);
                    Muls(z_v_i, z_v_i, IFFT_SCALE_H, 64);
                    Muls(z_u_r, z_u_r, IFFT_SCALE_H, 64);
                    Muls(z_u_i, z_u_i, IFFT_SCALE_H, 64);
                }

                {
                    LocalTensor<half> src_v_r = real[192];
                    LocalTensor<half> src_v_i = imag[192];
                    LocalTensor<half> w_r = wsr[64]; 
                    LocalTensor<half> w_i = wsi[64];
                    
                    Mul(t_re, src_v_r, w_r, 64);
                    Mul(aux,  src_v_i, w_i, 64);
                    Add(t_re, t_re, aux, 64);
                    
                    Mul(t_im, src_v_i, w_r, 64);
                    Mul(aux,  src_v_r, w_i, 64);
                    Sub(t_im, t_im, aux, 64);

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

                    Muls(z_v_r, z_v_r, IFFT_SCALE_H, 64);
                    Muls(z_v_i, z_v_i, IFFT_SCALE_H, 64);
                    Muls(z_u_r, z_u_r, IFFT_SCALE_H, 64);
                    Muls(z_u_i, z_u_i, IFFT_SCALE_H, 64);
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

// 【修复】增加了 workspace 参数以匹配 main.cpp 的调用
extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR input, GM_ADDR constants, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    FftKernel op;
    op.Init(input, constants, output, tiling);
    op.Process();
}
