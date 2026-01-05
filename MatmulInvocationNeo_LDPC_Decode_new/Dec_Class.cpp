/**
 * @file matmul_custom.cpp
 *
 * Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace matmul;

// -----------------------------------------------------------------------------
// 辅助函数 (保持不变或微调)
// -----------------------------------------------------------------------------
__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline int ComputeMinWorkSize(int typeSize, int dataLength)
{
    int elementPerBlock = 32 / typeSize;
    int elementPerRepeat = 256 / typeSize;
    int maxRepeat = dataLength / elementPerRepeat + 1;
    int localSizeNeed = Ceiling(maxRepeat, elementPerBlock) * elementPerBlock;
    return localSizeNeed;
}

__aicore__ inline void CopyTiling(TCubeTiling *tiling, uint64_t &localMemSize, GM_ADDR tilingGM)
{
    uint32_t *ptr = reinterpret_cast<uint32_t *>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t *>(tilingGM);

    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
    localMemSize = *reinterpret_cast<__gm__ uint64_t *>(tilingGM + sizeof(TCubeTiling));
}

// -----------------------------------------------------------------------------
// LdpcFlipping 类 (保持你修改后的版本)
// -----------------------------------------------------------------------------
template<typename T>
class LdpcFlipping {
public:
    __aicore__ inline LdpcFlipping() {}
    
    __aicore__ inline void Init(GM_ADDR votesGM, GM_ADDR bitsGM, GM_ADDR outputGM, 
                                uint32_t totalRows, uint32_t rowLen, 
                                AscendC::TPipe* pipe, 
                                AscendC::LocalTensor<int16_t> maskTensor) {
        m_votesGM = votesGM;
        m_bitsGM = bitsGM;
        m_outputGM = outputGM;
        m_totalRows = totalRows;
        m_rowLen = rowLen;
        m_pipe = pipe;
        
        m_maskTensor = maskTensor;
        m_lenBurstAligned = AscendC::AlignUp(rowLen, 32); 

        // 1. 队列初始化
        m_pipe->InitBuffer(Q_Votes, 2, m_lenBurstAligned * sizeof(int32_t));
        m_pipe->InitBuffer(Q_Bits, 2, m_lenBurstAligned * sizeof(int8_t));
        m_pipe->InitBuffer(Q_Out, 2, m_lenBurstAligned * sizeof(int8_t));
        
        // 2. 计算 Buffer 初始化
        m_pipe->InitBuffer(B_Calc, m_lenBurstAligned * sizeof(float)); 
        m_pipe->InitBuffer(B_Calc_Original, m_lenBurstAligned * sizeof(float));
        m_pipe->InitBuffer(reduceBuffer, m_lenBurstAligned * sizeof(float));
        
        // 3. Mask Buffer
        m_pipe->InitBuffer(selMaskBuffer, 128);
        m_pipe->InitBuffer(B_Scalar, 128);

        bitsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(m_bitsGM) , m_totalRows * m_rowLen);
        votesGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(m_votesGM), m_totalRows * m_rowLen);
    }

    __aicore__ inline void Process() {
        for (int i = 0; i < m_totalRows; i++) {
            int16_t maskVal = m_maskTensor.GetValue(i);
            if (maskVal == 0) {
                continue; 
            }
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int index) {
        AscendC::LocalTensor<int32_t> votesLocal = Q_Votes.AllocTensor<int32_t>();
        AscendC::LocalTensor<int8_t> bitsLocal = Q_Bits.AllocTensor<int8_t>();
        AscendC::DataCopy(votesLocal, votesGlobal[index * m_rowLen], m_lenBurstAligned);
        AscendC::DataCopy(bitsLocal, bitsGlobal[index * m_rowLen], m_lenBurstAligned);
        Q_Votes.EnQue(votesLocal);
        Q_Bits.EnQue(bitsLocal);
    }

    __aicore__ inline void Compute(int index) {
        AscendC::LocalTensor<int32_t> votesLocal = Q_Votes.DeQue<int32_t>();
        AscendC::LocalTensor<int8_t> bitsLocal = Q_Bits.DeQue<int8_t>();
        AscendC::LocalTensor<int8_t> outLocal = Q_Out.AllocTensor<int8_t>();
        
        AscendC::LocalTensor<float> votesFloat = B_Calc_Original.Get<float>();
        AscendC::LocalTensor<float> maxValScalar = B_Scalar.Get<float>();
        AscendC::LocalTensor<float> maxValTensor = B_Calc.Get<float>();
        AscendC::LocalTensor<float> tempFloat = reduceBuffer.Get<float>();
        AscendC::LocalTensor<uint8_t> selMask = selMaskBuffer.Get<uint8_t>(); 

        AscendC::Cast(votesFloat, votesLocal, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::ReduceMax(maxValScalar, votesFloat, tempFloat, m_rowLen, true);
        AscendC::PipeBarrier<PIPE_ALL>();

        float maxVal = maxValScalar.GetValue(0);
        AscendC::Duplicate(maxValTensor, maxVal, m_rowLen);
        
        AscendC::Compare(selMask, votesFloat, maxValTensor, AscendC::CMPMODE::EQ, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<float> oneTensor = B_Calc_Original.Get<float>();
        AscendC::LocalTensor<float> zeroTensor = reduceBuffer.Get<float>();
        AscendC::LocalTensor<float> maskElement = B_Calc.Get<float>();

        AscendC::Duplicate(zeroTensor, (float)0.0, m_rowLen);
        float fillValue = (maxVal > 0.5f) ? 1.0f : 0.0f; 
        AscendC::Duplicate(oneTensor, fillValue, m_rowLen);

        AscendC::Select(maskElement, selMask, oneTensor, zeroTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, m_rowLen);
        
        AscendC::LocalTensor<int16_t> xor_mask = reduceBuffer.Get<int16_t>(); 
        AscendC::Cast(xor_mask, maskElement, AscendC::RoundMode::CAST_RINT, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();
        
        AscendC::LocalTensor<half> tempHalf = B_Calc.Get<half>();
        AscendC::LocalTensor<int16_t> xor_bits = B_Calc_Original.Get<int16_t>();

        AscendC::Cast(tempHalf, bitsLocal, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::Cast(xor_bits, tempHalf, AscendC::RoundMode::CAST_RINT, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<int16_t> xor_out = B_Calc.Get<int16_t>();
        AscendC::LocalTensor<uint8_t> xorTmp = selMaskBuffer.Get<uint8_t>(); 
        AscendC::Xor(xor_out, xor_bits, xor_mask, xorTmp, m_rowLen);

        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> outHalf = reduceBuffer.Get<half>();
        AscendC::Cast(outHalf, xor_out, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::Cast(outLocal, outHalf, AscendC::RoundMode::CAST_NONE, m_rowLen);
        
        Q_Out.EnQue(outLocal);
        Q_Votes.FreeTensor(votesLocal);
        Q_Bits.FreeTensor(bitsLocal);
    }

    __aicore__ inline void CopyOut(int index) {
        AscendC::LocalTensor<int8_t> outLocal = Q_Out.DeQue<int8_t>();
        AscendC::DataCopy(bitsGlobal[index * m_rowLen], outLocal, m_lenBurstAligned);
        Q_Out.FreeTensor(outLocal);
    }

private:
    AscendC::TPipe* m_pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> Q_Votes;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> Q_Bits;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> Q_Out;
    
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc_Original;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceBuffer;
    
    AscendC::TBuf<AscendC::TPosition::VECCALC> selMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Scalar;
    
    AscendC::LocalTensor<int16_t> m_maskTensor;

    AscendC::GlobalTensor<int8_t> bitsGlobal;
    AscendC::GlobalTensor<int32_t> votesGlobal;
    GM_ADDR m_votesGM;
    GM_ADDR m_bitsGM;
    GM_ADDR m_outputGM;
    uint32_t m_totalRows;
    uint32_t m_rowLen;
    uint32_t m_lenBurstAligned;
};

// -----------------------------------------------------------------------------
// MatmulCustomKernel 主算子类
// -----------------------------------------------------------------------------
template<typename A_T, typename B_T, typename C_T>
class MatmulCustomKernel {
public:
    __aicore__ inline MatmulCustomKernel() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c1, GM_ADDR mask,
                                GM_ADDR c, GM_ADDR workspace, GM_ADDR tilingGm) 
    {
        // 1. Tiling 初始化
        CopyTiling(&tiling, localMemSize, tilingGm);
        GM_ADDR tilingGm2 = tilingGm + 2048; // 保持原有偏移逻辑
        CopyTiling(&tiling2, localMemSize2, tilingGm2);

        // 2. 算子参数与偏移计算
        batch_size = tiling.singleCoreM;
        
        int offsetA = 0, offsetB = 0, offsetC = 0;
        CalcGMOffsetInternal(GetBlockIdx(), tiling, offsetA, offsetB, offsetC, tailM, tailN, false, false);
        
        // Matmul2 的偏移计算 (TransB=true)
        int offsetA2 = 0, offsetB2 = 0, offsetC2 = 0;
        CalcGMOffsetInternal(GetBlockIdx(), tiling2, offsetA2, offsetB2, offsetC2, tailM2, tailN2, false, true);

        // 3. Global Tensor 初始化
        aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(a), tiling.M * tiling.Ka);
        bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(b), tiling.Ka * tiling.N);
        maskGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mask) + AscendC::GetBlockIdx() * 8, 8);
        c1Global.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(c1), tiling.M * tiling.N);
        cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(c), tiling2.M * tiling2.N);

        gmA = aGlobal[offsetA];
        gmB = bGlobal[offsetB];
        gmC1 = c1Global[offsetC]; // Matmul1 输出位置
        
        gmA2 = c1Global[offsetA2]; // Matmul2 输入A (复用C1)
        gmB2 = bGlobal[offsetB2];  // Matmul2 输入B
        gmC2 = cGlobal[offsetC2];  // Matmul2 输出 (Votes)

        // 4. Buffer 初始化
        pipe.InitBuffer(ABuf, tiling2.singleCoreM * tiling2.singleCoreK * sizeof(int8_t));
        pipe.InitBuffer(cBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(C_T));
        pipe.InitBuffer(oneBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int16_t));
        pipe.InitBuffer(sBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int8_t));
        pipe.InitBuffer(maskBuf, batch_size * sizeof(int16_t));
        pipe.InitBuffer(scalarBuf, 64);
        pipe.InitBuffer(sharedTmpBuf, tiling.singleCoreN * sizeof(half));
        pipe.InitBuffer(int16tmpBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int16_t));

        // 5. 注册 Matmul 对象
        // Matmul 1
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm1, &tiling);
        mm1.SetOrgShape(tiling.M, tiling.N, tiling.Ka, tiling.Kb);
        mm1.SetTensorA(gmA, false);
        mm1.SetTensorB(gmB, false);
        mm1.SetTail(tailM, tailN);

        // Matmul 2
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm2, &tiling2);
        mm2.SetOrgShape(tiling2.M, tiling2.N, tiling2.Ka, tiling2.Kb);
        mm2.SetTensorA(gmA2, false);
        mm2.SetTensorB(gmB2, true);
        mm2.SetTail(tailM2, tailN2);
    }

    __aicore__ inline void Process() {
        if (GetBlockIdx() >= tiling.usedCoreNum) {
            return;
        }

        // --- Step 1: Matmul 1 Calculation (A * B) ---
        AscendC::LocalTensor<C_T> cLocal = cBuf.Get<C_T>(tiling.singleCoreM * tiling.singleCoreN);
        AscendC::Duplicate<C_T>(cLocal, (int32_t)0, tiling.singleCoreM * tiling.singleCoreN);
        
        mm1.IterateAll(cLocal);
        mm1.End();
        
        AscendC::PipeBarrier<PIPE_ALL>();

        // --- Step 2: Post Processing & Mask Calculation ---
        int dataLength = tiling.singleCoreM * tiling.singleCoreN;
        AscendC::LocalTensor<int16_t> int16dst = int16tmpBuf.Get<int16_t>();
        AscendC::LocalTensor<int16_t> oneTensor = oneBuf.Get<int16_t>();
        
        AscendC::Duplicate<int16_t>(oneTensor, (int16_t)1, dataLength);
        
        // int32 -> int16
        AscendC::Cast(int16dst, cLocal, AscendC::RoundMode::CAST_NONE, dataLength);
        // int16 & 1 (取奇偶性/模2)
        AscendC::And(int16dst, int16dst, oneTensor, dataLength);
        
        // int16 -> half -> int8
        AscendC::LocalTensor<half> halfDst = oneTensor.ReinterpretCast<half>();
        AscendC::Cast(halfDst, int16dst, AscendC::RoundMode::CAST_NONE, dataLength);
        
        AscendC::LocalTensor<int8_t> c_int8t = int16dst.ReinterpretCast<int8_t>();
        AscendC::Cast(c_int8t, halfDst, AscendC::RoundMode::CAST_NONE, dataLength);
        
        AscendC::PipeBarrier<PIPE_ALL>();
        // 结果写入 C1 Global
        AscendC::DataCopy(gmC1, c_int8t, dataLength);

        // --- Step 3: Compute Mask Sum (Syndrome Weight) ---
        AscendC::LocalTensor<int16_t> maskTensor = maskBuf.Get<int16_t>(); 
        AscendC::LocalTensor<half> sharedTmpLocal = sharedTmpBuf.Get<half>();
        AscendC::LocalTensor<half> scalarSum = scalarBuf.Get<half>(2);
        
        int16_t coreTotalMaskSum = 0; 
        for(int i = 0; i < batch_size; i++) {
            // 对每一行计算 Sum
            AscendC::ReduceSum<half>(scalarSum, halfDst[i * tiling.N], sharedTmpLocal, tiling.N);
            AscendC::PipeBarrier<PIPE_V>(); 
            
            int16_t val = (int16_t)scalarSum.GetValue(0);
            maskTensor.SetValue(i, val); 
            coreTotalMaskSum += val;
        }

        // --- Step 4: Matmul 2 (C1 * B^T -> Votes) ---
        mm2.IterateAll(gmC2);
        mm2.End();
        AscendC::PipeBarrier<PIPE_ALL>();

        // --- Step 5: Bit Flipping ---
        // 获取 Votes 和 Bits 的物理地址传给 LdpcFlipping
        auto votesPhy = const_cast<__gm__ int32_t*>(gmC2.GetPhyAddr());
        GM_ADDR votesAddr = reinterpret_cast<__gm__ uint8_t*>(votesPhy);
        
        // 注意：bitsAddr 实际上使用的是原始输入 A 的地址（从代码逻辑 gmA = aGlobal... 推断）
        // 原代码中: auto bitsPhy = const_cast<__gm__ int8_t*>(gmA.GetPhyAddr());
        auto bitsPhy = const_cast<__gm__ int8_t*>(gmA.GetPhyAddr());
        GM_ADDR bitsAddr = reinterpret_cast<__gm__ uint8_t*>(bitsPhy);

        uint32_t rows = tiling2.singleCoreM;
        uint32_t rowLen = tiling2.singleCoreN;
        
        AscendC::PipeBarrier<PIPE_ALL>();
        
        // 调用 flipping 子算子
        LdpcFlipping<int8_t> flipper;
        flipper.Init(votesAddr, bitsAddr, bitsAddr, rows, rowLen, &pipe, maskTensor);
        flipper.Process();
        
        AscendC::PipeBarrier<PIPE_ALL>();

        // --- Step 6: Write Back Mask Sum ---
        // 复用 cLocal (LocalTensor) 来暂存 totalMaskSum
        cLocal.SetValue(0, (int32_t)coreTotalMaskSum);
        AscendC::PipeBarrier<PIPE_ALL>(); 
        AscendC::DataCopy(maskGlobal, cLocal, 8); // 拷贝结果到 Global Memory
    }

private:
    __aicore__ inline void CalcGMOffsetInternal(int blockIdx, const TCubeTiling &tilingData, 
                                                int &offsetA, int &offsetB, int &offsetC,
                                                int &tailM, int &tailN, bool isTransA, bool isTransB)
    {
        uint32_t mSingleBlocks = Ceiling(tilingData.M, tilingData.singleCoreM);
        uint32_t mCoreIndx = blockIdx % mSingleBlocks;
        uint32_t nCoreIndx = blockIdx / mSingleBlocks;

        offsetA = mCoreIndx * tilingData.Ka * tilingData.singleCoreM;
        if (isTransA) {
            offsetA = mCoreIndx * tilingData.singleCoreM;
        }
        offsetB = nCoreIndx * tilingData.singleCoreN;
        if (isTransB) {
            offsetB = nCoreIndx * tilingData.Kb * tilingData.singleCoreN;
        }
        offsetC = mCoreIndx * tilingData.N * tilingData.singleCoreM + nCoreIndx * tilingData.singleCoreN;

        tailM = tilingData.M - mCoreIndx * tilingData.singleCoreM;
        tailM = tailM < tilingData.singleCoreM ? tailM : tilingData.singleCoreM;

        tailN = tilingData.N - nCoreIndx * tilingData.singleCoreN;
        tailN = tailN < tilingData.singleCoreN ? tailN : tilingData.singleCoreN;
    }

private:
    AscendC::TPipe pipe;
    TCubeTiling tiling;
    TCubeTiling tiling2;
    uint64_t localMemSize = 0;
    uint64_t localMemSize2 = 0;
    
    // Matmul Objects
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T>,
           MatmulType<AscendC::TPosition::VECCALC, CubeFormat::ND, C_T>> mm1;

    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>> mm2;

    // Buffers
    AscendC::TBuf<AscendC::TPosition::A1> ABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oneBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sharedTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int16tmpBuf;

    // Global Tensors
    AscendC::GlobalTensor<A_T> aGlobal;
    AscendC::GlobalTensor<B_T> bGlobal;
    AscendC::GlobalTensor<int32_t> cGlobal;
    AscendC::GlobalTensor<int32_t> maskGlobal;
    AscendC::GlobalTensor<int8_t> c1Global;
    
    // Process vars
    AscendC::GlobalTensor<A_T> gmA;
    AscendC::GlobalTensor<B_T> gmB;
    AscendC::GlobalTensor<int8_t> gmC1;
    AscendC::GlobalTensor<int8_t> gmA2;
    AscendC::GlobalTensor<int8_t> gmB2;
    AscendC::GlobalTensor<int32_t> gmC2;
    
    int tailM = 0;
    int tailN = 0;
    int tailM2 = 0;
    int tailN2 = 0;
    size_t batch_size = 0;
};

// -----------------------------------------------------------------------------
// Kernel Entry Point
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c1, GM_ADDR mask,
                                                    GM_ADDR c, GM_ADDR workspace, GM_ADDR tilingGm)
{
    MatmulCustomKernel<int8_t, int8_t, int32_t> op;
    op.Init(a, b, c1, mask, c, workspace, tilingGm);
    op.Process();
}