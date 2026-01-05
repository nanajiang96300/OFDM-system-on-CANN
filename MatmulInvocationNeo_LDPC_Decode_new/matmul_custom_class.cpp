/**
 * @file matmul_custom.cpp
 *
 * Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace matmul;

// 保持原有的辅助函数不变
__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

__aicore__ inline int ComputeMinWorkSize(int typeSize, int dataLength) {
    int elementPerBlock = 32 / typeSize;
    int elementPerRepeat = 256 / typeSize;
    int maxRepeat = dataLength / elementPerRepeat + 1;
    int localSizeNeed = Ceiling(maxRepeat, elementPerBlock) * elementPerBlock;
    return localSizeNeed;
}

__aicore__ inline void CopyTiling(TCubeTiling *tiling, uint64_t &localMemSize, GM_ADDR tilingGM) {
    uint32_t *ptr = reinterpret_cast<uint32_t *>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t *>(tilingGM);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
    localMemSize = *reinterpret_cast<__gm__ uint64_t *>(tilingGM + sizeof(TCubeTiling));
}

// =========================================================================
//                               大类定义
// =========================================================================

template<typename A_T, typename B_T, typename C_T>
class LdpcKernel {
public:
    __aicore__ inline LdpcKernel() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c1, GM_ADDR mask,
                                GM_ADDR c, GM_ADDR workspace, GM_ADDR tilingGm) {
        // 1. Tiling 初始化
        CopyTiling(&tiling, localMemSize, tilingGm);
        GM_ADDR tilingGm2 = tilingGm + 2048; // 假设 Tiling2 偏移
        CopyTiling(&tiling2, localMemSize2, tilingGm2);

        // 2. 计算 Block 偏移
        offsetA = 0; offsetB = 0; offsetC = 0;
        tailM = 0; tailN = 0;
        CalcGMOffset(AscendC::GetBlockIdx(), tiling, offsetA, offsetB, offsetC, tailM, tailN, false, false);
        
        offsetA2 = 0; offsetB2 = 0; offsetC2 = 0;
        tailM2 = 0; tailN2 = 0;
        CalcGMOffset(AscendC::GetBlockIdx(), tiling2, offsetA2, offsetB2, offsetC2, tailM2, tailN2, false, true);

        // 3. Global Buffer 初始化
        aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(a), tiling.M * tiling.Ka);
        bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(b), tiling.Ka * tiling.N);
        maskGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mask) + AscendC::GetBlockIdx() * 8, 8);
        c1Global.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(c1), tiling.M * tiling.N);
        cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(c), tiling2.M * tiling2.N);

        // 初始化 Flipper 需要的 Global View (复用上面的地址)
        // 注意：Flipper 的输入 bits 实际上是 c1Global 的输出，votes 是 cGlobal 的输出
        // 根据原逻辑：bitsAddr 指向 c1 (gmA2位置)，votesAddr 指向 c (gmC位置)
        // 这里需要小心偏移量，原代码是在 Process 尾部重新计算物理地址，这里我们在 Init 阶段先保存 GM 指针
        m_bitsGM = c1Global[offsetA2].GetPhyAddr(); 
        m_votesGM = cGlobal[offsetC2].GetPhyAddr();
        
        // Flipper 使用的 Global Tensor
        // 注意：Flipper 是按行处理的，这里复用 GlobalBuffer 定义
        bitsGlobal_Flipper.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(m_bitsGM), tiling2.singleCoreM * tiling2.singleCoreN);
        votesGlobal_Flipper.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(m_votesGM), tiling2.singleCoreM * tiling2.singleCoreN);

        // 4. Pipe 和 Buffer 初始化
        batch_size = tiling.singleCoreM;
        // Matmul Buffer
        pipe.InitBuffer(ABuf, tiling2.singleCoreM * tiling2.singleCoreK * sizeof(int8_t));
        pipe.InitBuffer(cBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(C_T));
        pipe.InitBuffer(oneBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int16_t));
        pipe.InitBuffer(sBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int8_t));
        pipe.InitBuffer(maskBuf, batch_size * sizeof(int16_t));
        pipe.InitBuffer(scalarBuf, 64);
        pipe.InitBuffer(sharedTmpBuf, tiling.singleCoreN * sizeof(half));
        pipe.InitBuffer(int16tmpBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int16_t));
        
        // Flipper Buffers (原 LdpcFlipping::Init 中的内容)
        // 计算 Flipper 参数
        m_totalRows = tiling2.singleCoreM;
        m_rowLen = tiling2.singleCoreN;
        m_lenBurstAligned = AscendC::AlignUp(m_rowLen, 32);

        pipe.InitBuffer(Q_Votes, 2, m_lenBurstAligned * sizeof(int32_t));
        pipe.InitBuffer(Q_Bits, 2, m_lenBurstAligned * sizeof(int8_t));
        pipe.InitBuffer(Q_Out, 2, m_lenBurstAligned * sizeof(int8_t));
        
        pipe.InitBuffer(B_Calc, m_lenBurstAligned * sizeof(float)); 
        pipe.InitBuffer(B_Calc_Original, m_lenBurstAligned * sizeof(float));
        pipe.InitBuffer(reduceBuffer, m_lenBurstAligned * sizeof(float));
        pipe.InitBuffer(selMaskBuffer, 128);
        pipe.InitBuffer(B_Scalar, 128);

        // 保存 Workspace 指针供 Matmul 使用
        m_workspace = workspace;
    }

    __aicore__ inline void Process() {
        if (AscendC::GetBlockIdx() >= tiling.usedCoreNum) return;

        // --- Step 1: Matmul 1 (A * B) ---
        AscendC::LocalTensor<C_T> cLocal = cBuf.Get<C_T>(tiling.singleCoreM * tiling.singleCoreN);
        AscendC::Duplicate<C_T>(cLocal, (int32_t)0, tiling.singleCoreM * tiling.singleCoreN);
        
        // 执行 Matmul1
        RunMatmul1(cLocal);

        // --- Step 2: Mask 计算与类型转换 ---
        AscendC::PipeBarrier<PIPE_ALL>();
        int dataLength = tiling.singleCoreM * tiling.singleCoreN;
        
        AscendC::LocalTensor<int16_t> int16dst = int16tmpBuf.Get<int16_t>();
        AscendC::LocalTensor<int16_t> oneTensor = oneBuf.Get<int16_t>();
        AscendC::Duplicate<int16_t>(oneTensor, (int16_t)1, tiling.singleCoreM * tiling.singleCoreN);
        
        // cLocal (int32) -> int16 -> AND 1 -> half -> int8
        AscendC::Cast(int16dst, cLocal, AscendC::RoundMode::CAST_NONE, dataLength);
        AscendC::And(int16dst, int16dst, oneTensor, dataLength);
        
        AscendC::LocalTensor<half> halfDst = oneTensor.ReinterpretCast<half>();
        AscendC::Cast(halfDst, int16dst, AscendC::RoundMode::CAST_NONE, dataLength);
        
        AscendC::LocalTensor<int8_t> c_int8t = int16dst.ReinterpretCast<int8_t>();
        AscendC::Cast(c_int8t, halfDst, AscendC::RoundMode::CAST_NONE, dataLength);
        
        AscendC::PipeBarrier<PIPE_ALL>();
        // 输出中间结果 c1
        auto gmC1Local = c1Global[offsetC]; // 注意这里 offsetC 是第一次算出来的
        AscendC::DataCopy(gmC1Local, c_int8t, dataLength);

        // --- Step 3: 计算 Mask Sum (每一行的掩码和) ---
        // 结果存入 maskTensor，后续 Flipper 也要用
        AscendC::LocalTensor<int16_t> maskTensor = maskBuf.Get<int16_t>();
        AscendC::LocalTensor<half> sharedTmpLocal = sharedTmpBuf.Get<half>();
        AscendC::LocalTensor<half> scalarSum = scalarBuf.Get<half>(2);
        
        coreTotalMaskSum = 0;
        for(int i = 0; i < batch_size; i++) {
            AscendC::ReduceSum<half>(scalarSum, halfDst[i * tiling.N], sharedTmpLocal, tiling.N);
            AscendC::PipeBarrier<PIPE_V>();
            int16_t val = (int16_t)scalarSum.GetValue(0);
            maskTensor.SetValue(i, val);
            coreTotalMaskSum += val;
        }

        // --- Step 4: Matmul 2 (C1 * B^T) ---
        // 备份 cLocal 用于最后输出 maskSum，或者直接最后再赋值
        // 这里复用 cLocal 变量名，但注意 Matmul2 输出到 Global
        RunMatmul2();

        // --- Step 5: Flipper (核心修改：作为函数调用) ---
        AscendC::PipeBarrier<PIPE_ALL>();
        
        // 调用内部函数 Flipper
        // 此时 maskTensor 已经在 maskBuf 中准备好
        RunFlipper(maskTensor);

        AscendC::PipeBarrier<PIPE_ALL>();

        // --- Step 6: 输出 Mask Sum ---
        cLocal.SetValue(0, (int32_t)coreTotalMaskSum);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(maskGlobal, cLocal, 8);
    }

private:
    // =========================================================
    //              Matmul 逻辑封装
    // =========================================================
    __aicore__ inline void RunMatmul1(AscendC::LocalTensor<C_T>& cLocal) {
        auto gmA = aGlobal[offsetA];
        auto gmB = bGlobal[offsetB];
        
        Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T>,
               MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T>,
               MatmulType<AscendC::TPosition::VECCALC, CubeFormat::ND, C_T>> mm;
        
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
        
        mm.SetOrgShape(tiling.M, tiling.N, tiling.Ka, tiling.Kb);
        mm.SetTensorA(gmA, false); // isTransA = false
        mm.SetTensorB(gmB, false); // isTransB = false
        mm.SetTail(tailM, tailN);
        mm.IterateAll(cLocal);
        mm.End();
    }

    __aicore__ inline void RunMatmul2() {
        // 第二个 Matmul 的输入 A 来自 c1Global (offsetA2)，输入 B 来自 bGlobal (offsetB2)
        AscendC::GlobalTensor<int8_t> gmA2 = c1Global[offsetA2];
        AscendC::GlobalTensor<int8_t> gmB2 = bGlobal[offsetB2];
        auto gmC_Final = cGlobal[offsetC2];

        Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
               MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
               MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>> mm2;
        
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm2, &tiling2);

        mm2.SetOrgShape(tiling2.M, tiling2.N, tiling2.Ka, tiling2.Kb);
        mm2.SetTensorA(gmA2, false);
        mm2.SetTensorB(gmB2, true); // isTransB = true
        mm2.SetTail(tailM2, tailN2);
        mm2.IterateAll(gmC_Final);
        mm2.End();
    }

    // =========================================================
    //              Flipper 逻辑封装 (作为函数)
    // =========================================================
    __aicore__ inline void RunFlipper(AscendC::LocalTensor<int16_t>& maskTensor) {
        // 遍历所有行
        for (int i = 0; i < m_totalRows; i++) {
            // 检查当前行的 Mask 值 (复用 Matmul 后计算的 maskTensor)
            int16_t maskVal = maskTensor.GetValue(i);
            
            if (maskVal == 0) {
                continue; // 原位修改，如果无需翻转则跳过
            }

            FlipperCopyIn(i);
            FlipperCompute(i);
            FlipperCopyOut(i);
        }
    }

    __aicore__ inline void FlipperCopyIn(int index) {
        AscendC::LocalTensor<int32_t> votesLocal = Q_Votes.AllocTensor<int32_t>();
        AscendC::LocalTensor<int8_t> bitsLocal = Q_Bits.AllocTensor<int8_t>();
        
        AscendC::DataCopy(votesLocal, votesGlobal_Flipper[index * m_rowLen], m_lenBurstAligned);
        AscendC::DataCopy(bitsLocal, bitsGlobal_Flipper[index * m_rowLen], m_lenBurstAligned);
        
        Q_Votes.EnQue(votesLocal);
        Q_Bits.EnQue(bitsLocal);
    }

    __aicore__ inline void FlipperCompute(int index) {
        AscendC::LocalTensor<int32_t> votesLocal = Q_Votes.DeQue<int32_t>();
        AscendC::LocalTensor<int8_t> bitsLocal = Q_Bits.DeQue<int8_t>();
        AscendC::LocalTensor<int8_t> outLocal = Q_Out.AllocTensor<int8_t>();
        
        // 1. 获取 Buffer (使用成员变量)
        AscendC::LocalTensor<float> votesFloat = B_Calc_Original.Get<float>();
        AscendC::LocalTensor<float> maxValScalar = B_Scalar.Get<float>();
        AscendC::LocalTensor<float> maxValTensor = B_Calc.Get<float>();
        AscendC::LocalTensor<float> tempFloat = reduceBuffer.Get<float>();
        AscendC::LocalTensor<uint8_t> selMask = selMaskBuffer.Get<uint8_t>(); 

        // 2. 转换 Votes 为 Float 并找最大值
        AscendC::Cast(votesFloat, votesLocal, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::ReduceMax(maxValScalar, votesFloat, tempFloat, m_rowLen, true);
        AscendC::PipeBarrier<PIPE_ALL>();

        float maxVal = maxValScalar.GetValue(0);
        AscendC::Duplicate(maxValTensor, maxVal, m_rowLen);
        
        // 3. 生成相等掩码
        AscendC::Compare(selMask, votesFloat, maxValTensor, AscendC::CMPMODE::EQ, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Select 准备
        AscendC::LocalTensor<float> oneTensor = B_Calc_Original.Get<float>(); 
        AscendC::LocalTensor<float> zeroTensor = reduceBuffer.Get<float>(); 
        AscendC::LocalTensor<float> maskElement = B_Calc.Get<float>();

        AscendC::Duplicate(zeroTensor, (float)0.0, m_rowLen);
        float fillValue = (maxVal > 0.5f) ? 1.0f : 0.0f; 
        AscendC::Duplicate(oneTensor, fillValue, m_rowLen);

        AscendC::Select(maskElement, selMask, oneTensor, zeroTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, m_rowLen);
        
        // 5. Cast Mask
        AscendC::LocalTensor<int16_t> xor_mask = reduceBuffer.Get<int16_t>(); 
        AscendC::Cast(xor_mask, maskElement, AscendC::RoundMode::CAST_RINT, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();
        
        // 6. 准备 Input Bits
        AscendC::LocalTensor<half> tempHalf = B_Calc.Get<half>();
        AscendC::LocalTensor<int16_t> xor_bits = B_Calc_Original.Get<int16_t>();

        AscendC::Cast(tempHalf, bitsLocal, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::Cast(xor_bits, tempHalf, AscendC::RoundMode::CAST_RINT, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();

        // 7. XOR
        AscendC::LocalTensor<int16_t> xor_out = B_Calc.Get<int16_t>();
        AscendC::LocalTensor<uint8_t> xorTmp = selMaskBuffer.Get<uint8_t>(); 
        AscendC::Xor(xor_out, xor_bits, xor_mask, xorTmp, m_rowLen);
        AscendC::PipeBarrier<PIPE_V>();

        // 8. 结果写回
        AscendC::LocalTensor<half> outHalf = reduceBuffer.Get<half>();
        AscendC::Cast(outHalf, xor_out, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::Cast(outLocal, outHalf, AscendC::RoundMode::CAST_NONE, m_rowLen);
        
        Q_Out.EnQue(outLocal);
        Q_Votes.FreeTensor(votesLocal);
        Q_Bits.FreeTensor(bitsLocal);
    }

    __aicore__ inline void FlipperCopyOut(int index) {
        AscendC::LocalTensor<int8_t> outLocal = Q_Out.DeQue<int8_t>();
        // 写回 bitsGlobal (实际上是 c1Global 的位置)
        AscendC::DataCopy(bitsGlobal_Flipper[index * m_rowLen], outLocal, m_lenBurstAligned);
        Q_Out.FreeTensor(outLocal);
    }

    // =========================================================
    //              辅助函数与成员
    // =========================================================
    __aicore__ inline void CalcGMOffset(int blockIdx, const TCubeTiling &tiling, int &offsetA, int &offsetB, int &offsetC,
                                    int &tailM, int &tailN, bool isTransA, bool isTransB) {
        uint32_t mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
        uint32_t mCoreIndx = blockIdx % mSingleBlocks;
        uint32_t nCoreIndx = blockIdx / mSingleBlocks;

        offsetA = mCoreIndx * tiling.Ka * tiling.singleCoreM;
        if (isTransA) offsetA = mCoreIndx * tiling.singleCoreM;
        
        offsetB = nCoreIndx * tiling.singleCoreN;
        if (isTransB) offsetB = nCoreIndx * tiling.Kb * tiling.singleCoreN;
        
        offsetC = mCoreIndx * tiling.N * tiling.singleCoreM + nCoreIndx * tiling.singleCoreN;

        tailM = tiling.M - mCoreIndx * tiling.singleCoreM;
        tailM = tailM < tiling.singleCoreM ? tailM : tiling.singleCoreM;

        tailN = tiling.N - nCoreIndx * tiling.singleCoreN;
        tailN = tailN < tiling.singleCoreN ? tailN : tiling.singleCoreN;
    }

    __aicore__ inline GM_ADDR GetSysWorkSpacePtr() {
        return m_workspace;
    }

private:
    AscendC::TPipe pipe;
    TCubeTiling tiling;
    TCubeTiling tiling2;
    uint64_t localMemSize, localMemSize2;
    GM_ADDR m_workspace;
    int16_t coreTotalMaskSum;

    // Matmul 偏移变量
    int offsetA, offsetB, offsetC, tailM, tailN;
    int offsetA2, offsetB2, offsetC2, tailM2, tailN2;
    size_t batch_size;

    // Global Tensors
    AscendC::GlobalTensor<A_T> aGlobal;
    AscendC::GlobalTensor<B_T> bGlobal;
    AscendC::GlobalTensor<int32_t> cGlobal;
    AscendC::GlobalTensor<int32_t> maskGlobal;
    AscendC::GlobalTensor<int8_t> c1Global;
    
    // Flipper Global View
    AscendC::GlobalTensor<int8_t> bitsGlobal_Flipper;
    AscendC::GlobalTensor<int32_t> votesGlobal_Flipper;
    void* m_votesGM;
    void* m_bitsGM;

    // Common Buffers
    AscendC::TBuf<AscendC::TPosition::A1> ABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oneBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sharedTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int16tmpBuf;

    // Flipper Buffers & Queues
    uint32_t m_totalRows;
    uint32_t m_rowLen;
    uint32_t m_lenBurstAligned;
    
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> Q_Votes;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> Q_Bits;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> Q_Out;
    
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc_Original;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Scalar;
};

extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c1, GM_ADDR mask,
                                                    GM_ADDR c, GM_ADDR workspace, GM_ADDR tilingGm) {
    // 实例化大类
    LdpcKernel<int8_t, int8_t, int32_t> op;
    op.Init(a, b, c1, mask, c, workspace, tilingGm);
    op.Process();
}