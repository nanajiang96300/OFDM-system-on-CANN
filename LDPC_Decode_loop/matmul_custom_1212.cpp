/**
 * @file matmul_custom.cpp
 *
 * Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace matmul;


__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

/**
  * @brief  Copy tiling data to TCubeTiling ptr from tiling gm addr.
  * @param  tiling: TCubeTiling ptr which needs to copy tiling data.
  * @param  localMemSize: Temporary local memory size required by matmul calc.
  * @param  tilingGM: tiling gm addr.
  * @retval None
  */

__aicore__ inline int ComputeMinWorkSize(int typeSize, int dataLength)
{
    int elementPerBlock = 32/typeSize;  //每个Block中的元素个数
    int elementPerRepeat = 256/typeSize; //每次repeat处理的元素个数

    int maxRepeat = dataLength / elementPerRepeat + 1;
    int localSizeNeed = Ceiling(maxRepeat, elementPerBlock)*elementPerBlock;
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
    return;
}

/**
  * @brief  Calculate the gm offset and tail size based on the blockidx.
  * @param  blockIdx: Current Core blockidx.
  * @param  tiling: Matmul tiling data.
  * @param  offsetA: Gm offset of A matrix.
  * @param  offsetB: Gm offset of B matrix.
  * @param  offsetC: Gm offset of C matrix.
  * @param  tailM: SingleCoreM size of tail core.
  * @param  tailN: SingleCoreN size of tail core.
  * @param  isTransA: A matrix transpose.
  * @param  isTransB: B matrix transpose.
  * @retval None
  */
__aicore__ inline void CalcGMOffset(int blockIdx, const TCubeTiling &tiling, int &offsetA, int &offsetB, int &offsetC,
                                    int &tailM, int &tailN, bool isTransA, bool isTransB)
{
    uint32_t mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
    uint32_t mCoreIndx = blockIdx % mSingleBlocks;
    uint32_t nCoreIndx = blockIdx / mSingleBlocks;  //0

    offsetA = mCoreIndx * tiling.Ka * tiling.singleCoreM;
    if (isTransA) {
        offsetA = mCoreIndx * tiling.singleCoreM;
    }
    offsetB = nCoreIndx * tiling.singleCoreN;
    if (isTransB) {
        offsetB = nCoreIndx * tiling.Kb * tiling.singleCoreN;
    }
    offsetC = mCoreIndx * tiling.N * tiling.singleCoreM + nCoreIndx * tiling.singleCoreN;

    tailM = tiling.M - mCoreIndx * tiling.singleCoreM;
    tailM = tailM < tiling.singleCoreM ? tailM : tiling.singleCoreM;

    tailN = tiling.N - nCoreIndx * tiling.singleCoreN;
    tailN = tailN < tiling.singleCoreN ? tailN : tiling.singleCoreN;
}

// 放在 matmul_custom 函数外部或上方

template<typename T>
class LdpcFlipping {
public:
    __aicore__ inline LdpcFlipping() {}
    
    __aicore__ inline void Init(GM_ADDR votesGM, GM_ADDR bitsGM, GM_ADDR outputGM, 
                                uint32_t totalRows, uint32_t rowLen, 
                                AscendC::TPipe* pipe) {
        m_votesGM = votesGM;
        m_bitsGM = bitsGM;
        m_outputGM = outputGM;
        m_totalRows = totalRows;
        m_rowLen = rowLen;
        m_pipe = pipe;
        
        m_lenBurstAligned = AscendC::AlignUp(rowLen, 32); 

        // 1. 队列初始化
        m_pipe->InitBuffer(Q_Votes, 2, m_lenBurstAligned * sizeof(int32_t));
        m_pipe->InitBuffer(Q_Bits, 2, m_lenBurstAligned * sizeof(int8_t));
        m_pipe->InitBuffer(Q_Out, 2, m_lenBurstAligned * sizeof(int8_t));
        
        // 2. 计算 Buffer 初始化 (统一使用 float 大小，保证空间足够复用)
        // 576 * 4 bytes = 2304 bytes，足够大
        m_pipe->InitBuffer(B_Calc, m_lenBurstAligned * sizeof(float)); 
        m_pipe->InitBuffer(B_Calc_Original, m_lenBurstAligned * sizeof(float));
        m_pipe->InitBuffer(reduceBuffer, m_lenBurstAligned * sizeof(float));
        
        // 3. Mask Buffer
        // Compare 生成的位图大小为 576/8 = 72 Bytes
        // 申请 128 Bytes，足够容纳且满足对齐要求
        m_pipe->InitBuffer(selMaskBuffer, 128);
        m_pipe->InitBuffer(B_Scalar, 128);

        bitsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(m_bitsGM) , m_totalRows * m_rowLen);
        votesGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(m_votesGM), m_totalRows * m_rowLen);
    }

    __aicore__ inline void Process() {
        for (int i = 0; i < m_totalRows; i++) {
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
        
        // --- 内存规划与复用 ---
        // 1. B_Calc_Original: 
        //    初始: 存放 votes(Float)
        //    复用: 存放 oneTensor(Float)
        //    复用: 存放 xor_bits(Int16)
        // 2. B_Calc: 
        //    初始: 存放 maxVal(Float)
        //    复用: 存放 maskElement(Float)
        //    复用: 存放 xor_mask(Int16) 
        //    复用: 存放 xor_out(Int16)
        // 3. reduceBuffer: 
        //    初始: 存放 tempFloat(ReduceMax临时)
        //    复用: 存放 zeroTensor(Float)
        //    复用: 存放 tempHalf(Half)
        
        AscendC::LocalTensor<float> votesFloat = B_Calc_Original.Get<float>();
        AscendC::LocalTensor<float> maxValScalar = B_Scalar.Get<float>();
        AscendC::LocalTensor<float> maxValTensor = B_Calc.Get<float>();
        AscendC::LocalTensor<float> tempFloat = reduceBuffer.Get<float>();
        
        // 【修正】: Get<uint8_t>() 不带参数，表示获取 Buffer 起始地址
        // 这样拥有完整的 128 Bytes 空间，足够存放 72 Bytes 的数据
        AscendC::LocalTensor<uint8_t> selMask = selMaskBuffer.Get<uint8_t>(); 

        // --- Step 1: 查找最大值并生成 Bit Mask ---
        AscendC::Cast(votesFloat, votesLocal, AscendC::RoundMode::CAST_NONE, m_rowLen);
        
        AscendC::ReduceMax(maxValScalar, votesFloat, tempFloat, m_rowLen, true);
        AscendC::PipeBarrier<PIPE_V>(); // 必须加屏障确保标量写入完成
        
        float maxVal = maxValScalar.GetValue(0);
        AscendC::Duplicate(maxValTensor, maxVal, m_rowLen);
        
        // 生成 Bit Mask (576 bits -> 72 bytes)
        AscendC::Compare(selMask, votesFloat, maxValTensor, AscendC::CMPMODE::EQ, m_rowLen);
        
        // if(AscendC::GetBlockIdx() == 0 && index == 1){
        //      AscendC::DumpTensor(votesFloat, 52, m_rowLen);
        //      AscendC::DumpTensor(maxValTensor, 53, m_rowLen);
        //      AscendC::DumpTensor(selMask, 54, 72); // selMask 是压缩位图
        // }

        // --- Step 2: Select 扩展 Mask (Bit -> Float) ---
        // 此时 votesFloat(B_Calc_Original) 和 tempFloat(reduceBuffer) 已用完，开始复用
        AscendC::LocalTensor<float> oneTensor = B_Calc_Original.Get<float>(); // 复用 B_Calc_Original
        AscendC::LocalTensor<float> zeroTensor = reduceBuffer.Get<float>();   // 复用 reduceBuffer
        AscendC::LocalTensor<float> maskElement = B_Calc.Get<float>();        // 复用 B_Calc (覆盖 maxValTensor)

        AscendC::Duplicate(zeroTensor, (float)0.0, m_rowLen);
        AscendC::Duplicate(oneTensor, (float)1.0, m_rowLen);

        // 使用模式 2，selMask 连续消耗每一位
        AscendC::Select(maskElement, selMask, oneTensor, zeroTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, m_rowLen);
        // if(AscendC::GetBlockIdx() == 0 && index == 1){
        //     AscendC::DumpTensor(maskElement, 55, m_rowLen);
        // }
        // --- Step 3: 准备 XOR 操作数 (Float -> Int16) ---
        // 将 Float Mask (0.0/1.0) 转为 Int16 Mask (0/1)
        // 复用 B_Calc 存放结果，Cast 支持 In-place (Float->Int16 数据量变小，安全)
        AscendC::LocalTensor<int16_t> xor_mask = B_Calc.Get<int16_t>(); 
        AscendC::Cast(xor_mask, maskElement, AscendC::RoundMode::CAST_RINT, m_rowLen);
        // if(AscendC::GetBlockIdx() == 0 && index == 0){
        //     AscendC::DumpTensor(maskElement, 80, m_rowLen);
        //     AscendC::DumpTensor(xor_mask, 81, m_rowLen);
        // }
        // 准备 bits (Int8 -> Half -> Int16)
        // 此时 zeroTensor(reduceBuffer) 和 oneTensor(B_Calc_Original) 已用完，继续复用
        AscendC::LocalTensor<half> tempHalf = reduceBuffer.Get<half>();           // 复用 reduceBuffer
        AscendC::LocalTensor<int16_t> xor_bits = B_Calc_Original.Get<int16_t>(); // 复用 B_Calc_Original

        AscendC::Cast(tempHalf, bitsLocal, AscendC::RoundMode::CAST_NONE, m_rowLen); // Int8 -> Half
        AscendC::Cast(xor_bits, tempHalf, AscendC::RoundMode::CAST_RINT, m_rowLen);  // Half -> Int16

        // --- Step 4: 执行 XOR ---
        AscendC::LocalTensor<int16_t> xor_out = B_Calc.Get<int16_t>(); // 复用 B_Calc (覆盖 xor_mask)
        // XOR 需要一个临时 Buffer (大小与 mask 相当)
        // 我们可以复用 selMaskBuffer (它有 128B，足够大)
        AscendC::LocalTensor<uint8_t> xorTmp = selMaskBuffer.Get<uint8_t>(); 
        AscendC::Xor(xor_out, xor_bits, xor_mask, xorTmp, m_rowLen);

        // --- Step 5: 结果写回 (Int16 -> Half -> Int8) ---
        // 复用 reduceBuffer 存放 tempHalf
        AscendC::LocalTensor<half> outHalf = reduceBuffer.Get<half>();
        AscendC::Cast(outHalf, xor_out, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::Cast(outLocal, outHalf, AscendC::RoundMode::CAST_NONE, m_rowLen);
        if(AscendC::GetBlockIdx() == 0 && index == 0){
            AscendC::LocalTensor<int32_t> scalarprint = B_Scalar.Get<int32_t>(); 
            AscendC::printf("maxValScalar as int32_t: %f\n", maxValScalar.GetValue(0));
            AscendC::printf("maxValScalar as int32_t is in: %d\n", scalarprint.GetValue(1));
            AscendC::DumpTensor(bitsLocal, 59, m_rowLen);
            AscendC::DumpTensor(outLocal, 60, m_rowLen);
        }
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
    
    // 3个主要计算 Buffer，每个都足够存一行 float (2304 Bytes)
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc_Original;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceBuffer;
    
    AscendC::TBuf<AscendC::TPosition::VECCALC> selMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Scalar;
    
    AscendC::GlobalTensor<int8_t> bitsGlobal;
    AscendC::GlobalTensor<int32_t> votesGlobal;
    GM_ADDR m_votesGM;
    GM_ADDR m_bitsGM;
    GM_ADDR m_outputGM;
    uint32_t m_totalRows;
    uint32_t m_rowLen;
    uint32_t m_lenBurstAligned;
};

/**
  * @brief  matmul kernel function entry
  * @param  a: A matrix gm addr.
  * @param  b: B matrix gm addr.
  * @param  c: C matrix gm addr.
  * @param  workspace: Temporary gm space addr required by matmul calc.
  * @param  tilingGm: Tiling data addr. 
  * @retval None
  */
extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace,
                                                    GM_ADDR tilingGm)//tiligGm2 是第二次矩阵乘法的 tiling
{
    using A_T = int8_t;
    using B_T = int8_t;
    using C_T = int32_t;

    AscendC::TPipe pipe;
    TCubeTiling tiling;
    TCubeTiling tiling2;
    uint64_t localMemSize = 0;
    uint64_t localMemSize2 = 0;
    CopyTiling(&tiling, localMemSize, tilingGm);
    GM_ADDR tilingGm2 = tilingGm + 2048;
    CopyTiling(&tiling2, localMemSize2, tilingGm2);

    AscendC::GlobalTensor<A_T> aGlobal;
    AscendC::GlobalTensor<B_T> bGlobal;
    AscendC::GlobalTensor<C_T> cGlobal;
    AscendC::GlobalTensor<int8_t> myGlobalTensor;

    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(a), tiling.M * tiling.Ka);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(b), tiling.Ka * tiling.N);
    myGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspace), tiling.M * tiling.N); //用户自定义的workspace
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ C_T *>(c), tiling2.M * tiling2.N);

    int offsetA = 0;
    int offsetB = 0;
    int offsetC = 0;
    bool isTransA = false;
    bool isTransB = false;
    
    int tailM = 0;
    int tailN = 0;
    // Calculate the gm offset and tail size based on the blockidx.
    CalcGMOffset(GetBlockIdx(), tiling, offsetA, offsetB, offsetC, tailM, tailN, isTransA, isTransB);

    auto gmA = aGlobal[offsetA];
    auto gmB = bGlobal[offsetB];
    auto gmWorkSpace = myGlobalTensor[offsetC]; //用户自定义的workspace
    // auto gmC = cGlobal[offsetC];
    if(AscendC::GetBlockIdx() == 0){
        AscendC::DumpTensor(gmA,200,tiling.Ka);
    }

    if(AscendC::GetBlockIdx() == 0) {
    auto addrA = (uint64_t)gmA.GetPhyAddr();
    auto addrWS = (uint64_t)gmWorkSpace.GetPhyAddr();
    AscendC::printf("Addr A: %lu, Addr WS: %lu, Diff: %ld\n", addrA, addrWS, addrWS - addrA);
}

    /*- ------------------------------   第二个矩阵乘法的tiling ------------------------- -----*/
    // TCubeTiling tiling2;
    // uint64_t localMemSize2 = 0;
    // CopyTiling(&tiling2, localMemSize2, tilingGm2);
    // using A_T2 = half;
    // using B_T2 = half;
    // using C_T2 = float;
    
    // bool isTransA2 = false;
    // bool isTransB2 = true;

    

    /* ----------------------------   -----------------    END - -------------------------      -*/
    size_t batch_size = tiling.singleCoreM;
    /*----------------------------------------------预存的缓存区 ------------------------*/
    //A1缓存区-存放第二次乘法待乘矩阵
    AscendC::TBuf<AscendC::TPosition::A1> ABuf;
    pipe.InitBuffer(ABuf, tiling2.singleCoreM * tiling2.singleCoreK * sizeof(int8_t));
    
    
    // B1缓存区-存放待乘矩阵(1024KB)
    // AscendC::TBuf<AscendC::TPosition::B1> Bbuf;
    // pipe.InitBuffer(Bbuf, tiling.Ka * tiling.singleCoreN * sizeof(int8_t));
    // AscendC::LocalTensor<int8_t> B1 = Bbuf.Get<int8_t>();
    // AscendC::DataCopy(B1, gmB, tiling.Ka * tiling.singleCoreN);





    //VECCALC 缓存区 
    AscendC::TBuf<AscendC::TPosition::VECCALC> cBuf; 
    pipe.InitBuffer(cBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(C_T));  //输出为1*N的向量 SIZE=4MN
    AscendC::LocalTensor<C_T> cLocal = cBuf.Get<C_T>(tiling.singleCoreM * tiling.singleCoreN); //找一段比较大的内存，后面第二次矩阵乘法可以复用这段内存
    AscendC::Duplicate<C_T>(cLocal, (int32_t)0, tiling.singleCoreM * tiling.singleCoreN);
    AscendC::TBuf<AscendC::TPosition::VECCALC> oneBuf;//存放mod2之后的值
    pipe.InitBuffer(oneBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int16_t)); //SIZE = 2MN
    

    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf;//将mod2的值进行数据转换
    pipe.InitBuffer(sBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int8_t));    //SIZE = MN
    AscendC::LocalTensor<int8_t> sLocal = sBuf.Get<int8_t>();
    
    // /* */
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf, scalarBuf, sharedTmpBuf;
    pipe.InitBuffer(maskBuf, batch_size * sizeof(int16_t));//maskTensor 用于统计该行是否完成校验    SIZE = 2M
    pipe.InitBuffer(scalarBuf, 64);
    int sharedWorkSpace = ComputeMinWorkSize(sizeof(int16_t),tiling.N);
    // if(AscendC::GetBlockIdx() == 0)
    //     AscendC::printf("ssharedWorkSpace:%d:\n",sharedWorkSpace);
    pipe.InitBuffer(sharedTmpBuf, 128);
    
    /*----------------设定一些可以复用的内存！！！！！*/
    AscendC::TBuf<AscendC::TPosition::VECCALC> int16tmpBuf;
    pipe.InitBuffer(int16tmpBuf, tiling.singleCoreM * tiling.singleCoreN * sizeof(int16_t)); //SIZE = 2MN
    

    /*-------------------------设定结束------------------*/

    

    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T>,
           MatmulType<AscendC::TPosition::VECCALC, CubeFormat::ND, C_T>> mm;  //CO1是cube计算单元的直接输出
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling); // Initialize the matmul object.
    if (GetBlockIdx() >= tiling.usedCoreNum) {
        return;
    }
// #ifdef CUSTOM_ASCEND310P
//     // Set temp UB space when on ASCEND310P.
//     AscendC::TBuf<> tmpMMFormatUb;
//     AscendC::LocalTensor<uint8_t> mmFormatUb;
//     // pipe.InitBuffer(tmpMMFormatUb, localMemSize);
//     pipe.InitBuffer(tmpMMFormatUb, 32*1024);
//     mmFormatUb = tmpMMFormatUb.Get<uint8_t>(32*1024);
//     mm.SetLocalWorkspace(mmFormatUb);
// #endif
    mm.SetOrgShape(tiling.M, tiling.N, tiling.Ka, tiling.Kb);
    mm.SetTensorA(gmA, isTransA);
    mm.SetTensorB(gmB, isTransB);
    mm.SetTail(tailM, tailN);
    mm.IterateAll(cLocal);
    mm.End();

    /*-------------! 前面进行的是浮点矩阵乘法，这里要加一步mod2计算 Cast和And可以流水减少数据搬运时间  ----------------------------*/
    AscendC::TQueSync<PIPE_M, PIPE_V> sync2;
    sync2.SetFlag(0);
    sync2.WaitFlag(0);
    // AscendC::TQueSync<PIPE_M, PIPE_MTE2> sync;
    // sync.SetFlag(0);
    // sync.WaitFlag(0);
    AscendC::PipeBarrier<PIPE_ALL>(); 
     if(AscendC::GetBlockIdx()==0)
    {
        AscendC::printf("tiling2.singleCoreM, tiling2.singleCoreN, tiling2.singleCoreK:%d, %d, %d \n", tiling2.singleCoreM, tiling2.singleCoreN, tiling2.singleCoreK);
    }
    int dataLength = tiling.singleCoreM * tiling.singleCoreN;
    AscendC::LocalTensor<int16_t> int16dst = int16tmpBuf.Get<int16_t>();
    AscendC::LocalTensor<int16_t> oneTensor = oneBuf.Get<int16_t>();
    AscendC::Duplicate<int16_t>(oneTensor, (int16_t)1, tiling.singleCoreM * tiling.singleCoreN);
   
    AscendC::Cast(int16dst,cLocal,AscendC::RoundMode::CAST_NONE,dataLength);
    
    AscendC::And(int16dst, int16dst, oneTensor, dataLength);
    AscendC::PipeBarrier<PIPE_V>();
    if(AscendC::GetBlockIdx() == 0){
        // AscendC::DumpTensor(int16dst,1,tiling.singleCoreN);  
        // AscendC::DumpTensor(cLocal2,6,tiling2.singleCoreN);    
    }
    // AscendC::PipeBarrier<PIPE_V>();
    AscendC::LocalTensor<half> halfDst = oneTensor.ReinterpretCast<half>();
    AscendC::Cast(halfDst, int16dst, AscendC::RoundMode::CAST_NONE, dataLength);
    AscendC::LocalTensor<int8_t> c_int8t = int16dst.ReinterpretCast<int8_t>();
    AscendC::Cast(c_int8t, halfDst, AscendC::RoundMode::CAST_NONE, dataLength);
    AscendC::PipeBarrier<PIPE_ALL>(); 
    AscendC::DataCopy(gmWorkSpace, c_int8t, dataLength);
    // if(AscendC::GetBlockIdx() == 0){
    //     AscendC::DumpTensor(cLocal,100,tiling.singleCoreN);
    //     AscendC::DumpTensor(halfDst,101,tiling.singleCoreN);  
    //     AscendC::DumpTensor(c_int8t,102,tiling.singleCoreN);
    //     AscendC::DumpTensor(gmWorkSpace,103,tiling.singleCoreN); 
    // }
    // /*------------------------------------mod2End  --------------------------------------------*/

    // /* -------------    计算每个core的mask -----------------------------------------------------*/  计算mask可以和第二个矩阵乘法并行
    AscendC::LocalTensor<int16_t> maskTensor = maskBuf.Get<int16_t>(); 
    AscendC::LocalTensor<half> sharedTmpLocal = sharedTmpBuf.Get<half>();
    AscendC::LocalTensor<half> scalarSum = scalarBuf.Get<half>(2);
    for(int i = 0; i < batch_size; i++)
    {
        //ReduceSum只支持half和float类型，因为int16dst都是0,1数据，所以将int16_t转成half没有精度损失
        AscendC::ReduceSum<half>(scalarSum, halfDst[i*tiling.N], sharedTmpLocal, tiling.N);
        AscendC::PipeBarrier<PIPE_V>(); 
        maskTensor.SetValue(i,(int16_t)scalarSum.GetValue(0));//求和的结果存入maskTensor 
    }
    
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>> mm2;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm2, &tiling2);
    AscendC::LocalTensor<int32_t> cLocal2 = cLocal;

    // AscendC::DataCopy(bLocalInt8, gmB, bSize); 
    int offsetA2 = 0;
    int offsetB2 = 0;
    int offsetC2 = 0;
    int tailM2 = 0;
    int tailN2 = 0;
    
    // 【关键修改】：传入 tiling2 进行计算
    // 注意：这里最后一个参数 isTransB 对应 tiling2 的设置 (你的 GenerateTiling 中 api2 设置了 isTransB=true)
    // 根据你的 Tiling 代码：api2.SetBType(..., true); 
    // 所以这里最后两个参数应该是: isTransA=false, isTransB=true
    CalcGMOffset(GetBlockIdx(), tiling2, offsetA2, offsetB2, offsetC2, tailM2, tailN2, false, true);
    AscendC::GlobalTensor<int8_t> gmA2 = myGlobalTensor[offsetA2];
    AscendC::GlobalTensor<int8_t> gmB2 = bGlobal[offsetB2];
    auto gmC = cGlobal[offsetC2];
    if(AscendC::GetBlockIdx() == 1)
        AscendC::printf("offsetC2 in core1 = %d\n", offsetC2);
    mm2.SetOrgShape(tiling2.M, tiling2.N, tiling2.Ka, tiling2.Kb);
    AscendC::printf("tailM in core%d is %d\n",AscendC::GetBlockIdx(), tailM2);
    mm2.SetTensorA(gmWorkSpace, false);
    mm2.SetTensorB(gmB2, true);
    mm2.SetTail(tailM2, tailN2);
    mm2.IterateAll(gmC);
    mm2.End();
    // sync2.SetFlag(0);
    // sync2.WaitFlag(0);
    // if(AscendC::GetBlockIdx() == 0){
    //     AscendC::DumpTensor(gmWorkSpace,6,tiling2.singleCoreN);   
    //     AscendC::DumpTensor(gmB2,7,tiling2.singleCoreN);  
    // }
    auto votesPhy = const_cast<__gm__ int32_t*>(gmC.GetPhyAddr());
    GM_ADDR votesAddr = reinterpret_cast<__gm__ uint8_t*>(votesPhy);

    auto bitsPhy = const_cast<__gm__ int8_t*>(gmA.GetPhyAddr());
    GM_ADDR bitsAddr = reinterpret_cast<__gm__ uint8_t*>(bitsPhy);
    uint32_t rows = tiling2.singleCoreM;
    uint32_t rowLen = tiling2.singleCoreN;
    AscendC::PipeBarrier<PIPE_ALL>();
    if(AscendC::GetBlockIdx() == 0){
        AscendC::DumpTensor(gmA,200,tiling.Ka);
    }
    LdpcFlipping<int8_t> flipper;
    flipper.Init(votesAddr, bitsAddr, bitsAddr, rows, rowLen, &pipe);
    flipper.Process();

    // AscendC::DataCopy(gmC,cLocal2,tiling2.singleCoreM * tiling2.singleCoreN);

    /*------------------------翻转比特步骤，此前已用81KB,还有256-81=175KB----------------*/
    // //查找该翻转的比特
    // AscendC::LocalTensor<float> cLocal2Float = cLocal2.ReinterpretCast<float>();
    // AscendC::Cast(cLocal2Float, cLocal2, AscendC::RoundMode::CAST_NONE, tiling2.singleCoreM * tiling2.singleCoreN);
    // int32_t mask_in_reducemax = tiling2.singleCoreN;
    // AscendC::LocalTensor<float> scalarMax = scalarBuf.Get<float>(2);
    // int8_t repeatTime_in_ReduceMax = Ceiling(tiling2.singleCoreN * sizeof(int32_t), 256);
    // for(int i = 0; i < tiling2.singleCoreM; i++){
    //     int32_t current_offset = i * tiling2.singleCoreN;
    //     AscendC::ReduceMax(scalarMax, cLocal2Float[current_offset], cLocal2Float[current_offset], mask_in_reducemax, repeatTime_in_ReduceMax, 8, true);
    //     if(AscendC::GetBlockIdx() == 0)
    //         AscendC::DumpTensor(scalarMax,100,2);
    // } 
    
}
