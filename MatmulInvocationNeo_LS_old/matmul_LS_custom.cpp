/**
 * @file matmul_LS_custom.cpp - 恢复原始工作版本，不做kernel内导频提取
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace matmul;

__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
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
 * @brief 计算GM偏移 - 适配新的维度[32,32]×[32,512]
 */
// 在CalcGMOffsetBatch函数中，确保正确计算偏移
__aicore__ inline void CalcGMOffsetBatch(int blockIdx, const TCubeTiling &tiling, 
                                        int &offsetA, int &offsetB, int &offsetC, 
                                        int &tailM, int &tailN)
{
    uint32_t mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
    uint32_t mCoreIndx = blockIdx % mSingleBlocks;
    uint32_t nCoreIndx = blockIdx / mSingleBlocks;
    
    // ★ 关键：Ka现在是32而不是512
    offsetA = mCoreIndx * 32 * tiling.singleCoreM;           // 32 = 新的Ka
    offsetB = nCoreIndx * tiling.singleCoreN;                
    offsetC = mCoreIndx * tiling.N * tiling.singleCoreM + nCoreIndx * tiling.singleCoreN;
    
    tailM = tiling.M - mCoreIndx * tiling.singleCoreM;
    tailM = tailM < tiling.singleCoreM ? tailM : tiling.singleCoreM;
    tailN = tiling.N - nCoreIndx * tiling.singleCoreN;
    tailN = tailN < tiling.singleCoreN ? tailN : tiling.singleCoreN;
}

extern "C" __global__ __aicore__ void matmul_LS_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace,
                                                    GM_ADDR tilingGm)
{
    using A_T = half;
    using B_T = half;
    using C_T = float;
    
    AscendC::TPipe pipe;
    TCubeTiling tiling;
    uint64_t localMemSize = 0;
    CopyTiling(&tiling, localMemSize, tilingGm);
    
    if (GetBlockIdx() >= tiling.usedCoreNum) {
        return;
    }
    
    // 设置全局tensor - 新的维度
    AscendC::GlobalTensor<A_T> aGlobal;
    AscendC::GlobalTensor<B_T> bGlobal;
    AscendC::GlobalTensor<C_T> cGlobal;
    
    // 设置buffer大小 - 更新为新维度
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(a), 1192 * 32);      // [32,32]
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(b), 32 * 512);     // [32,512]
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ C_T *>(c), 1192 * 512);     // [32,512]
    
    // 计算当前核的数据偏移
    int offsetA = 0, offsetB = 0, offsetC = 0;
    int tailM = 0, tailN = 0;
    CalcGMOffsetBatch(GetBlockIdx(), tiling, offsetA, offsetB, offsetC, tailM, tailN);
    

    // test
    // if (GetBlockIdx() == 0) {
    //     auto aGlobal = reinterpret_cast<__gm__ float *>(a);
    //     aGlobal[0] = aGlobal[0] + 999.0f;  // 添加一个明显的偏移
    // }
    

    // 获取当前核处理的数据slice
    auto gmA = aGlobal[offsetA];
    auto gmB = bGlobal[offsetB];
    auto gmC = cGlobal[offsetC];
    
    // 创建并初始化Matmul对象 - 保持原有逻辑
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, C_T>> mm;
           
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);


#ifdef CUSTOM_ASCEND310P
    AscendC::TBuf<> tmpMMFormatUb;
    AscendC::LocalTensor<uint8_t> mmFormatUb;
    pipe.InitBuffer(tmpMMFormatUb, localMemSize);
    mmFormatUb = tmpMMFormatUb.Get<uint8_t>(localMemSize);
    mm.SetLocalWorkspace(mmFormatUb);
#endif
    
    // 设置形状和tensor - 新的Ka=32
    mm.SetOrgShape(tailM, tailN, 32, 32);  // 更新Ka和Kb为32
    mm.SetTensorA(gmA, false);
    mm.SetTensorB(gmB, false);
    mm.SetTail(tailM, tailN);
    
    // 执行计算
    mm.IterateAll(gmC);
    mm.End();
}