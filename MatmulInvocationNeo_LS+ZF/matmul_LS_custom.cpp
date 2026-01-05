/**
 * @file matmul_LS_custom.cpp - LS估计+直接ZF均衡融合算子
 * 优化：省去数据转换，直接在实数块矩阵上进行ZF均衡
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

__aicore__ inline void CalcGMOffset(int blockIdx, const TCubeTiling &tiling, int &offsetA, int &offsetB, int &offsetC,
                                    int &tailM, int &tailN, bool isTransA, bool isTransB)
{
    uint32_t mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
    uint32_t mCoreIndx = blockIdx % mSingleBlocks;
    uint32_t nCoreIndx = blockIdx / mSingleBlocks;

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

/**
 * LS+ZF融合kernel类
 */
class LSZFFusionKernel {
public:
    __aicore__ inline LSZFFusionKernel() {}
    
    __aicore__ inline void Init(GM_ADDR pilots, GM_ADDR lsMatrix,
                               GM_ADDR rxReal, GM_ADDR rxImag,
                               GM_ADDR eqReal, GM_ADDR eqImag,
                               const TCubeTiling &tiling, AscendC::TPipe *pipe
                            )
    {
        int32_t blockIdx = AscendC::GetBlockIdx();
        constexpr int32_t batchPerCore = 4;
        constexpr int32_t subcarriers = 256;
        
        // ★ 基于成功LS的GM设置
        pilotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pilots), 32 * 32);
        lsMatrixGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(lsMatrix), 32 * 512);
        
        // ZF均衡输入输出设置
        int32_t signalOffset = blockIdx * batchPerCore * subcarriers;
        rxRealGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(rxReal) + signalOffset, batchPerCore * subcarriers);
        rxImagGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(rxImag) + signalOffset, batchPerCore * subcarriers);
        eqRealGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(eqReal) + signalOffset, batchPerCore * subcarriers);
        eqImagGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(eqImag) + signalOffset, batchPerCore * subcarriers);
        
        // 缓冲区初始化
        constexpr int32_t BUFFER_NUM = 2;

        pipe->InitBuffer(mmWorkBuf, 32 * 1024);//分配32k的workspace内存

        pipe->InitBuffer(lsChannelBuf, batchPerCore * 512 * sizeof(float));  // LS结果缓冲区(float)
        pipe->InitBuffer(inQueueRxReal, BUFFER_NUM, subcarriers * sizeof(half));
        pipe->InitBuffer(inQueueRxImag, BUFFER_NUM, subcarriers * sizeof(half));
        pipe->InitBuffer(outQueueEqReal, BUFFER_NUM, subcarriers * sizeof(half));
        pipe->InitBuffer(outQueueEqImag, BUFFER_NUM, subcarriers * sizeof(half));
        pipe->InitBuffer(zfWorkBuf, subcarriers * 6 * sizeof(half));  // ZF计算临时缓冲区
        
        this->pipe = pipe;
        this->tiling = tiling;
        this->localMemSize = localMemSize;
        this->batchPerCore = batchPerCore;
        this->subcarriers = subcarriers;
    }
    
    __aicore__ inline void Process() {
        // 第一步：LS信道估计（完全保持成功的LS代码）
        PerformLSEstimation();
        AscendC::TQueSync<PIPE_M, PIPE_V> sync;
        sync.SetFlag(0);
        sync.WaitFlag(0);
        
        // 第二步：ZF均衡（基于LS结果）
        for (int32_t batch = 0; batch < batchPerCore; batch++) {
            CopyInSignal(batch);
            PerformZFEqualization(batch);
            CopyOutResult(batch);
        }
    }

private:
    __aicore__ inline void PerformLSEstimation() {
        // ★ 完全使用成功LS版本的代码
        int offsetA = 0, offsetB = 0, offsetC = 0, tailM = 0, tailN = 0;
        CalcGMOffsetBatch(AscendC::GetBlockIdx(), tiling, offsetA, offsetB, offsetC, tailM, tailN);

        auto gmA = pilotsGm[offsetA];
        auto gmB = lsMatrixGm[offsetB];
        
        // LS结果存储在本地缓冲区中
        AscendC::LocalTensor<float> lsResult = lsChannelBuf.Get<float>(batchPerCore * 512);
        
        Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>,
               MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>,
               MatmulType<AscendC::TPosition::VECOUT, CubeFormat::ND, float>> mm;
               
        REGIST_MATMUL_OBJ(pipe, GetSysWorkSpacePtr(), mm, &tiling);
        
// #ifdef CUSTOM_ASCEND310P
//         AscendC::TBuf<> tmpMMFormatUb;
//         AscendC::LocalTensor<uint8_t> mmFormatUb;
//         pipe->InitBuffer(tmpMMFormatUb, localMemSize);
//         mmFormatUb = tmpMMFormatUb.Get<uint8_t>(localMemSize);
//         mm.SetLocalWorkspace(mmFormatUb);
// #endif

        AscendC::LocalTensor<uint8_t> mmFormatUb = mmWorkBuf.Get<uint8_t>(32 * 1024);//从init预定义分配的内存读
        


        mm.SetOrgShape(tailM, tailN, 32, 32);
        mm.SetTensorA(gmA, false);
        mm.SetTensorB(gmB, false);
        mm.SetTail(tailM, tailN);
        
        mm.IterateAll(lsResult);
        // ★ 调试：验证LS结果的存储布局
        // if(AscendC::GetBlockIdx() == 0) {
        //     // 检查连续8个元素，看是否符合预期的ND布局
        //     AscendC::DumpTensor(lsResult, 100, 16);  // 输出更多元素检查布局
        // }
        mm.End();
    }
    
    __aicore__ inline void CopyInSignal(int32_t batchIdx) {
        AscendC::LocalTensor<half> rxRealLocal = inQueueRxReal.AllocTensor<half>();
        AscendC::LocalTensor<half> rxImagLocal = inQueueRxImag.AllocTensor<half>();
        
        int32_t offset = batchIdx * subcarriers;
        AscendC::DataCopy(rxRealLocal, rxRealGm[offset], subcarriers);
        AscendC::DataCopy(rxImagLocal, rxImagGm[offset], subcarriers);
        
        inQueueRxReal.EnQue(rxRealLocal);
        inQueueRxImag.EnQue(rxImagLocal);
    }
    
    __aicore__ inline void PerformZFEqualization(int32_t batchIdx) {
        AscendC::LocalTensor<half> rxReal = inQueueRxReal.DeQue<half>();
        AscendC::LocalTensor<half> rxImag = inQueueRxImag.DeQue<half>();
        
        AscendC::LocalTensor<half> eqReal = outQueueEqReal.AllocTensor<half>();
        AscendC::LocalTensor<half> eqImag = outQueueEqImag.AllocTensor<half>();
        
        // 分配ZF计算临时空间
        AscendC::LocalTensor<half> zfWork = zfWorkBuf.Get<half>(subcarriers * 6);
        AscendC::LocalTensor<half> hReal = zfWork;                          
        AscendC::LocalTensor<half> hImag = zfWork[subcarriers];            
        AscendC::LocalTensor<half> h2 = zfWork[subcarriers * 2];           
        AscendC::LocalTensor<half> temp1 = zfWork[subcarriers * 3];        
        AscendC::LocalTensor<half> temp2 = zfWork[subcarriers * 4];        
        AscendC::LocalTensor<half> recip = zfWork[subcarriers * 5];        
        
        // 信道提取（保持不变）
        AscendC::LocalTensor<float> lsResult = lsChannelBuf.Get<float>(batchPerCore * 512);
    
        // ★ 修复：使用本地batch索引，不是全局索引
        // batchIdx 已经是当前核心的本地索引 [0, 1, 2, 3]
        int32_t localBatchOffset = batchIdx * 512;        // [0, 512, 1024, 1536]
        int32_t realOffset = localBatchOffset;             // 前256个：实部
        int32_t imagOffset = localBatchOffset + 256;      // 后256个：虚部
        
        // ★ 使用本地偏移访问LS结果
        AscendC::Cast(hReal, lsResult[realOffset], AscendC::RoundMode::CAST_NONE, subcarriers);
        AscendC::Cast(hImag, lsResult[imagOffset], AscendC::RoundMode::CAST_NONE, subcarriers);
        
        // // ★ 调试：验证各个核心的数据访问
        // if(batchIdx == 0) {  // 每个核心的第一个batch
        //     int32_t coreIdx = AscendC::GetBlockIdx();
        //     AscendC::LocalTensor<half> debugReal = zfWork;
        //     AscendC::Duplicate(debugReal[0], static_cast<half>(coreIdx), 1);      // 输出core编号
        //     AscendC::Duplicate(debugReal[1], static_cast<half>(realOffset), 1);   // 输出访问偏移
        //     AscendC::DumpTensor(debugReal, 300 + coreIdx, 2);  // 每个核心用不同desc
        //     AscendC::DumpTensor(hReal, 310 + coreIdx, 3);      // 各核心的LS提取结果
        // }
        
        // ★ 完整的ZF均衡计算 - 所有核心都执行
        
        // 计算 |H|^2 = hReal^2 + hImag^2
        AscendC::Mul(h2, hReal, hReal, subcarriers);
        AscendC::Mul(temp1, hImag, hImag, subcarriers);
        AscendC::Add(h2, h2, temp1, subcarriers);
        AscendC::Adds(h2, h2, static_cast<half>(1e-6), subcarriers);
        AscendC::Reciprocal(recip, h2, subcarriers);
        
        // 计算实部：X_real = (Y_real * H_real + Y_imag * H_imag) / |H|^2
        AscendC::Mul(temp1, rxReal, hReal, subcarriers);
        AscendC::Mul(temp2, rxImag, hImag, subcarriers);
        AscendC::Add(temp1, temp1, temp2, subcarriers);
        AscendC::Mul(eqReal, temp1, recip, subcarriers);
        
        // 计算虚部：X_imag = (Y_imag * H_real - Y_real * H_imag) / |H|^2
        AscendC::Mul(temp1, rxImag, hReal, subcarriers);
        AscendC::Mul(temp2, rxReal, hImag, subcarriers);
        AscendC::Sub(temp1, temp1, temp2, subcarriers);
        AscendC::Mul(eqImag, temp1, recip, subcarriers);
        
        // ★ 可选调试：只在第0核心第0批次输出
        // if(AscendC::GetBlockIdx() == 0 && batchIdx == 0) {
        //     AscendC::DumpTensor(eqReal, 10, 5);   // 最终实部
        //     AscendC::DumpTensor(eqImag, 11, 5);   // 最终虚部
        // }
        
        outQueueEqReal.EnQue(eqReal);
        outQueueEqImag.EnQue(eqImag);
        
        inQueueRxReal.FreeTensor(rxReal);
        inQueueRxImag.FreeTensor(rxImag);
    }
    
    __aicore__ inline void CopyOutResult(int32_t batchIdx) {
        AscendC::LocalTensor<half> eqReal = outQueueEqReal.DeQue<half>();
        AscendC::LocalTensor<half> eqImag = outQueueEqImag.DeQue<half>();
        
        int32_t offset = batchIdx * subcarriers;
        AscendC::DataCopy(eqRealGm[offset], eqReal, subcarriers);
        AscendC::DataCopy(eqImagGm[offset], eqImag, subcarriers);
        
        outQueueEqReal.FreeTensor(eqReal);
        outQueueEqImag.FreeTensor(eqImag);
    }
    
    // ★ 保持成功的LS函数不变
    __aicore__ inline void CalcGMOffsetBatch(int blockIdx, const TCubeTiling &tiling, 
                                            int &offsetA, int &offsetB, int &offsetC, 
                                            int &tailM, int &tailN) {
        uint32_t mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
        uint32_t mCoreIndx = blockIdx % mSingleBlocks;
        uint32_t nCoreIndx = blockIdx / mSingleBlocks;
        
        offsetA = mCoreIndx * 32 * tiling.singleCoreM;
        offsetB = nCoreIndx * tiling.singleCoreN;                
        offsetC = mCoreIndx * tiling.N * tiling.singleCoreM + nCoreIndx * tiling.singleCoreN;
        
        tailM = tiling.M - mCoreIndx * tiling.singleCoreM;
        tailM = tailM < tiling.singleCoreM ? tailM : tiling.singleCoreM;
        tailN = tiling.N - nCoreIndx * tiling.singleCoreN;
        tailN = tailN < tiling.singleCoreN ? tailN : tiling.singleCoreN;
    }

private:
    AscendC::TPipe *pipe;
    TCubeTiling tiling;
    uint64_t localMemSize;
    int32_t batchPerCore, subcarriers;
    
    AscendC::GlobalTensor<half> pilotsGm, lsMatrixGm;
    AscendC::GlobalTensor<half> rxRealGm, rxImagGm, eqRealGm, eqImagGm;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lsChannelBuf, zfWorkBuf, mmWorkBuf;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQueueRxReal, inQueueRxImag;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQueueEqReal, outQueueEqImag;
};

extern "C" __global__ __aicore__ void matmul_LS_custom(
    GM_ADDR pilots, GM_ADDR lsMatrix, GM_ADDR rxReal, GM_ADDR rxImag,
    GM_ADDR eqReal, GM_ADDR eqImag, GM_ADDR workspace, GM_ADDR tilingGm)
{
    AscendC::TPipe pipe;
    TCubeTiling tiling;
    uint64_t localMemSize = 0;
    CopyTiling(&tiling, localMemSize, tilingGm);

    if (GetBlockIdx() >= tiling.usedCoreNum) {
        return;
    }
    
    LSZFFusionKernel fusionKernel;
    fusionKernel.Init(pilots, lsMatrix, rxReal, rxImag, eqReal, eqImag, tiling, &pipe);//最后那个参数去掉
    fusionKernel.Process();
}