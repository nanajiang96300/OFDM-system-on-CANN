/**
 * @file matmul_LS_custom_tiling.cpp - 只修改维度参数
 */
#include <cassert>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
using namespace matmul_tiling;
using namespace std;

void GenerateTiling(const char *socVersion, uint8_t *tilingBuf)
{
    // ★ 修复：正确的维度配置
    constexpr int32_t M = 32;               // 总batch数
    constexpr int32_t N = 512;              // LS矩阵输出维度
    constexpr int32_t K = 32;               // LS矩阵输入维度（导频）
    
    // ★ 关键修复：每核处理的数据量
    constexpr int32_t SINGLECORE_M = 4;     // 每核4个batch（32/8=4）
    constexpr int32_t SINGLECORE_N = 512;   // 每核处理全部512维输出
    
    // 其他参数保持不变
    TPosition leftPosition = TPosition::GM;     
    CubeFormat leftFormat = CubeFormat::ND;
    DataType leftDtype = DataType::DT_FLOAT16;  
    bool isTransA = false;
    
    TPosition rightPosition = TPosition::GM;    
    CubeFormat rightFormat = CubeFormat::ND; 
    DataType rightDtype = DataType::DT_FLOAT16; 
    bool isTransB = false;
    
    TPosition resultPosition = TPosition::GM;   
    CubeFormat resultFormat = CubeFormat::ND;
    DataType resultDtype = DataType::DT_FLOAT;  
    
    bool isBias = false;
    
    optiling::TCubeTiling tilingData;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    
    MultiCoreMatmulTiling tilingApi(*ascendcPlatform);
    
    // 设置矩阵类型
    tilingApi.SetAType(leftPosition, leftFormat, leftDtype, isTransA);
    tilingApi.SetBType(rightPosition, rightFormat, rightDtype, isTransB);
    tilingApi.SetCType(resultPosition, resultFormat, resultDtype);
    
    // 设置形状 - 关键修改K维度
    tilingApi.SetOrgShape(M, N, K);
    tilingApi.SetShape(M, N, K);
    
    if (ascendcPlatform->GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P) {
        tilingApi.SetSingleShape(SINGLECORE_M, SINGLECORE_N, -1);  
        int32_t mBlockNum = M / SINGLECORE_M;  // 32/4 = 8核
        int32_t nBlockNum = N / SINGLECORE_N;  // 512/512 = 1
        int32_t totalBlocks = mBlockNum * nBlockNum;  // 8×1 = 8
        tilingApi.SetDim(totalBlocks);
        
        std::cout << "Corrected Tiling:" << std::endl;
        std::cout << "  Total blocks: " << totalBlocks << std::endl;
        std::cout << "  Each core processes: " << SINGLECORE_M << " batches" << std::endl;
    } else {
        tilingApi.SetDim(ascendcPlatform->GetCoreNumAiv());
    }
    
    tilingApi.SetBias(isBias);
    tilingApi.SetBufferSpace(-1, -1, -1);
    
    int64_t res = tilingApi.GetTiling(tilingData);
    if (res == -1) {
        std::cout << "ERROR: gen tiling failed!" << std::endl;
        return;
    }
    
    // 调试输出
    std::cout << "Compact Matrix Tiling generated:" << std::endl;
    std::cout << "  Used cores: " << tilingData.get_usedCoreNum() << std::endl;
    std::cout << "  SingleCore M: " << tilingData.get_singleCoreM() << std::endl;
    std::cout << "  SingleCore N: " << tilingData.get_singleCoreN() << std::endl;
    std::cout << "  SingleCore K: " << tilingData.get_singleCoreK() << std::endl;
    std::cout << "  Matrix size reduced from [32×512] to [32×32]!" << std::endl;
    
    uint32_t tcubeTilingSize = tilingData.GetDataSize();
    tilingData.SaveToBuffer(tilingBuf, tcubeTilingSize);
    
    uint64_t localMemSize;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, localMemSize);
    *reinterpret_cast<uint64_t *>(tilingBuf + tcubeTilingSize) = localMemSize;
    
    return;
}