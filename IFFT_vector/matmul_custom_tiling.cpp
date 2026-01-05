#include <cassert>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "matmul_custom_tiling.h"

using namespace matmul_tiling;

void GenerateTiling(const char *socVersion, uint8_t *tilingBuf)
{
    (void)socVersion;

    // 【修改 1】总任务量 1024
    constexpr uint32_t TOTAL_BATCH = 1192;
    constexpr uint32_t USED_CORES  = 8;
    
    // 每个核分 128 个 Batch
    constexpr uint32_t BATCH_PER_CORE = TOTAL_BATCH / USED_CORES; 
    
    // 【修改 2】单次切分 32 个 Batch (占用约 128KB UB，安全且高效)
    // 这样每个核循环 128/32 = 4 次
    constexpr uint32_t BATCH_PER_TILE = 32; 
    constexpr uint32_t TILE_NUM       = BATCH_PER_CORE / BATCH_PER_TILE;

    FftTilingData tilingData;
    tilingData.totalBatch   = TOTAL_BATCH;
    tilingData.batchPerCore = BATCH_PER_CORE;
    tilingData.tileNum      = TILE_NUM;
    tilingData.batchPerTile = BATCH_PER_TILE;

    optiling::TCubeTiling standardTiling;
    standardTiling.set_usedCoreNum(USED_CORES);
    standardTiling.SaveToBuffer(tilingBuf, standardTiling.GetDataSize());

    auto *customData = reinterpret_cast<FftTilingData *>(tilingBuf + FFT_TILING_OFFSET);
    *customData = tilingData;
}
