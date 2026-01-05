#ifndef MATMUL_CUSTOM_TILING_H
#define MATMUL_CUSTOM_TILING_H
#include <cstdint>

// 【S0策略】预留 512 字节给系统 Tiling 数据，防止越界覆盖
#define FFT_TILING_OFFSET 512

struct FftTilingData {
    uint32_t totalBatch;
    uint32_t batchPerCore;
    uint32_t tileNum;
    uint32_t batchPerTile;
};

#endif
