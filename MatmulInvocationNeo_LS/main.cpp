/**
 * @file main.cpp
 * 修复了 memcpy 编译错误，并支持 Batch 维度参数化
 */
#include <cstring>  // ★ 修复：包含 memcpy 所需的头文件
#include "data_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#ifndef ASCENDC_CPU_DEBUG
#include "acl/acl.h"
#include "aclrtlaunch_matmul_custom.h"
#else
#include "tikicpulib.h"
extern "C" void matmul_custom(uint8_t *a, uint8_t *b, uint8_t *c, uint8_t *workspace, uint8_t *tiling);
#endif

extern void GenerateTiling(const char *socVersion, uint8_t *tilingBuf);

// ★ 通过修改此处的常量即可调整 Batch 维度
const uint32_t CURRENT_BATCH = 1192;

int32_t main(int32_t argc, char *argv[])
{
    const char *socVersion = SOC_VERSION;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    
    // 1. 根据 Batch 动态计算数据大小
    const uint32_t K_DIM = 32;       // 紧凑矩阵 K 维度 (16导频*2)
    const uint32_t N_DIM = 512;      // 输出 N 维度 (256子载波*2)

    size_t aFileSize = CURRENT_BATCH * K_DIM * sizeof(uint16_t);
    size_t bFileSize = K_DIM * N_DIM * sizeof(uint16_t);
    size_t cFileSize = CURRENT_BATCH * N_DIM * sizeof(float);
    
    printf("Configuring OFDM LS Estimator for Batch: %u\n", CURRENT_BATCH);
    printf("  Input A: %.2f MB\n", aFileSize / (1024.0 * 1024.0));
    printf("  Input B: %.2f KB\n", bFileSize / 1024.0);
    printf("  Output C: %.2f MB\n", cFileSize / (1024.0 * 1024.0));

    // 2. Tiling 与 Workspace 配置
    size_t tilingFileSize = sizeof(TCubeTiling) + sizeof(uint64_t);
    size_t workspaceSize = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
    
    uint8_t *tilingBuf = (uint8_t *)malloc(tilingFileSize);
    GenerateTiling(socVersion, tilingBuf);
    

    uint32_t blockDim = 8;


    printf("Launching with %d cores\n", blockDim);

#ifdef ASCENDC_CPU_DEBUG
    // CPU 调试模式内存分配
    uint8_t *a = (uint8_t *)AscendC::GmAlloc(aFileSize);
    uint8_t *b = (uint8_t *)AscendC::GmAlloc(bFileSize);
    uint8_t *c = (uint8_t *)AscendC::GmAlloc(cFileSize);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingFileSize);

    ReadFile("./input/x1_gm.bin", aFileSize, a, aFileSize);
    ReadFile("./input/x2_gm.bin", bFileSize, b, bFileSize);
    memcpy(tiling, tilingBuf, tilingFileSize); // ★ 此处 memcpy 现已可用

    ICPU_RUN_KF(matmul_custom, blockDim, a, b, c, workspace, tiling);
    WriteFile("./output/output.bin", c, cFileSize);

    AscendC::GmFree((void *)a); AscendC::GmFree((void *)b); AscendC::GmFree((void *)c);
    AscendC::GmFree((void *)workspace); AscendC::GmFree((void *)tiling);
#else
    // NPU 运行模式
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 分配 A, B, Workspace, Tiling, C 内存并拷贝
    uint8_t *aHost, *aDevice, *bHost, *bDevice, *cHost, *cDevice, *tilingHost, *tilingDevice, *workspaceDevice;

    // A
    CHECK_ACL(aclrtMallocHost((void **)(&aHost), aFileSize));
    CHECK_ACL(aclrtMalloc((void **)&aDevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x1_gm.bin", aFileSize, aHost, aFileSize);
    CHECK_ACL(aclrtMemcpy(aDevice, aFileSize, aHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // B
    CHECK_ACL(aclrtMallocHost((void **)(&bHost), bFileSize));
    CHECK_ACL(aclrtMalloc((void **)&bDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x2_gm.bin", bFileSize, bHost, bFileSize);
    CHECK_ACL(aclrtMemcpy(bDevice, bFileSize, bHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Workspace & Tiling
    CHECK_ACL(aclrtMalloc((void **)&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMallocHost((void **)(&tilingHost), tilingFileSize));
    CHECK_ACL(aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    memcpy(tilingHost, tilingBuf, tilingFileSize);
    CHECK_ACL(aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // C
    CHECK_ACL(aclrtMallocHost((void **)(&cHost), cFileSize));
    CHECK_ACL(aclrtMalloc((void **)&cDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 执行内核
    ACLRT_LAUNCH_KERNEL(matmul_custom)(blockDim, stream, aDevice, bDevice, cDevice, workspaceDevice, tilingDevice);
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 获取结果
    CHECK_ACL(aclrtMemcpy(cHost, cFileSize, cDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/output.bin", cHost, cFileSize);

    // 释放资源
    CHECK_ACL(aclrtFree(aDevice)); CHECK_ACL(aclrtFreeHost(aHost));
    CHECK_ACL(aclrtFree(bDevice)); CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFree(workspaceDevice));
    CHECK_ACL(aclrtFree(tilingDevice)); CHECK_ACL(aclrtFreeHost(tilingHost));
    CHECK_ACL(aclrtFree(cDevice)); CHECK_ACL(aclrtFreeHost(cHost));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
#endif
    
    free(tilingBuf);
    printf("Processing complete for Batch %u. Results saved to output/output.bin\n", CURRENT_BATCH);
    return 0;
}