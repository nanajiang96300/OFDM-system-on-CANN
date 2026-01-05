/**
 * @file main.cpp
 */
#include "data_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <chrono>
#include <vector>
#include <numeric>

#ifndef ASCENDC_CPU_DEBUG
#include "acl/acl.h"
#include "aclrtlaunch_matmul_custom.h"
#else
#include "tikicpulib.h"
// CPU 调试模式下通常不支持动态添加参数，这里仅作示意，实际 CPU 调试可能需要调整
extern "C" void matmul_custom(uint8_t *a, uint8_t *b, uint8_t *c, uint8_t *workspace, uint8_t *tiling);
#endif

extern void GenerateTiling(const char *socVersion, uint8_t *tilingBuf);

int32_t main(int32_t argc, char *argv[])
{
    // --- 1. 参数定义 ---
    const int32_t M = 256;
    const int32_t N = 256; 
    const int32_t K = 512;
    // const int64_t MAX_ITER = 1; // 【新增】定义迭代次数

    const char *socVersion = SOC_VERSION;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    
    // --- 2. 内存大小计算 ---
    size_t aFileSize = M * K * sizeof(uint8_t);  
    size_t bFileSize = K * N * sizeof(uint8_t); 
    size_t cFileSize = 256 * 512 * sizeof(uint32_t);    
    size_t tilingFileSize = 4096;
    
    // Workspace 计算
    size_t userWorkspaceSize = M * N * sizeof(int8_t); 
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
    size_t workspaceSize = userWorkspaceSize + systemWorkspaceSize;
    
    size_t c1FileSize = M * N * sizeof(uint8_t); 
    
    // Tiling 生成
    uint8_t *tilingBuf = (uint8_t *)malloc(tilingFileSize);
    GenerateTiling(socVersion, tilingBuf);

    uint32_t blockDim = reinterpret_cast<TCubeTiling *>(tilingBuf)->usedCoreNum;
    constexpr int STRIDE_INT32 = 8;
    size_t maskResultSize = blockDim * 32; 

#ifdef ASCENDC_CPU_DEBUG
    // ... (CPU 调试部分代码省略，主要修改点在 NPU 部分) ...
    // 注意：如果是 CPU 仿真，也需要修改 matmul_custom 的签名来匹配参数
#else
    // --- 3. NPU 资源初始化 ---
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // --- 4. 申请 Device 内存 & 拷贝数据 ---
    uint8_t *aHost, *aDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&aHost), aFileSize));
    CHECK_ACL(aclrtMalloc((void **)&aDevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/golden_enc_output.bin", aFileSize, aHost, aFileSize);
    CHECK_ACL(aclrtMemcpy(aDevice, aFileSize, aHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *bHost, *bDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&bHost), bFileSize));
    CHECK_ACL(aclrtMalloc((void **)&bDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/matrix_H.bin", bFileSize, bHost, bFileSize);
    CHECK_ACL(aclrtMemcpy(bDevice, bFileSize, bHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *workspaceDevice;
    CHECK_ACL(aclrtMalloc((void **)&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *tilingHost, *tilingDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&tilingHost), tilingFileSize));
    CHECK_ACL(aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingHost, tilingFileSize, tilingBuf, tilingFileSize, ACL_MEMCPY_HOST_TO_HOST));
    CHECK_ACL(aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    
    uint8_t *c1Host, *c1Device;
    CHECK_ACL(aclrtMallocHost((void **)(&c1Host), c1FileSize));
    CHECK_ACL(aclrtMalloc((void **)&c1Device, c1FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    
    uint8_t *cHost, *cDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&cHost), cFileSize));
    CHECK_ACL(aclrtMalloc((void **)&cDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *maskHost, *maskDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&maskHost), maskResultSize));
    CHECK_ACL(aclrtMalloc((void **)&maskDevice, maskResultSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // // --- 5. 执行 Kernel (单次发射，内部循环) ---
    // printf(">>> Launching Kernel with %ld internal iterations...\n", MAX_ITER);
    
    // 初始化 maskDevice 为 0 (可选，视 Kernel 逻辑而定)
    CHECK_ACL(aclrtMemset(maskDevice, maskResultSize, 0, maskResultSize));

    // 计时开始
    auto start = std::chrono::high_resolution_clock::now();

    // 【关键修改】：发射一次，传入 MAX_ITER
    // ACLRT_LAUNCH_KERNEL(matmul_custom)
    // (blockDim, stream, aDevice, bDevice, c1Device, maskDevice, cDevice, workspaceDevice, tilingDevice, MAX_ITER);
    ACLRT_LAUNCH_KERNEL(matmul_custom)
    (blockDim, stream, aDevice, bDevice, c1Device, maskDevice, cDevice, workspaceDevice, tilingDevice);
    
    // 同步等待 (等待 NPU 跑完所有迭代)
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 计时结束
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    
    printf(">>> Kernel execution completed.\n");
    printf(">>> Total Time (20 iters): %f ms\n", duration.count());
    // printf(">>> Average Time per iter: %f ms\n", duration.count() / MAX_ITER);

    // --- 6. 结果回传与校验 ---
    
    // 6.1 检查 Mask (校验最后一次迭代的收敛情况)
    CHECK_ACL(aclrtMemcpy(maskHost, maskResultSize, maskDevice, maskResultSize, ACL_MEMCPY_DEVICE_TO_HOST));
    
    int32_t totalMaskSum = 0; 
    int32_t *maskHostptr = (int32_t *)maskHost; 
    for (uint32_t j = 0; j < blockDim; j++) { 
        totalMaskSum += maskHostptr[j * STRIDE_INT32];
    }
    printf(">>> Final Check: Total Mask Sum = %d\n", totalMaskSum);
    
    if (totalMaskSum == 0) {
        printf("✅ Decoding Converged (Success)!\n");
    } else {
        printf("⚠️ Decoding Finished but NOT Converged (Sum > 0).\n");
    }

    // 6.2 保存结果数据
    CHECK_ACL(aclrtMemcpy(aHost, aFileSize, aDevice, aFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/dec_output.bin", aHost, aFileSize);
    printf(">>> Result saved to ./output/dec_output.bin\n");

    // --- 7. 资源释放 ---
    CHECK_ACL(aclrtFree(aDevice)); CHECK_ACL(aclrtFreeHost(aHost));
    CHECK_ACL(aclrtFree(bDevice)); CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFree(cDevice)); CHECK_ACL(aclrtFreeHost(cHost));
    CHECK_ACL(aclrtFree(c1Device)); CHECK_ACL(aclrtFreeHost(c1Host));
    CHECK_ACL(aclrtFree(workspaceDevice));
    CHECK_ACL(aclrtFree(tilingDevice)); CHECK_ACL(aclrtFreeHost(tilingHost));
    CHECK_ACL(aclrtFree(maskDevice)); CHECK_ACL(aclrtFreeHost(maskHost));

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
#endif
    free(tilingBuf);
    return 0;
}