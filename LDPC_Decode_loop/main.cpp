/**
 * @file main.cpp
 *
 * Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "data_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <chrono> // 添加头文件
#include <vector>
#include <numeric>

#ifndef ASCENDC_CPU_DEBUG
#include "acl/acl.h"
#include "aclrtlaunch_matmul_custom.h"
#else
#include "tikicpulib.h"
extern "C" void matmul_custom(uint8_t *a, uint8_t *b, uint8_t *c, uint8_t *workspace, uint8_t *tiling);
#endif
extern void GenerateTiling(const char *socVersion, uint8_t *tilingBuf);
extern void GenerateTiling2(const char *socVersion, uint8_t *tilingBuf);

int32_t main(int32_t argc, char *argv[])
{
    const int32_t M = 256;
    const int32_t N = 256; //Batch
    const int32_t K = 512;
    const char *socVersion = SOC_VERSION;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    size_t aFileSize = M * K * sizeof(uint8_t);  // uint16_t represent half
    size_t bFileSize = K * N * sizeof(uint8_t); // uint16_t represent half
    size_t cFileSize = 256 * 512 * sizeof(uint32_t);    //存入第二次矩阵乘法的结果
    // size_t LDPCCheckSize = M * N *sizeof(uint16_t);

    size_t tilingFileSize = 4096;
    size_t userWorkspaceSize = M * N * sizeof(int8_t); //存第一次计算的结果
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
    size_t workspaceSize = userWorkspaceSize + systemWorkspaceSize;
    size_t c1FileSize = M * N * sizeof(uint8_t); //存第一次计算的结果
    uint8_t *tilingBuf = (uint8_t *)malloc(tilingFileSize);
    GenerateTiling(socVersion, tilingBuf);

    uint32_t blockDim = reinterpret_cast<TCubeTiling *>(tilingBuf)->usedCoreNum;
    constexpr int STRIDE_INT32 = 8;
    size_t maskResultSize = blockDim * 32; 

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *a = (uint8_t *)AscendC::GmAlloc(aFileSize);
    uint8_t *b = (uint8_t *)AscendC::GmAlloc(bFileSize);
    uint8_t *c = (uint8_t *)AscendC::GmAlloc(cFileSize);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingFileSize);
    // uint8_t *LDPCCheck = (uint16_t *)AscendC::GmAlloc(LDPCCheckSize);
    ReadFile("./input/x1_gm.bin", aFileSize, a, aFileSize);
    ReadFile("./input/x2_gm.bin", bFileSize, b, bFileSize);
    memcpy_s(tiling, tilingFileSize, tilingBuf, tilingFileSize);

    ICPU_RUN_KF(matmul_custom, blockDim, a, b, c, workspace, tiling);

    WriteFile("./output/output.bin", c, cFileSize);

    AscendC::GmFree((void *)a);
    AscendC::GmFree((void *)b);
    AscendC::GmFree((void *)c);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
#else
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    uint8_t *aHost;
    uint8_t *aDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&aHost), aFileSize));
    CHECK_ACL(aclrtMalloc((void **)&aDevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x1_gm.bin", aFileSize, aHost, aFileSize);
    CHECK_ACL(aclrtMemcpy(aDevice, aFileSize, aHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *bHost;
    uint8_t *bDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&bHost), bFileSize));
    CHECK_ACL(aclrtMalloc((void **)&bDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x2_gm.bin", bFileSize, bHost, bFileSize);
    CHECK_ACL(aclrtMemcpy(bDevice, bFileSize, bHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *workspaceDevice;
    CHECK_ACL(aclrtMalloc((void **)&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *tilingHost;
    uint8_t *tilingDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&tilingHost), tilingFileSize));
    CHECK_ACL(aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingHost, tilingFileSize, tilingBuf, tilingFileSize, ACL_MEMCPY_HOST_TO_HOST));
    CHECK_ACL(aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    
    uint8_t *c1Host;
    uint8_t *c1Device;
    CHECK_ACL(aclrtMallocHost((void **)(&c1Host), c1FileSize));
    CHECK_ACL(aclrtMalloc((void **)&c1Device, c1FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *cHost;
    uint8_t *cDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&cHost), cFileSize));
    CHECK_ACL(aclrtMalloc((void **)&cDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *maskHost;
    uint8_t *maskDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&maskHost), maskResultSize));
    CHECK_ACL(aclrtMalloc((void **)&maskDevice, maskResultSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 假设 maskResultSize, aFileSize 等变量已定义
    // 假设 dDevice 是存放正在被翻转的比特的 Device 指针
    // 假设 dHost 是用于回传结果的 Host 指针
    std::vector<double> time_records;
    for (int i = 0; i < 20; i++) {
        auto start = std::chrono::high_resolution_clock::now();
        // 1. 启动内核
        // CHECK_ACL(aclrtMemset(cDevice, cFileSize, 0, cFileSize)); // 在 Launch Kernel 前添加
        ACLRT_LAUNCH_KERNEL(matmul_custom)
        (blockDim, stream, aDevice, bDevice, c1Device, maskDevice, cDevice, workspaceDevice, tilingDevice);
        
        // 2. 同步流 (确保计算完成)
        CHECK_ACL(aclrtSynchronizeStream(stream));
        /*-----------------计时结束 ---------------------*/
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = end - start;
        time_records.push_back(duration.count());
        printf("Iteration %d: Kernel execution time = %f ms\n", i, duration.count());

        CHECK_ACL(aclrtMemcpy(aHost, aFileSize, aDevice, aFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
        // 3. 只有满足条件才把 Mask 拷回来检查 (减少 Host-Device 通信开销)
        // 这里使用 (i+1)%5==0，表示在第 5, 10, 15, 20 次运行时检查
        // 如果想从第 1 次就开始查，也可以用 i%5==0
        if ((i + 1) % 1 == 0) {
            // 拷回 Mask
            CHECK_ACL(aclrtMemcpy(maskHost, maskResultSize, maskDevice, maskResultSize, ACL_MEMCPY_DEVICE_TO_HOST));
            // 计算总和
            int32_t totalMaskSum = 0; 
            printf("iteration %d ,maskHost[0] = %d\n",i,(int32_t)maskHost[0]);
            printf("iteration %d ,maskDevice[0] = %d\n",i,(int32_t)maskDevice[0]);
            int32_t *maskHostptr = (int32_t *)maskHost; 
            for (uint32_t j = 0; j < blockDim; j++) { 
                int32_t coreVal = maskHostptr[j * STRIDE_INT32];
                
                // // 打印调试
                // printf("Core %d Val: %d\n", j, coreVal);
                
                totalMaskSum += coreVal;
            }
            printf("Iteration %d Check: Total Mask Sum = %d\n", i, totalMaskSum);
            if (totalMaskSum == 0) {
                printf(">>> Decoding Success at iteration %d! Saving result and exiting.\n", i);
                CHECK_ACL(aclrtMemcpy(aHost, aFileSize, aDevice, aFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
                WriteFile("./output/output.bin", aHost, aFileSize);
                break; 
            } else {
                printf(">>> Decoding not yet finished (Sum > 0), continuing...\n");
            }
        }
    }
    double sum_time = std::accumulate(time_records.begin(), time_records.end(), 0.0);
    double avg_time = sum_time / time_records.size();
    printf(">>> Average Kernel Time: %f ms\n", avg_time);
    // printf("i<20 iteration done!!!!!!\n");
    CHECK_ACL(aclrtMemcpy(aHost, aFileSize, aDevice, aFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    // 在 ACLRT_LAUNCH_KERNEL 之前
    // ACLRT_LAUNCH_KERNEL(matmul_custom)
    //     (blockDim, stream, aDevice, bDevice, c1Device, maskDevice, cDevice, workspaceDevice, tilingDevice);
        
    //     // 2. 同步流 (确保计算完成)
    // CHECK_ACL(aclrtSynchronizeStream(stream));
    // CHECK_ACL(aclrtMemcpy(cHost, cFileSize, cDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    // 如果跑完20次还没 Break，说明没完全译码成功，在循环外再保存一次最终结果
    WriteFile("./output/output.bin", aHost, aFileSize);
    CHECK_ACL(aclrtFree(aDevice));
    CHECK_ACL(aclrtFreeHost(aHost));
    CHECK_ACL(aclrtFree(bDevice));
    CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFree(workspaceDevice));
    CHECK_ACL(aclrtFree(tilingDevice));
    CHECK_ACL(aclrtFreeHost(tilingHost));
    CHECK_ACL(aclrtFree(cDevice));
    CHECK_ACL(aclrtFreeHost(cHost));

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
#endif
    free(tilingBuf);
    return 0;
}