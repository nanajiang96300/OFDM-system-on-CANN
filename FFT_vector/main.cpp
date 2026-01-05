#include "data_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclrtlaunch_matmul_custom.h"
#include "matmul_custom_tiling.h"

extern void GenerateTiling(const char *socVersion, uint8_t *tilingBuf);

static inline uint8_t BitReverse8(uint8_t x)
{
    uint8_t r = 0;
    for (int i = 0; i < 8; ++i) {
        r = (uint8_t)((r << 1) | (x & 1));
        x >>= 1;
    }
    return r;
}

int32_t main(int32_t argc, char *argv[])
{
    (void)argc; (void)argv;
    const char *socVersion = SOC_VERSION;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);

    // 【修改点】同步 Batch 大小为 16
    constexpr int32_t BATCH = 1024;
    constexpr int32_t N = 256;

    size_t constFileSize = 4096; // 稍微放大 Buffer 读取，避免 Host 越界，安全起见
    size_t inputFileSize = (size_t)BATCH * (size_t)N * 2 * sizeof(uint16_t);
    size_t outputFileSize = inputFileSize;

    size_t tilingFileSize = FFT_TILING_OFFSET + sizeof(FftTilingData) + 256; 
    size_t workspaceSize  = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());

    uint8_t *tilingBuf = (uint8_t *)malloc(tilingFileSize);
    memset(tilingBuf, 0, tilingFileSize);
    GenerateTiling(socVersion, tilingBuf);

    uint32_t blockDim = reinterpret_cast<TCubeTiling *>(tilingBuf)->usedCoreNum;

    // --- ACL init ---
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // --- host buffers ---
    uint8_t *constHost = nullptr;
    uint8_t *inputHost = nullptr;
    uint8_t *inputHostBr = nullptr; 
    uint8_t *tilingHost = nullptr;
    uint8_t *outputHost = nullptr;

    CHECK_ACL(aclrtMallocHost((void **)(&constHost), constFileSize));
    CHECK_ACL(aclrtMallocHost((void **)(&inputHost), inputFileSize));
    CHECK_ACL(aclrtMallocHost((void **)(&inputHostBr), inputFileSize));
    CHECK_ACL(aclrtMallocHost((void **)(&tilingHost), tilingFileSize));
    CHECK_ACL(aclrtMallocHost((void **)(&outputHost), outputFileSize));

    // 注意：文件名不用改，但内容其实只有 16 Batch
    ReadFile("./input/fft_constants.bin", constFileSize, constHost, constFileSize);
    ReadFile("./input/fft_input_1024.bin", inputFileSize, inputHost, inputFileSize);
    memcpy(tilingHost, tilingBuf, tilingFileSize);

    // --- Bit-Reversal ---
    std::array<uint8_t, 256> rev{};
    for (int i = 0; i < 256; ++i) rev[(size_t)i] = BitReverse8((uint8_t)i);

    const uint16_t *in  = reinterpret_cast<const uint16_t *>(inputHost);
    uint16_t *out = reinterpret_cast<uint16_t *>(inputHostBr);

    for (int b = 0; b < BATCH; ++b) {
        size_t base = (size_t)b * (size_t)2 * (size_t)N;
        for (int i = 0; i < N; ++i) {
            out[base + (size_t)i] = in[base + (size_t)rev[(size_t)i]]; 
            out[base + (size_t)N + (size_t)i] = in[base + (size_t)N + (size_t)rev[(size_t)i]]; 
        }
    }

    // --- device buffers ---
    uint8_t *devConst = nullptr;
    uint8_t *devInput = nullptr;
    uint8_t *devOutput = nullptr;
    uint8_t *devWorkspace = nullptr;
    uint8_t *devTiling = nullptr;

    CHECK_ACL(aclrtMalloc((void **)&devConst, constFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&devInput, inputFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&devOutput, outputFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&devWorkspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&devTiling, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(devConst, constFileSize, constHost, constFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devInput, inputFileSize, inputHostBr, inputFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devTiling, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    ACLRT_LAUNCH_KERNEL(matmul_custom)(blockDim, stream, devInput, devConst, devOutput, devWorkspace, devTiling);
    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(outputHost, outputFileSize, devOutput, outputFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/output.bin", outputHost, outputFileSize);

    CHECK_ACL(aclrtFree(devConst));
    CHECK_ACL(aclrtFree(devInput));
    CHECK_ACL(aclrtFree(devOutput));
    CHECK_ACL(aclrtFree(devWorkspace));
    CHECK_ACL(aclrtFree(devTiling));
    
    CHECK_ACL(aclrtFreeHost(constHost));
    CHECK_ACL(aclrtFreeHost(inputHost));
    CHECK_ACL(aclrtFreeHost(inputHostBr));
    CHECK_ACL(aclrtFreeHost(outputHost));
    CHECK_ACL(aclrtFreeHost(tilingHost));

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    free(tilingBuf);
    return 0;
}
