/**
 * @file pybind11.cpp
 *
 * Copyright (C) 2024. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "acl/acl.h"
#include "aclrtlaunch_matmul_LS_custom.h"
#include "kernel_tiling/kernel_tiling.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"

// extern uint8_t *GenerateTiling();

extern "C" void GenerateTiling(const char *socVersion, uint8_t *tilingBuf);

namespace my_matmul_LS {
at::Tensor run_matmul_LS_custom(const at::Tensor &a, const at::Tensor &b)
{

// namespace my_matmul_LS {
// at::Tensor run_matmul_custom(const at::Tensor &a, const at::Tensor &b)
// {
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    auto c =
        at::empty({a.sizes()[0], b.sizes()[1]}, at::TensorOptions().dtype(at::kFloat).device(a.options().device()));

    auto ascendc_platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    size_t user_workspace_size = 0;
    size_t system_workspace_size = static_cast<size_t>(ascendc_platform->GetLibApiWorkSpaceSize());
    size_t workspace_size = user_workspace_size + system_workspace_size;
    // auto workspace_tensor =
    //     at::empty({workspace_size}, at::TensorOptions().dtype(at::kByte).device(a.options().device()));
    auto workspace_tensor = at::empty({static_cast<int64_t>(workspace_size)}, 
                                  at::TensorOptions().dtype(at::kByte).device(a.options().device()));

    size_t tilingFileSize = sizeof(TCubeTiling);
    uint8_t *tilingHost;
    uint8_t *tilingDevice;

    aclrtMallocHost((void **)(&tilingHost), tilingFileSize + sizeof(uint64_t)); // 预留ub内存大小空间
    aclrtMalloc((void **)&tilingDevice, tilingFileSize + sizeof(uint64_t), ACL_MEM_MALLOC_HUGE_FIRST);

    // 2. 获取当前 SOC_VERSION (根据你的 CMake 宏)
#ifdef CUSTOM_ASCEND310P
    const char* soc = "Ascend310P3"; 
#else
    const char* soc = "Ascend310B1"; // 根据实际情况
#endif

    // 3. 正确调用：直接传入 tilingHost 指针，让函数把数据填进去
    GenerateTiling(soc, tilingHost); 

    // 4. 拷贝到 Device
    aclrtMemcpy(tilingDevice, tilingFileSize + sizeof(uint64_t), tilingHost, tilingFileSize + sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE);

#ifdef CUSTOM_ASCEND310P
    uint32_t blockDim = 2;
#else
    uint32_t blockDim = 8;
#endif
    ACLRT_LAUNCH_KERNEL(matmul_LS_custom)
    (blockDim, acl_stream, const_cast<void *>(a.storage().data()), const_cast<void *>(b.storage().data()),
      const_cast<void *>(c.storage().data()),
     const_cast<void *>(workspace_tensor.storage().data()), tilingDevice);
     
    return c;
}
}

PYBIND11_MODULE(matmul_LS_custom, m) 
{
    m.doc() = "matmul_LS_custom pybind11 interfaces";
    m.def("run_matmul_LS_custom", &my_matmul_LS::run_matmul_LS_custom, "");
}