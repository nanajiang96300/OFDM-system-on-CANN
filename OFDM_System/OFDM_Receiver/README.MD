这份 `README.md` 是为您完成的基于华为昇腾（Ascend）NPU 的 OFDM 物理层接收机系统工程的完整总结报告。它涵盖了项目架构、核心算法实现、关键调试历程及解决方案。

---

# Ascend NPU OFDM 物理层接收机系统

## 1. 项目简介

本项目实现了一个基于 **华为昇腾 (Ascend) NPU** 硬件加速的完整 OFDM 物理层通信链路。系统涵盖了从发射端 (TX) 到接收端 (RX) 的全流程，重点在于利用 NPU 算子加速关键信号处理模块。

**系统关键特性：**

- **端到端闭环**：数据源 $\rightarrow$ IFFT $\rightarrow$ 信道 $\rightarrow$ FFT $\rightarrow$ LS信道估计 $\rightarrow$ ZF均衡 $\rightarrow$ QAM解调 $\rightarrow$ LDPC解码 $\rightarrow$ BER验证。

- **全硬件加速**：FFT/IFFT、矩阵运算、ZF 均衡、LDPC 解码均在 NPU 上执行。

- **零误码验证**：在强视距 (LOS) 信道下实现 BER = 0.00000000。

- **鲁棒性设计**：包含完整的内存对齐处理、动态矩阵生成及详细的分级日志系统。

---

## 2. 工程结构

Plaintext

```
Project_Root/
├── input/
│   ├── x1_gm.bin          # LDPC 编码后的原始码字数据
│   ├── x2_gm.bin          # LDPC H 矩阵 (奇偶校验矩阵)
│   └── LS_x2.bin          # (可选) 预生成的 LS 插值矩阵
├── output/
│   └── golden.bin         # 用于比对的正确解码结果 (Golden Data)
├── model/
│   ├── idft256_mat_1192.om # IFFT 离线模型 (NPU)
│   └── dft256_mat_1192.om  # FFT 离线模型 (NPU)
├── gen_ls_data.py         # LS 插值矩阵离线生成工具
├── dft256_om.py           # FFT/IFFT 算子单元测试与封装
├── test_ldpc_pybind.py    # LDPC 算子单元测试
└── system_main.py         # [核心] 全链路主程序 (最终版代码)
```

---

## 3. 重要模块解释及实现

### 3.1 硬件 FFT/IFFT 处理器 (`FFTProcessor`)

功能：封装 ACL (Ascend Computing Language) 接口，加载 .om 模型执行 256 点变换。

关键实现：

- **Unit Gain**：验证了 NPU 算子具有单位增益特性，输入输出无需额外缩放 ($\times 1/N$)。

- **内存管理**：使用 `acl.rt.malloc` 分配 Device 侧内存，实现 Host-Device 高效搬运。

Python

```
class FFTProcessor:
    def forward(self, host_x):
        # 输入形状: [Batch, 2, 256] (实部/虚部 Planar 格式)
        input_ptr = acl.util.bytes_to_ptr(host_x.tobytes())
        acl.rt.memcpy(self.dev_in, ..., input_ptr, ..., HOST_TO_DEVICE)
        acl.mdl.execute(self.model_id, self.ds_in, self.ds_out)
        # ... (回传结果)
        return out_data
```

### 3.2 动态 LS 信道估计 (`generate_ls_matrix_in_memory`)

功能：构建基于导频的线性插值矩阵 $M$，使得 $H_{est} = M \times P_{rx}$。

创新点：为了避免读取错误的二进制文件，直接在内存中动态生成矩阵，确保导频位置和插值权重与当前配置（Pilot Pattern）绝对一致。

Python

```
def generate_ls_matrix_in_memory():
    # ...
    for k in range(N_FFT):
        if k in PILOT_INDICES:
            # 导频位置：消除 QPSK 符号影响 (除以导频值)
            matrix[idx, k] = 1.0 / QPSK_PILOT_VALUES[idx]
        else:
            # 数据位置：纯线性插值权重 (仅与距离有关)
            matrix[idx-1, k] = weight_l
            matrix[idx, k]   = weight_r
    # ... 转为 NPU 实数块格式 [R, -I; I, R]
```

### 3.3 速率匹配与 LDPC 解码

功能：解决 OFDM 物理层容量与 LDPC 码块大小不一致的问题。

实现：

- **OFDM 容量**：$1192 \times 220 \times 6 = 1,573,440$ bits。

- **LDPC 码长**：$12 \times 256 \times 512 = 1,572,864$ bits。

- **Padding 策略**：发送端补 576 个零，接收端解调后截断（De-padding）这 576 位，再送入 LDPC 解码器。

---

## 4. 调试问题总结与解决方案

在系统集成过程中，我们攻克了以下四个核心技术难题：

### 问题 1：ZF 均衡输出乱码 (NaN/Inf)

- **现象**：LS 估计结果看似正常，但经过 ZF 均衡后，数据出现巨大数值或 NaN，导致解调失败。

- **原因**：**内存不连续 (Memory Discontiguity)**。LS 输出是 `[Batch, 512]`，我们通过切片 `h[:, :256]` 提取实部。在 PyTorch/NPU 中，切片操作返回的是非连续内存（Strided View），而 C++ 自定义算子通常通过指针访问，假定内存是连续的，从而读到了脏数据。

- **解决方案**：在送入 ZF 算子前，强制执行 `.contiguous()`。

Python

```
# [Bug 代码]
h_r = h_comb[:, :256] # 非连续内存
# [Fix 代码]
h_r = h_comb[:, :256].contiguous() # 强制连续
h_i = h_comb[:, 256:].contiguous()
```

### 问题 2：LS 插值逻辑错误

- **现象**：导频位置信道估计正确，但数据位置相位完全错误。

- **原因**：在生成插值矩阵时，对数据子载波的权重也除以了导频符号 $S$。实际上，数据位置插值的是信道响应 $H$，与发送的导频符号无关。

- **解决方案**：分离处理逻辑。导频位置执行 $Y/S$，数据位置仅执行 $H_{interp}$。

Python

```
# gen_ls_data.py 中的修正
if k in PILOT_INDICES:
    matrix[...] = 1.0 / QPSK_PILOT # 修正：仅导频位置除以符号
else:
    matrix[...] = weight # 修正：数据位置仅使用线性权重
```

### 问题 3：FFT/IFFT 能量丢失与对齐

- **现象**：经过 IFFT $\rightarrow$ FFT 回环后，信号幅度衰减严重，或导频位置错位。

- **原因**：
  
  1. 误以为硬件算子没有归一化，手动乘以了 $1/256$，导致信号极弱。
  
  2. 频域视图差异：代码逻辑基于 Visual Domain (DC 在中心)，而标准 FFT 算子基于 Standard Domain (DC 在 0)。

- **解决方案**：
  
  1. **移除所有手动缩放**，确认算子为 Unit Gain。
  
  2. 在信道模拟时，如果使用标准 FFT 生成信道响应，需手动执行 `fftshift` 以对齐 Visual Domain。

### 问题 4：信道模型不适用

- **现象**：在随机白噪声信道下，线性插值效果极差。

- **原因**：线性插值 LS 算法假设信道在频域是平滑变化的（相干带宽 > 导频间隔）。完全随机的白噪声在频域剧烈跳变，无法插值。

- **解决方案**：采用 **多径信道模型 (Multipath)** 或 **强视距模型 (Strong LOS)**，确保频域响应平滑。

---

## 5. 注意事项

1. **环境依赖**：
   
   - 必须在华为 Ascend NPU 环境下运行（依赖 `torch_npu`, `acl`）。
   
   - 必须确保 `input/` 目录下包含正确的 `.bin` 数据文件。
   
   - 必须确保 `model/` 目录下包含编译好的 `.om` 模型文件。

2. **算子编译**：
   
   - 如果修改了 `ls_estimator_op` 或 `zf_equalization` 的 C++ 代码，必须重新编译生成 `.so` 文件。

3. **调试模式**：
   
   - 代码中设有 `DEBUG_MODE = True`。在正式性能测试（Benchmark）时，请将其关闭以避免打印日志造成的 I/O 瓶颈。

---

## 6. 如何运行

1. **准备环境**：设置 CANN 环境变量 (source set_env.sh)。

2. **运行主程序**：
   
   Bash
   
   ```
   python system_main.py
   ```

3. 预期输出：
   
   当一切正常时，您将看到如下输出，且 BER 为 0：
   
   Plaintext
   
   ```
   ==========================================================================================
   🚀 System Run: Full Receiver Pipeline (Debug Mode: ON)
   ==========================================================================================
   [INFO] Loading Resources...
   [DEBUG] LS_Matrix_Gen        | Generating correct interpolation matrix...
   ...
   [DEBUG] ZF_Output            | Mean: 0.7071 | Max: 1.0000 | ✅
   ...
   ==========================================================================================
   📊 Final Report
   ==========================================================================================
    Total Bits:   1572864
    Errors:       0
    BER:          0.00000000
   
    ✅ SYSTEM HEALTHY: Data Integrity Verified.
   ```
