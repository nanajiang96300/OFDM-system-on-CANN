import torch
import torch_npu
import numpy as np
import qamdemapper_custom # 你的 so 模块

def python_golden_qam64_demod(input_i, input_q):
    """
    Python 实现的 64-QAM 硬解调 (Binary Mapping)
    用于生成对比的 Golden 数据
    """
    # 归一化因子 (对应你 C++ 里的 6.4807406984f)
    scale = 6.4807406984
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / scale
    
    def get_min_idx(val):
        # 寻找最近邻的电平索引
        distances = np.abs(val[:, None] - levels)
        return np.argmin(distances, axis=1)

    idx_i = get_min_idx(input_i.cpu().numpy())
    idx_q = get_min_idx(input_q.cpu().numpy())

    # 转为比特 (Binary Mapping: index 7 -> 111, index 0 -> 000)
    # 这里的顺序必须与你算子 outputLocal.SetValue 的顺序严格一致
    res = np.zeros((len(input_i), 6), dtype=np.uint8)
    res[:, 0] = (idx_i >> 2) & 1
    res[:, 1] = (idx_i >> 1) & 1
    res[:, 2] = idx_i & 1
    res[:, 3] = (idx_q >> 2) & 1
    res[:, 4] = (idx_q >> 1) & 1
    res[:, 5] = idx_q & 1
    return res.flatten()

# 1. 准备数据 (模拟 main.cpp 读入 .bin 的行为)
num_symbols = 1192 * 220
device = "npu:0"

# 如果你有现成的 bin 文件，可以用 np.fromfile 读入
# i_data = torch.from_numpy(np.fromfile("./input/input_input_I.bin", dtype=np.float32)).to(device)
# q_data = torch.from_numpy(np.fromfile("./input/input_input_Q.bin", dtype=np.float32)).to(device)

# 或者生成随机测试数据
i_data = torch.randn(num_symbols, dtype=torch.float32).to(device)
q_data = torch.randn(num_symbols, dtype=torch.float32).to(device)

print(f"📦 测试规模: {num_symbols} 符号")

# 2. 运行 NPU 算子
npu_output = qamdemapper_custom.run_qam_demod(i_data, q_data)
npu_output_np = npu_output.cpu().numpy()

# 3. 获取 Python Golden 结果
golden_output = python_golden_qam64_demod(i_data, q_data)

# 4. 精度比对
errors = np.sum(npu_output_np != golden_output)
ber = errors / len(golden_output)

print("="*40)
print(f"结果校验结果:")
print(f"总比特数: {len(golden_output)}")
print(f"错误比特: {errors}")
print(f"误码率 (BER): {ber:.6e}")
print("="*40)

if errors == 0:
    print("✅ [PASS] NPU 输出与 Python Golden 完全一致！")
else:
    print("❌ [FAIL] 存在数据差异，请检查算子逻辑或电平阈值。")