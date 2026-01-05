import torch
import torch_npu
import numpy as np
from pybind import matmul_LS_custom
import time
import os

class LSEstimator:
    def __init__(self, batch_size=1192):
        self.batch_size = batch_size
        self.K_DIM = 32  # 16 导频 * 2 (实虚部)
        self.N_DIM = 512 # 256 子载波 * 2 (实虚部)
        
        # 1. 导频位置索引 (根据你提供的 LS 数据生成脚本)
        pilot_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
        self.pilot_indices = sorted([128 - x for x in pilot_offsets] + [128 + x for x in pilot_offsets])

    def extract_and_format_pilots(self, fft_out_complex):
        """
        fft_out_complex: shape [1192, 256], dtype complex64 (NPU Tensor)
        返回: [1192, 32], dtype float16 (NPU Tensor, Contiguous)
        """
        # 提取导频点
        pilots_rx = fft_out_complex[:, self.pilot_indices] # [1192, 16]
        
        # 按照你 complex_to_real_block 的逻辑：先实部后虚部拼接
        # 使用 torch.cat 保证在 NPU 上直接操作
        pilots_real = pilots_rx.real.to(torch.float16)
        pilots_imag = pilots_rx.imag.to(torch.float16)
        
        # 拼接成 [1192, 32]
        res = torch.cat([pilots_real, pilots_imag], dim=1)
        
        # 关键点：确保内存连续，否则 NPU 算子读取地址会漂移
        return res.contiguous()

    def run(self, pilots_npu, matrix_m_npu):
        """
        pilots_npu: [1192, 32] float16
        matrix_m_npu: [32, 512] float16
        """
        # 调用你验证通过的 pybind 接口
        # 注意：算子内部 M=1192, K=32, N=512 是硬编码的
        return matmul_LS_custom.run_ls_estimator(pilots_npu, matrix_m_npu)

# ==========================================
# 模块单元测试 (仿照你的测试脚本)
# ==========================================
def main_test():
    print("--- LS 模块集成验证 (Batch=1192) ---")
    
    # 1. 加载你的标杆数据 (x1_gm.bin, x2_gm.bin, golden.bin)
    # 假设路径与你的算子测试脚本一致
    base_path = "./input" # 请根据实际修改
    x1_path = os.path.join(base_path, "LS_x1.bin")
    x2_path = os.path.join(base_path, "LS_x2.bin")
    golden_path = "./output/LS_golden.bin" # 对应你生成脚本的 output/golden.bin

    if not os.path.exists(x1_path):
        print(f"错误: 找不到测试文件 {x1_path}，请先运行数据生成脚本。")
        return

    # 加载并搬运到 NPU
    x1_np = np.fromfile(x1_path, dtype=np.float16).reshape(1192, 32)
    x2_np = np.fromfile(x2_path, dtype=np.float16).reshape(32, 512)
    golden_np = np.fromfile(golden_path, dtype=np.float32).reshape(1192, 512)

    a_npu = torch.from_numpy(x1_np).npu().contiguous()
    b_npu = torch.from_numpy(x2_np).npu().contiguous()
    golden_npu = torch.from_numpy(golden_np).npu()

    # 2. 运行模块逻辑
    ls_module = LSEstimator(batch_size=1192)
    
    print("正在执行 LS 算子...")
    output = ls_module.run(a_npu, b_npu)
    torch.npu.synchronize()

    # 3. 精度检查
    diff = torch.abs(output - golden_npu)
    max_err = torch.max(diff).item()
    mean_err = torch.mean(diff).item()

    print("\n" + "="*30)
    print(f"最大绝对误差: {max_err:.6f}")
    print(f"平均绝对误差: {mean_err:.6f}")
    
    if max_err < 1e-5:
        print("验证结果: 成功 (与单体测试一致)")
    else:
        print("验证结果: 失败 (请检查内存连续性或维度)")
    print("="*30)

if __name__ == "__main__":
    if torch.npu.is_available():
        main_test()