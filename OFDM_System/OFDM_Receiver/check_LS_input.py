import numpy as np
import os

def check_matrix_logic_v2():
    print("=== 验证 LS 数据生成逻辑 (V2 - 适配修正后的矩阵) ===")
    
    try:
        x1_all = np.fromfile("input/LS_x1.bin", dtype=np.float16).reshape(1192, 32)
        x1_vec = x1_all[0].astype(np.float32)
        x2_mat = np.fromfile("input/LS_x2.bin", dtype=np.float16).reshape(32, 512).astype(np.float32)
    except FileNotFoundError:
        print("错误文件未找到")
        return

    # 1. 还原输入 (不变)
    pilots_r = x1_vec[:16]
    pilots_i = x1_vec[16:]
    pilots_complex = pilots_r + 1j * pilots_i 

    # 2. 还原权重 (关键修正!)
    # 修正后的矩阵结构:
    # [ R   I ]
    # [-I   R ]
    # 我们应该从右上角 (0:16, 256:) 取虚部 I，或者从左下角取 -1 * (-I)
    w_real = x2_mat[:16, :256]      # Top-Left = Real
    w_imag = x2_mat[:16, 256:]      # Top-Right = Imag (正确!)
    # w_imag_check = -1 * x2_mat[16:, :256] # Bottom-Left = -Imag
    
    w_complex = w_real + 1j * w_imag 

    # 3. 模拟 NPU 计算
    npu_res = x1_vec @ x2_mat 
    npu_c_real = npu_res[:256]
    npu_c_imag = npu_res[256:]
    npu_complex_result = npu_c_real + 1j * npu_c_imag

    # 4. 计算真值 (Standard)
    std_complex_result = pilots_complex @ w_complex

    # 5. 对比
    print(f"\n[结果对比 - 前5个子载波]")
    print(f"{'Index':<5} | {'NPU Output':<30} | {'Standard Complex Mul':<30}")
    print("-" * 75)
    for i in range(5, 10): # 跳过前5个0
        print(f"{i:<5} | {npu_complex_result[i]:.4f} | {std_complex_result[i]:.4f}")

    diff = np.abs(npu_complex_result - std_complex_result)
    print(f"\n平均误差: {np.mean(diff):.6f}")

    if np.mean(diff) < 1e-4:
        print("✅ 验证通过! NPU计算逻辑与标准复数乘法一致。")
    else:
        print("❌ 验证失败")

if __name__ == "__main__":
    check_matrix_logic_v2()