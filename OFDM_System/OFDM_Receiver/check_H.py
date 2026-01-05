import numpy as np
import os

# 配置
BATCH_SIZE = 1192
N_FFT = 256
PILOT_OFFSETS = [11, 25, 39, 57, 75, 89, 103, 117]
VISUAL_CENTER = 128

def check_distribution():
    # 1. 模拟 FFT 输出的导频 (假设幅度为 1.0 的标准信号)
    # 因为我们只关心数量级，不关心具体值，所以用全 1 或者随机数都可以
    # 这里用随机数模拟真实情况
    print("Simulating raw H magnitude...")
    pilots_vis = (np.random.randn(BATCH_SIZE, 16) + 1j * np.random.randn(BATCH_SIZE, 16))
    
    # 将导频归一化到模值为 1 (模拟标准接收功率)
    pilots_vis = pilots_vis / np.abs(pilots_vis)
    
    # 2. 读取原始权重矩阵 (假设之前是没有 Scaling 的，或者我们可以反推)
    # 为了看到原始量级，我们重新生成一个【无缩放】的矩阵
    from gen_ls_data import build_visual_interp_matrix
    
    # 获取原始 Visual Matrix (不乘任何 Scale Factor)
    m_vis = build_visual_interp_matrix() # [16, 256] Complex
    
    # 3. 计算 H = P @ W
    # [B, 16] @ [16, 256]
    h_est = pilots_vis @ m_vis # [B, 256]
    
    # 4. 统计模值 |H|
    h_abs = np.abs(h_est)
    
    mean_val = np.mean(h_abs)
    max_val = np.max(h_abs)
    min_val = np.min(h_abs)
    
    print("\n[Raw H Statistics (Without Scaling)]")
    print(f"  Mean |H| : {mean_val:.4f}")
    print(f"  Max  |H| : {max_val:.4f}")
    print(f"  Min  |H| : {min_val:.4f}")
    
    # 5. 计算推荐缩放因子
    # 目标是让 Mean |H| = 1.0
    rec_scale = 1.0 / mean_val
    print(f"\n[Recommendation]")
    print(f"  Target Mean : 1.0")
    print(f"  Sugg. Scale : 1 / {mean_val:.2f} = {rec_scale:.6f}")

if __name__ == "__main__":
    check_distribution()