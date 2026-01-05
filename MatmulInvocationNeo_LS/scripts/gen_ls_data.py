#!/usr/bin/env python3
# coding=utf-8
import numpy as np
import os

# ==================== 1. 参数配置 ====================
N_SUBCARRIERS = 256
BATCH_SIZE = 1192

# 导频位置 (相对于 Visual Center 128)
PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
PILOT_INDICES_VISUAL = sorted([128 - x for x in PILOT_OFFSETS] + [128 + x for x in PILOT_OFFSETS])
N_PILOTS = len(PILOT_INDICES_VISUAL)

# QPSK 导频值
QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

# ==================== 2. 核心函数 ====================

def complex_to_real_block(m_complex):
    """
    构造标准复数乘法矩阵 (Corrected Logic)
    [ R   I ]
    [-I   R ]
    """
    M, N = m_complex.shape
    res = np.zeros((2*M, 2*N), dtype=np.float32)
    R, I = np.real(m_complex), np.imag(m_complex)
    
    res[0:M, 0:N] = R
    res[0:M, N:2*N] = I    
    res[M:2*M, 0:N] = -I   
    res[M:2*M, N:2*N] = R
    
    return res.astype(np.float16)

def build_visual_interp_matrix():
    """在【直观视图】(DC在中间) 下构建插值矩阵"""
    # 这里的逻辑保持你原有的逻辑不变，方便理解
    matrix = np.zeros((N_PILOTS, N_SUBCARRIERS), dtype=np.complex64)
    
    # 定义 Visual 视角的空子载波
    GUARD_LEFT = list(range(0, 7))
    GUARD_RIGHT = list(range(250, 256))
    DC_CARRIERS = list(range(125, 132))
    ZERO_CARRIERS = set(GUARD_LEFT + GUARD_RIGHT + DC_CARRIERS)
    
    for k in range(N_SUBCARRIERS):
        if k in ZERO_CARRIERS: continue
        
        idx = np.searchsorted(PILOT_INDICES_VISUAL, k)
        
        if idx == 0: 
            p_idx = 0
            matrix[p_idx, k] = 1.0 / QPSK_PILOT_VALUES[p_idx]
        elif idx == N_PILOTS:
            p_idx = N_PILOTS - 1
            matrix[p_idx, k] = 1.0 / QPSK_PILOT_VALUES[p_idx]
        else:
            l_p, r_p = PILOT_INDICES_VISUAL[idx-1], PILOT_INDICES_VISUAL[idx]
            weight_r = (k - l_p) / (r_p - l_p)
            weight_l = 1.0 - weight_r
            matrix[idx-1, k] = weight_l * (1.0 / QPSK_PILOT_VALUES[idx-1])
            matrix[idx, k] = weight_r * (1.0 / QPSK_PILOT_VALUES[idx])
    return matrix

# ==================== 3. 主流程 ====================

def run_gen():
    print(f"Generating LS data with Hardware Alignment...")
    os.makedirs("input", exist_ok=True)
    
    # 1. 构建直观视图的插值矩阵 (Visual Matrix)
    # 这一步生成的矩阵，第 0 列对应 Visual Index 0 (Guard Band)
    m_vis = build_visual_interp_matrix() # Shape: [16, 256]
    
    # 2. 【关键修正】重排矩阵列：Visual -> Hardware
    # NPU FFT 输出是 ifftshift 后的顺序，所以矩阵也要对应 shift
    # np.fft.ifftshift 会将 [0...127, 128...255] 变为 [128...255, 0...127]
    # 对矩阵的列(axis=1)进行 shift
    m_hw = np.fft.ifftshift(m_vis, axes=1) 
    
    # 3. 转实数块
    m_real = complex_to_real_block(m_hw)
    m_real.tofile("input/LS_x2.bin")
    
    # 4. 同时生成一个适配 Hardware Order 的导频输入，用于 check 脚本
    # 只是为了验证，实际测试中这部分由 FFT 算子输出
    print(f"✅ 文件已更新: input/LS_x2.bin (Hardware Order Aligned)")
    print(f"   说明: 已将矩阵列序重排，适配 FFT 输出的 DC-at-Zero 格式")

if __name__ == "__main__":
    run_gen()