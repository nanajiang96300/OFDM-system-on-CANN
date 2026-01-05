#!/usr/bin/env python3
# coding=utf-8
import numpy as np
import os

# ==================== 参数 ====================
N_SUBCARRIERS = 256
PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128
PILOT_INDICES_VISUAL = sorted([128 - x for x in PILOT_OFFSETS] + [128 + x for x in PILOT_OFFSETS])
N_PILOTS = len(PILOT_INDICES_VISUAL)

# 注意：这里假设QPSK值的顺序对应于排序后的 PILOT_INDICES_VISUAL
QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

def complex_to_real_block(m_complex):
    M, N = m_complex.shape
    res = np.zeros((2*M, 2*N), dtype=np.float32)
    R, I = np.real(m_complex), np.imag(m_complex)
    res[0:M, 0:N] = R
    res[0:M, N:2*N] = I    
    res[M:2*M, 0:N] = -I   
    res[M:2*M, N:2*N] = R
    return res.astype(np.float16)

def build_ls_matrix_correct():
    """
    修正后的LS矩阵构建逻辑
    """
    
    # 空子载波定义
    GUARD_LEFT = list(range(0, 7))
    GUARD_RIGHT = list(range(250, 256))
    DC_CARRIERS = list(range(125, 132))
    ZERO_CARRIERS = set(GUARD_LEFT + GUARD_RIGHT + DC_CARRIERS)
    
    print(f"\n[Matrix Construction]")
    print(f"  Pilots: {PILOT_INDICES_VISUAL}")
    
    # 初始化矩阵
    matrix = np.zeros((N_PILOTS, N_SUBCARRIERS), dtype=np.complex64)
    
    for k in range(N_SUBCARRIERS):
        # 1. 空子载波
        if k in ZERO_CARRIERS:
            matrix[0, k] = 1.0 + 0j
            continue
        
        # 2. 导频位置
        if k in PILOT_INDICES_VISUAL:
            pilot_idx = PILOT_INDICES_VISUAL.index(k)
            # 必须除以QPSK符号以消除调制影响
            matrix[pilot_idx, k] = 1.0 / QPSK_PILOT_VALUES[pilot_idx]
            continue
        
        # 3. 数据位置：线性插值 + 解调
        idx = np.searchsorted(PILOT_INDICES_VISUAL, k)
        
        if idx == 0:
            # 小于第一个导频：外推（使用第一个导频）
            # 关键修正：也要除以对应的导频符号
            matrix[0, k] = 1.0 / QPSK_PILOT_VALUES[0]
        elif idx == N_PILOTS:
            # 大于最后一个导频：外推（使用最后一个导频）
            # 关键修正：也要除以对应的导频符号
            matrix[N_PILOTS - 1, k] = 1.0 / QPSK_PILOT_VALUES[N_PILOTS - 1]
        else:
            # 两个导频之间：线性插值
            l_pilot_idx = idx - 1
            r_pilot_idx = idx
            
            l_pilot_k = PILOT_INDICES_VISUAL[l_pilot_idx]
            r_pilot_k = PILOT_INDICES_VISUAL[r_pilot_idx]
            
            # 插值权重
            weight_r = (k - l_pilot_k) / (r_pilot_k - l_pilot_k)
            weight_l = 1.0 - weight_r
            
            # 关键修正：权重必须除以对应的QPSK导频值
            # 这样矩阵乘法结果才是单纯的信道响应 H，不含 S
            matrix[l_pilot_idx, k] = weight_l / QPSK_PILOT_VALUES[l_pilot_idx]
            matrix[r_pilot_idx, k] = weight_r / QPSK_PILOT_VALUES[r_pilot_idx]
    
    return matrix

def verify_matrix(matrix):
    """验证矩阵逻辑"""
    print(f"\n[Matrix Verification]")
    # 简单检查：数据子载波的权重是否被复数旋转了（说明除以了QPSK）
    test_data_k = PILOT_INDICES_VISUAL[0] + 1
    if test_data_k < PILOT_INDICES_VISUAL[1]:
        col = matrix[:, test_data_k]
        non_zero = np.where(np.abs(col) > 1e-6)[0]
        print(f"  Data pos k={test_data_k} uses pilot indices: {non_zero}")
        # 检查值是否包含虚部（因为QPSK不仅是实数，除以它会产生虚部）
        val = col[non_zero[0]]
        print(f"  Weight value: {val:.4f} (Complex check: {'Is Complex' if np.iscomplex(val) else 'Real only'})")
        print(f"  Note: Data weights SHOULD be complex now (due to QPSK division).")

def run_gen():
    print(f"="*70)
    print(f"Generating FIXED LS Matrix (De-modulation included)")
    print(f"="*70)
    
    os.makedirs("input", exist_ok=True)
    m_vis = build_ls_matrix_correct()
    verify_matrix(m_vis)
    
    m_real = complex_to_real_block(m_vis)
    m_real.tofile("input/LS_x2.bin")
    
    print(f"\n{'='*70}")
    print(f"✅ input/LS_x2.bin generated correctly.")
    print(f"   Now data subcarriers will be correctly demodulated during LS.")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    run_gen()