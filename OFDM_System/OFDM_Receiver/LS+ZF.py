import numpy as np
import torch
import torch_npu
import acl
import os
import sys

# 引用算子模块
sys.path.append(os.getcwd())
from ls_estimator_op import LSEstimator
from pybind import zf_equalization

# ==================== 配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
EPSILON = 1e-3
CORE_NUM = 8
BATCH_PER_CORE = 149

# 索引配置
PILOT_OFFSETS = [11, 25, 39, 57, 75, 89, 103, 117]
VISUAL_CENTER = 128

def get_subcarrier_indices():
    """精确计算导频、DC、保护间隔和数据子载波的索引"""
    # 1. 导频索引
    pilots = sorted([VISUAL_CENTER - x for x in PILOT_OFFSETS] + [VISUAL_CENTER + x for x in PILOT_OFFSETS])
    
    # 2. 直流子载波 (7 DC)
    dc_indices = list(range(VISUAL_CENTER - 3, VISUAL_CENTER + 4)) # 125,126,127,128,129,130,131
    
    # 3. 保护间隔 (7 Guard left, 6 Guard right)
    guard_left = list(range(0, 7))
    guard_right = list(range(N_FFT - 6, N_FFT))
    
    # 4. 排除以上所有，提取数据子载波 (220个)
    all_excluded = set(pilots + dc_indices + guard_left + guard_right)
    data_indices = [i for i in range(N_FFT) if i not in all_excluded]
    
    return pilots, data_indices

HW_PILOT_INDICES, DATA_INDICES = get_subcarrier_indices()
NUM_DATA_CARRIERS = len(DATA_INDICES) # 应为 220

def run_scan():
    acl.init()
    torch.npu.set_device(0)
    print(f"\n[System] Data Subcarriers identified: {NUM_DATA_CARRIERS}")

    # 1. 准备数据
    x_golden = (np.random.randn(BATCH_SIZE, N_FFT) + 1j * np.random.randn(BATCH_SIZE, N_FFT)).astype(np.complex64)
    h_golden = (np.random.randn(BATCH_SIZE, N_FFT) + 1j * np.random.randn(BATCH_SIZE, N_FFT)).astype(np.complex64)
    h_golden = h_golden / np.abs(h_golden) 
    y_received = h_golden * x_golden
    
    # 准备 LS 输入
    p_rx = y_received[:, HW_PILOT_INDICES]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    p_npu = torch.from_numpy(p_comb).npu().half()
    
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    # 2. 运行 LS 算子
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    h_combined = ls_est.run(p_npu, m_npu) 
    
    # 类型转换与搬运
    h_cpu = h_combined.cpu().float() 
    h_r_cpu = h_cpu[:, :256].contiguous().half()
    h_i_cpu = h_cpu[:, 256:].contiguous().half()
    
    h_r_npu, h_i_npu = h_r_cpu.npu(), h_i_cpu.npu()
    y_r_npu = torch.from_numpy(np.ascontiguousarray(y_received.real)).npu().half()
    y_i_npu = torch.from_numpy(np.ascontiguousarray(y_received.imag)).npu().half()
    
    # 3. 运行 ZF 算子 (输出维度仍为 1192 * 256)
    print("[Processing] Running ZF Operator...")
    xr, xi = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
    torch.npu.synchronize()
    
    # 4. 【关键新增】提取数据子载波 (220维)
    # 将结果转回 float 并搬运到 CPU
    xr_full = xr.float().cpu().numpy()
    xi_full = xi.float().cpu().numpy()
    
    # 只提取数据子载波部分进行验证
    xr_data = xr_full[:, DATA_INDICES]
    xi_data = xi_full[:, DATA_INDICES]
    npu_val_data = xr_data + 1j * xi_data # 维度: (1192, 220)
    
    # 5. 准备预期值 (同样只提取数据子载波)
    h_val_cpu = h_r_cpu.float().numpy() + 1j * h_i_cpu.float().numpy()
    mag_sq = np.abs(h_val_cpu)**2 + EPSILON
    expected_full = (y_received * np.conj(h_val_cpu)) / mag_sq
    expected_data = expected_full[:, DATA_INDICES] # 维度: (1192, 220)
    
    # 6. 验证扫描 (在 220 个数据载波中进行)
    print("\n" + "="*90)
    print(f"{'Core':<5} | {'Batch':<6} | {'DataIdx':<8} | {'Status':<10} | {'NPU (Data)':<25} | {'Expected':<25}")
    print("="*90)
    
    checkpoints = []
    for core in range(CORE_NUM):
        b = core * BATCH_PER_CORE
        # 检查每个 core 的数据载波头部、中部和尾部
        checkpoints.append((core, b, 0))
        checkpoints.append((core, b, NUM_DATA_CARRIERS // 2))
        checkpoints.append((core, b, NUM_DATA_CARRIERS - 1))

    passed_count = 0
    for core, b, df in checkpoints:
        if b >= BATCH_SIZE: continue
        
        npu_v = npu_val_data[b, df]
        exp_v = expected_data[b, df]
        
        diff = np.abs(npu_v - exp_v)
        status = "✅ PASS" if diff < 0.2 else "❌ FAIL"
        if diff < 0.2: passed_count += 1
        
        npu_str = f"{npu_v.real:.2f}{npu_v.imag:+.2f}j"
        exp_str = f"{exp_v.real:.2f}{exp_v.imag:+.2f}j"
        # 注意：这里的 DataIdx 是在 220 个数据载波中的相对索引
        print(f"{core:<5} | {b:<6} | {df:<8} | {status:<10} | {npu_str:<25} | {exp_str:<25}")

    print("="*90)
    print(f"Summary: {passed_count}/{len(checkpoints)} Points Passed in Data Subcarriers")

if __name__ == "__main__":
    run_scan()