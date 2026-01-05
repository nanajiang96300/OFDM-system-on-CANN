import numpy as np
import torch
import torch_npu
import acl
import os
import sys

# 引用算子
sys.path.append(os.getcwd())
from dft256_om import FFTProcessor
from ls_estimator_op import LSEstimator
from pybind import zf_equalization

# ================= 配置 =================
BATCH_SIZE = 1192
N_FFT = 256
# 必须与算子内部一致 (之前商定的 1e-3)
EPSILON = 1e-3 

# 频谱索引配置 (Hardware Order)
VISUAL_CENTER = 128
PILOT_OFFSETS = [11, 25, 39, 57, 75, 89, 103, 117]
def get_hw_indices():
    vis_pilots = sorted([VISUAL_CENTER - x for x in PILOT_OFFSETS] + [VISUAL_CENTER + x for x in PILOT_OFFSETS])
    # ifftshift
    return [(x - VISUAL_CENTER) % N_FFT for x in vis_pilots]
HW_PILOT_INDICES = get_hw_indices()

# ================= 诊断工具 =================
def analyze_single_point(name, batch_idx, freq_idx, 
                         h_r_npu, h_i_npu, y_r_npu, y_i_npu, 
                         out_r_npu, out_i_npu):
    """
    对单个点进行 NPU vs Python 手算对比
    """
    print(f"\n>>> Analyzing {name} (Batch {batch_idx}, Freq {freq_idx}) <<<")
    
    # 1. 获取 NPU 输入的原始值 (转 float32 计算以模拟 CPU 行为)
    hr = h_r_npu[batch_idx, freq_idx].item()
    hi = h_i_npu[batch_idx, freq_idx].item()
    yr = y_r_npu[batch_idx, freq_idx].item()
    yi = y_i_npu[batch_idx, freq_idx].item()
    
    print(f"  [Inputs]")
    print(f"    H = {hr:.6f} + {hi:.6f}j")
    print(f"    Y = {yr:.6f} + {yi:.6f}j")
    
    # 2. 模拟 NPU 算子内部逻辑 (Step-by-Step)
    # Step A: 分母 (|H|^2 + eps)
    mag_sq = hr**2 + hi**2
    denom = mag_sq + EPSILON
    recip = 1.0 / denom
    
    print(f"  [Math Step A: Denominator]")
    print(f"    |H|^2 = {mag_sq:.6f}")
    print(f"    Denom (|H|^2 + {EPSILON}) = {denom:.6f}")
    print(f"    Reciprocal (1/Denom)    = {recip:.6f}")
    
    # Step B: 分子 (Y * H*)
    # Real = Yr*Hr + Yi*Hi
    # Imag = Yi*Hr - Yr*Hi
    num_r = yr * hr + yi * hi
    num_i = yi * hr - yr * hi
    print(f"  [Math Step B: Numerator (Y * H*)]")
    print(f"    Num Real = {num_r:.6f}")
    print(f"    Num Imag = {num_i:.6f}")
    
    # Step C: 最终结果
    calc_r = num_r * recip
    calc_i = num_i * recip
    
    # 3. 获取 NPU 实际输出
    npu_out_r = out_r_npu[batch_idx, freq_idx].item()
    npu_out_i = out_i_npu[batch_idx, freq_idx].item()
    
    print(f"  [Comparison]")
    print(f"    Python Calc: {calc_r:.4f} + {calc_i:.4f}j")
    print(f"    NPU Output : {npu_out_r:.4f} + {npu_out_i:.4f}j")
    
    err_r = abs(calc_r - npu_out_r)
    err_i = abs(calc_i - npu_out_i)
    print(f"    Diff       : {err_r:.4f} + {err_i:.4f}j")
    
    # 宽松阈值 (FP16 vs FP32)
    if err_r > 0.1 or err_i > 0.1:
        print("    [RESULT] ❌ MISMATCH! (算子内部逻辑可能与 Python 不一致)")
    else:
        print("    [RESULT] ✅ MATCH (算子计算正确)")

# ================= 主逻辑 =================
def run_diag():
    acl.init()
    torch.npu.set_device(0)
    
    # 1. 生成数据
    print("[1] Generating Data...")
    m_real_path = "./input/LS_x2.bin"
    if not os.path.exists(m_real_path):
        print(f"[Error] {m_real_path} Not Found! Please run gen_ls_data.py first.")
        return

    m_real_np = np.fromfile(m_real_path, dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    # 模拟 FFT 输出 (随机数)
    fft_out_host = np.random.randn(BATCH_SIZE, 2, N_FFT).astype(np.float32)
    fft_npu = torch.from_numpy(fft_out_host).npu().half() # [B, 2, 256]
    
    # 2. 运行 LS
    print("[2] Running LS...")
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    
    # 准备 Pilots
    p_r = fft_out_host[:, 0, HW_PILOT_INDICES]
    p_i = fft_out_host[:, 1, HW_PILOT_INDICES]
    p_npu = torch.from_numpy(np.concatenate([p_r, p_i], axis=1)).npu().half()
    
    h_ls_out = ls_est.run(p_npu, m_npu)

    # ==============================================================
    # 【核心修复】同步等待 LS 算完！
    # 如果不加这行，下面的切片操作会读到内存中的旧数据（0）
    # ==============================================================
    torch.npu.synchronize()
    
    # 3. 准备 ZF 输入 (关键: Contiguous)
    print("[3] Preparing ZF Inputs...")
    h_real = h_ls_out[:, :256].contiguous()
    h_imag = h_ls_out[:, 256:].contiguous()
    y_real = fft_npu[:, 0, :].contiguous()
    y_imag = fft_npu[:, 1, :].contiguous()
    
    # 4. 运行 ZF
    print("[4] Running ZF...")
    out_r, out_i = zf_equalization.run_zf_equalization(h_real, h_imag, y_real, y_imag)
    
    # 同样等待 ZF 算完
    torch.npu.synchronize()
    
    # 5. 诊断分析
    print("\n[5] Starting Deep Analysis...")
    
    # 转换回 CPU 方便索引
    h_r_cpu = h_real.float().cpu()
    h_i_cpu = h_imag.float().cpu()
    y_r_cpu = y_real.float().cpu()
    y_i_cpu = y_imag.float().cpu()
    out_r_cpu = out_r.float().cpu()
    out_i_cpu = out_i.float().cpu()
    
    # case 1: 找一个 H 值比较大的正常点
    mag = h_r_cpu[0]**2 + h_i_cpu[0]**2
    # 找模值大于 0.1 的索引 (正常信道)
    valid_indices = torch.nonzero(mag > 0.1, as_tuple=True)[0]
    if len(valid_indices) > 0:
        idx = valid_indices[0].item()
        analyze_single_point("Normal Point (|H|>0.1)", 0, idx, 
                             h_r_cpu, h_i_cpu, y_r_cpu, y_i_cpu, 
                             out_r_cpu, out_i_cpu)
    
    # case 2: 找一个 H 值极小的点 (Guard Band)
    zero_indices = torch.nonzero(mag < 1e-4, as_tuple=True)[0]
    if len(zero_indices) > 0:
        idx = zero_indices[0].item()
        analyze_single_point("Weak Point (|H|~0)", 0, idx, 
                             h_r_cpu, h_i_cpu, y_r_cpu, y_i_cpu, 
                             out_r_cpu, out_i_cpu)
    
    # case 3: 找一个导频点
    analyze_single_point("Pilot Point", 0, HW_PILOT_INDICES[0], 
                         h_r_cpu, h_i_cpu, y_r_cpu, y_i_cpu, 
                         out_r_cpu, out_i_cpu)

if __name__ == "__main__":
    run_diag()