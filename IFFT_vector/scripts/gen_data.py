import numpy as np
import os

# ==========================================
# 1. Python 实现的 NPU IFFT 逻辑模拟器
# ==========================================
def npu_ifft_simulator(input_data, twiddles_map, N):
    """
    模拟 C++ IFFT Kernel 的计算过程
    逻辑: T = V * conj(W), 最后 result / N
    """
    data = input_data.copy()
    BATCH = data.shape[0]
    
    # 模拟 Bit Reversal
    bits = int(np.log2(N))
    rev_idx = [int('{:0{width}b}'.format(i, width=bits)[::-1], 2) for i in range(N)]
    data = data[:, rev_idx]

    # 模拟 Kernel 中的 IfftBatchOptimized
    for s in range(8):
        m = 1 << (s + 1)
        half_m = 1 << s
        len_ = half_m
        
        current_twiddles = twiddles_map[s] 

        for b in range(BATCH):
            for k in range(0, N, m):
                for i in range(len_):
                    w = current_twiddles[i] # 原始旋转因子
                    
                    u = data[b, k + i]
                    v = data[b, k + half_m + i]
                    
                    # 【IFFT 核心修改 1】 T = V * conj(W)
                    t = v * np.conj(w)
                    
                    # Update
                    data[b, k + half_m + i] = u - t
                    data[b, k + i]          = u + t
    
    # 【IFFT 核心修改 2】 归一化 / N
    data = data / N
    return data

# ==========================================
# 2. 数据生成主流程
# ==========================================
def gen_data():
    N = 256
    BATCH = 1024 # 保持 1024
    STAGES = 8
    PAD_LEN = 128 
    
    print(f"[Info] Generating IFFT Data: N={N}, Batch={BATCH}")
    os.makedirs("input", exist_ok=True)

    # --- Constants (保持 FFT 的旋转因子，Kernel 里自己会取共轭) ---
    twiddles_map = np.zeros((STAGES, PAD_LEN), dtype=np.complex64)
    for s in range(STAGES):
        m = 1 << (s + 1)
        k_indices = np.arange(m // 2)
        w_vals = np.exp(-2j * np.pi * k_indices / m)
        twiddles_map[s, :len(w_vals)] = w_vals

    # --- Input ---
    src_real = np.random.uniform(-0.1, 0.1, (BATCH, N)).astype(np.float32)
    src_imag = np.random.uniform(-0.1, 0.1, (BATCH, N)).astype(np.float32)
    input_complex = src_real + 1j * src_imag

    # --- Verification (Self-Check using IFFT) ---
    print("[Self-Check] Running Python IFFT Simulator (First 16 batches)...")
    # 使用 IFFT 模拟器
    sim_output = npu_ifft_simulator(input_complex[:16], twiddles_map, N)
    # 使用 numpy 的 ifft 做对比
    ref_output = np.fft.ifft(input_complex[:16], axis=1)
    
    max_diff = np.max(np.abs(sim_output - ref_output))
    print(f"[Self-Check] Simulation Max Error: {max_diff:.6f}")
    
    if max_diff > 1e-3:
        print("❌ [Fatal] Python IFFT 模拟器算法有误！")
        return
    else:
        print("✅ [Pass] Python IFFT 模拟器验证通过！")

    # --- Write Files ---
    print("[Info] Writing binary files...")
    flat_input = []
    for b in range(BATCH):
        flat_input.append(src_real[b]) 
        flat_input.append(src_imag[b]) 
    
    input_bin = np.concatenate(flat_input).astype(np.float16)
    input_bin.tofile("input/fft_input_1024.bin")

    flat_tw_real = twiddles_map.real.flatten().astype(np.float16)
    flat_tw_imag = twiddles_map.imag.flatten().astype(np.float16)
    
    with open("input/fft_constants.bin", "wb") as f:
        f.write(flat_tw_real.tobytes()) 
        f.write(flat_tw_imag.tobytes()) 

    print(f"[Done] Files generated for Batch={BATCH}.")

if __name__ == "__main__":
    gen_data()
