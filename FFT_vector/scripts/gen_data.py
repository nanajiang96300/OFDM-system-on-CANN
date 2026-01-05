import numpy as np
import os

def npu_fft_simulator(input_data, twiddles_map, N):
    data = input_data.copy()
    BATCH = data.shape[0]
    bits = int(np.log2(N))
    rev_idx = [int('{:0{width}b}'.format(i, width=bits)[::-1], 2) for i in range(N)]
    data = data[:, rev_idx]
    for s in range(8):
        m = 1 << (s + 1)
        half_m = 1 << s
        len_ = half_m
        current_twiddles = twiddles_map[s]
        for b in range(BATCH):
            for k in range(0, N, m):
                for i in range(len_):
                    w = current_twiddles[i]
                    u = data[b, k + i]
                    v = data[b, k + half_m + i]
                    t = v * w
                    data[b, k + half_m + i] = u - t
                    data[b, k + i]          = u + t
    return data

def gen_data():
    N = 256
    # 【修改 1】恢复为 1024 Batch
    BATCH = 1024 
    STAGES = 8
    PAD_LEN = 128 
    
    print(f"[Info] Generating FFT Data: N={N}, Batch={BATCH}")
    os.makedirs("input", exist_ok=True)

    # --- Constants ---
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

    # --- Verification ---
    # 模拟验证只取前 16 个 batch 跑一下，防止 Python 跑 1024 太慢
    print("[Self-Check] Running Python NPU Simulator (First 16 batches)...")
    sim_output = npu_fft_simulator(input_complex[:16], twiddles_map, N)
    ref_output = np.fft.fft(input_complex[:16], axis=1)
    max_diff = np.max(np.abs(sim_output - ref_output))
    print(f"[Self-Check] Simulation Max Error: {max_diff:.6f}")
    
    if max_diff > 1e-3:
        print("❌ [Fatal] Python模拟器算法有误！")
        return
    else:
        print("✅ [Pass] Python模拟器验证通过！")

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
