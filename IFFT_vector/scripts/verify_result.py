import numpy as np
import os

def verify():
    BATCH = 1024
    N = 256
    print(f"Verifying IFFT results: Batch={BATCH}, N={N}")

    # 读取输入 (FP16)
    input_file = "input/fft_input_1024.bin"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
    
    input_raw = np.fromfile(input_file, dtype=np.float16)
    input_real = input_raw[0::2].reshape(BATCH, N) # Interleaved decode logic might vary based on gen_data
    # Wait, gen_data stores [Batch1_Real, Batch1_Imag, Batch2_Real...] ?
    # Let's check gen_data logic: 
    # flat_input.append(src_real[b]); flat_input.append(src_imag[b])
    # So it is Blocked per Batch.
    
    # Reconstruct Input Complex
    input_complex = np.zeros((BATCH, N), dtype=np.complex64)
    offset = 0
    for b in range(BATCH):
        # 每个 Batch 有 2*N 个 float16，前 N 个是实部，后 N 个是虚部
        # gen_data logic: flat_input.append(src_real[b]) -> N
        #                 flat_input.append(src_imag[b]) -> N
        real_part = input_raw[offset : offset+N]
        imag_part = input_raw[offset+N : offset+2*N]
        input_complex[b] = real_part + 1j * imag_part
        offset += 2 * N

    # 读取 NPU 输出 (Output.bin)
    output_file = "output/output.bin"
    if not os.path.exists(output_file):
        print(f"Error: {output_file} not found. Run simulation first.")
        return

    # NPU 输出布局也是 [Batch_Real, Batch_Imag]
    out_raw = np.fromfile(output_file, dtype=np.float16)
    npu_complex = np.zeros((BATCH, N), dtype=np.complex64)
    
    offset = 0
    for b in range(BATCH):
        real_part = out_raw[offset : offset+N]
        imag_part = out_raw[offset+N : offset+2*N]
        npu_complex[b] = real_part + 1j * imag_part
        offset += 2 * N

    # 【关键修改】使用 IFFT 计算 CPU 真值
    cpu_fft = np.fft.ifft(input_complex, axis=1)

    # 计算误差
    abs_diff = np.abs(npu_complex - cpu_fft)
    rel_diff = abs_diff / (np.abs(cpu_fft) + 1e-5)

    print("-" * 40)
    print(f"Max Absolute Error: {np.max(abs_diff):.6f}")
    print(f"Max Relative Error: {np.max(rel_diff):.6f}")
    print("-" * 40)

    # IFFT 的值通常比 FFT 小 (因为除以了256)，所以绝对误差容忍度应该更小
    # 但相对误差逻辑不变
    threshold_abs = 0.01  
    threshold_rel = 0.1   

    failures = np.where(~((abs_diff < threshold_abs) | (rel_diff < threshold_rel)))
    fail_count = len(failures[0])

    if fail_count == 0:
        print("✅ IFFT Verification PASSED!")
    else:
        print(f"❌ Verification FAILED! Found {fail_count} mismatch points.")
        idx = (failures[0][0], failures[1][0])
        print("DEBUG: First failure comparison:")
        print(f"Index: Batch={idx[0]}, Point={idx[1]}")
        print(f"NPU: {npu_complex[idx]}")
        print(f"CPU: {cpu_fft[idx]}")

if __name__ == "__main__":
    verify()
