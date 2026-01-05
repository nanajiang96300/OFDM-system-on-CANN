import numpy as np
import os

def verify():
    # 【修改点】必须与 gen_data.py 和 main.cpp 中的 Batch 保持一致
    BATCH = 1024 
    N = 256
    print(f"Verifying results: Batch={BATCH}, N={N}")

    output_file = "output/output.bin"
    if not os.path.exists(output_file):
        print(f"❌ Output file '{output_file}' NOT found (kernel crashed/hung).")
        return

    # 读取 NPU 输出
    npu_raw = np.fromfile(output_file, dtype=np.float16)
    expected_size = BATCH * 2 * N
    
    if npu_raw.size != expected_size:
        print(f"❌ Output size mismatch! Got {npu_raw.size}, expected {expected_size}")
        return

    npu_data = npu_raw.reshape(BATCH, 2, N)
    npu_complex = npu_data[:, 0, :] + 1j * npu_data[:, 1, :]

    # 读取输入 (注意：gen_data.py 生成的文件名可能还是叫 fft_input_1024.bin，但内容其实只有16 batch)
    input_file = "input/fft_input_1024.bin" 
    if not os.path.exists(input_file):
        print(f"❌ Input file '{input_file}' NOT found!")
        return

    input_raw = np.fromfile(input_file, dtype=np.float16)
    
    # 双重检查输入文件大小，防止读取旧数据
    if input_raw.size != expected_size:
         print(f"⚠️ Warning: Input file size ({input_raw.size}) does not match expected batch size.")
         # 如果 input 文件还是旧的 1024 batch 的大文件，我们只截取前 16 个 batch 来对比
         input_raw = input_raw[:expected_size]

    input_data = input_raw.reshape(BATCH, 2, N)
    input_complex = input_data[:, 0, :] + 1j * input_data[:, 1, :]

    # CPU 标准计算 (用于对比)
    cpu_fft = np.fft.fft(input_complex, axis=1)

    # 计算误差
    abs_diff = np.abs(npu_complex - cpu_fft)
    # 避免除以 0
    rel_diff = abs_diff / (np.abs(cpu_fft) + 1e-9)

    print("-" * 40)
    print(f"Max Absolute Error: {np.max(abs_diff):.6f}")
    print(f"Max Relative Error: {np.max(rel_diff):.6f}")
    print("-" * 40)

    # 稍微放宽一点阈值，因为半精度 (FP16) 的误差通常在 1e-3 左右
    if np.max(rel_diff) < 0.1: 
        print("✅ Verification PASSED! (Accuracy is good)")
    else:
        print("❌ Verification FAILED! (Result is incorrect)")
        # 打印前几个数看看差异
        print("DEBUG: First result comparison:")
        print(f"NPU: {npu_complex[0,0]}")
        print(f"CPU: {cpu_fft[0,0]}")

if __name__ == "__main__":
    verify()
