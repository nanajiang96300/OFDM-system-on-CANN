import numpy as np
import time

# ==================== 参数配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
PILOT_SPACING = 16  # 每 16 个子载波一个导频
N_PILOTS = N_FFT // PILOT_SPACING  # 16 个导频

def benchmark_cpu_full_ls():
    # 1. 模拟数据准备
    # 模拟接收端导频 Yp (1192, 16)
    y_pilot = (np.random.randn(BATCH_SIZE, N_PILOTS) + 
               1j * np.random.randn(BATCH_SIZE, N_PILOTS)).astype(np.complex64)
    # 模拟发送端已知导频 Xp (1192, 16)
    x_pilot = (np.ones((BATCH_SIZE, N_PILOTS)) + 1j).astype(np.complex64) / np.sqrt(2)
    
    # 导频所在的位置索引 [0, 16, 32, ..., 240]
    pilot_indices = np.arange(0, N_FFT, PILOT_SPACING)
    # 所有的子载波索引 [0, 1, 2, ..., 255]
    all_indices = np.arange(N_FFT)

    print(f"开始测试: Batch={BATCH_SIZE}, 子载波={N_FFT}, 导频数={N_PILOTS}")
    print("-" * 50)

    # --- 开始计时 ---
    # 我们循环 100 次取平均值，排除系统波动
    iters = 100
    start_time = time.perf_counter()

    for _ in range(iters):
        # STEP 1: LS 极点估计 (点除)
        h_p = y_pilot / x_pilot
        
        # STEP 2: 线性插值 (Linear Interpolation)
        # 在 CPU 上，对于 Batch 数据，通常使用 np.interp 配合循环
        h_est_full = np.zeros((BATCH_SIZE, N_FFT), dtype=np.complex64)
        
        for i in range(BATCH_SIZE):
            # 分别对实部和虚部进行线性插值
            h_est_full[i].real = np.interp(all_indices, pilot_indices, h_p[i].real)
            h_est_full[i].imag = np.interp(all_indices, pilot_indices, h_p[i].imag)

    end_time = time.perf_counter()
    # --- 结束计时 ---

    total_avg_ms = (end_time - start_time) / iters * 1000
    
    print(f"CPU 总耗时 (LS + 线性插值): {total_avg_ms:.4f} ms")
    print(f"其中插值操作占用了绝大部分时间。")
    print("-" * 50)
    return total_avg_ms

if __name__ == "__main__":
    benchmark_cpu_full_ls()