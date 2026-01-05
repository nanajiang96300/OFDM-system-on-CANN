import numpy as np
import torch
import time

def benchmark_zf_cpu(batch_size=1192, n_fft=256, loops=100):
    print(f"🚀 Benchmarking ZF Equalization on CPU ({batch_size}x{n_fft}, float32)")
    print(f"Iterations: {loops}")
    print("-" * 50)

    # 1. 准备随机数据 (float32)
    # y: 接收信号, h: 信道估计
    h_r = np.random.randn(batch_size, n_fft).astype(np.float32)
    h_i = np.random.randn(batch_size, n_fft).astype(np.float32)
    y_r = np.random.randn(batch_size, n_fft).astype(np.float32)
    y_i = np.random.randn(batch_size, n_fft).astype(np.float32)

    # --- 方式 A: NumPy 向量化实现 ---
    # 这是最常用的 CPU 信号处理方式
    start_np = time.perf_counter()
    for _ in range(loops):
        # 计算分母: |h|^2
        den = h_r**2 + h_i**2
        # 避免除以 0 (模拟算子鲁棒性)
        den = np.where(den < 1e-9, 1e-9, den)
        
        # 复数乘法: (y_r + j*y_i) * (h_r - j*h_i)
        x_r = (y_r * h_r + y_i * h_i) / den
        x_i = (y_i * h_r - y_r * h_i) / den
    
    end_np = time.perf_counter()
    avg_np = ((end_np - start_np) / loops) * 1000

    # --- 方式 B: PyTorch CPU 实现 ---
    # 如果你的 NPU 算子是通过 PyTorch 调用的，这个对比更有参考意义
    hr_t = torch.from_numpy(h_r)
    hi_t = torch.from_numpy(h_i)
    yr_t = torch.from_numpy(y_r)
    yi_t = torch.from_numpy(y_i)

    start_pt = time.perf_counter()
    with torch.no_grad():
        for _ in range(loops):
            den_t = hr_t**2 + hi_t**2
            # torch.clamp 类似于 np.where
            den_t = torch.clamp(den_t, min=1e-9)
            xr_t = (yr_t * hr_t + yi_t * hi_t) / den_t
            xi_t = (yi_t * hr_t - yr_t * hi_t) / den_t

    end_pt = time.perf_counter()
    avg_pt = ((end_pt - start_pt) / loops) * 1000

    # 3. 打印报告
    print(f"{'Method':<20} | {'Avg Time (ms)':<15}")
    print("-" * 50)
    print(f"{'NumPy (Vectorized)':<20} | {avg_np:10.4f} ms")
    print(f"{'PyTorch (CPU)':<20} | {avg_pt:10.4f} ms")
    print("-" * 50)
    
    return avg_np

if __name__ == "__main__":
    benchmark_zf_cpu()