import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import os

def analyze_amplitude_comparison():
    # ==================== 1. 加载数据 ====================
    bin_path = "tx_out_time.bin"
    if not os.path.exists(bin_path):
        print(f"❌ 未找到 {bin_path}")
        return
    
    npu_all = np.fromfile(bin_path, dtype=np.complex64).reshape(1192, 256)
    npu_data = npu_all[:298, :].flatten()

    mat_path = "tx_signal.mat"
    if not os.path.exists(mat_path):
        print(f"❌ 未找到 {mat_path}")
        return
    
    mat_raw = sio.loadmat(mat_path)['tx_signal'].flatten()
    
    # ==================== 2. 提取 MATLAB 有效载荷 (去 CP) ====================
    prefix_len = 10 + 272 + 272
    n_symbol = 298
    n_fft = 256
    n_cp = 16
    
    mat_payload_with_cp = mat_raw[prefix_len : prefix_len + n_symbol * (n_fft + n_cp)]
    mat_payload_reshaped = mat_payload_with_cp.reshape(n_symbol, n_fft + n_cp)
    mat_data = mat_payload_reshaped[:, n_cp:].flatten()

    # ==================== 3. 统计计算 (增加削波测试) ====================
    def get_stats(data):
        abs_data = np.abs(data)
        # 1. 幅度削波率 (|x| > 1.0)
        mag_clip_ratio = np.sum(abs_data > 1.0) / len(data) * 100
        # 2. 分量削波率 (|Re| > 1.0 或 |Im| > 1.0)
        # 硬件 DAC 通常是对实虚部分别限幅，因此这个指标更符合物理实际
        comp_clip_ratio = np.sum((np.abs(data.real) > 1.0) | (np.abs(data.imag) > 1.0)) / len(data) * 100
        
        return {
            "Max": np.max(abs_data),
            "RMS": np.sqrt(np.mean(abs_data**2)),
            "Mean": np.mean(abs_data),
            "PAPR (dB)": 10 * np.log10(np.max(abs_data**2) / np.mean(abs_data**2)),
            "Clip Ratio (%)": comp_clip_ratio # 重点关注分量削波率
        }

    npu_stats = get_stats(npu_data)
    mat_stats = get_stats(mat_data)

    print(f"\n{'='*20} 幅度与能量统计对比 {'='*20}")
    print(f"{'指标':<15} | {'Python/NPU':<15} | {'MATLAB':<15} | {'误差 %':<15}")
    print("-" * 85)
    for key in npu_stats.keys():
        diff = abs(npu_stats[key] - mat_stats[key]) / mat_stats[key] * 100 if mat_stats[key] != 0 else 0
        print(f"{key:<15} | {npu_stats[key]:<15.6f} | {mat_stats[key]:<15.6f} | {diff:<15.4f}%")

    # ==================== 4. 绘图比对 ====================
    plt.figure(figsize=(15, 10))

    # 子图 1: 时域波形对比
    plt.subplot(2, 1, 1)
    plt.plot(npu_data.real[:512], label='NPU (Real)', alpha=0.8, color='blue')
    plt.plot(mat_data.real[:512], label='MATLAB (Real)', linestyle='--', alpha=0.8, color='red')
    # 绘制削波阈值线
    plt.axhline(y=1.0, color='green', linestyle=':', label='Clip Threshold (+1.0)')
    plt.axhline(y=-1.0, color='green', linestyle=':', label='Clip Threshold (-1.0)')
    plt.title("时域波形对比 (前 512 点实部)")
    plt.xlabel("采样点")
    plt.ylabel("幅度")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图 2: 幅度概率分布 (PDF)
    plt.subplot(2, 1, 2)
    plt.hist(np.abs(npu_data), bins=100, density=True, alpha=0.5, label='NPU Amplitude', color='blue')
    plt.hist(np.abs(mat_data), bins=100, density=True, alpha=0.5, label='MATLAB Amplitude', color='red')
    # 绘制 1.0 的垂直线
    plt.axvline(x=1.0, color='green', linestyle='--', label='Clip Limit (1.0)')
    plt.title("信号幅度概率分布 (PDF)")
    plt.xlabel("幅度")
    plt.ylabel("概率密度")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("amplitude_comparison.png")
    plt.show()

if __name__ == "__main__":
    analyze_amplitude_comparison()