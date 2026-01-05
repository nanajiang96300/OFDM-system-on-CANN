import numpy as np
import matplotlib.pyplot as plt
import os

def analyze_bin_file():
    FILENAME = 'tx_out_time.bin'
    
    if not os.path.exists(FILENAME):
        print(f"[Error] 未找到文件: {FILENAME}")
        return

    # 1. 读取数据
    # 默认按 Interleaved (实, 虚, 实, 虚...) 读取
    try:
        data = np.fromfile(FILENAME, dtype=np.complex64)
    except Exception as e:
        print(f"[Error] 读取失败: {e}")
        return

    print(f"文件名: {FILENAME}")
    print(f"数据点数: {len(data)}")
    print("-" * 40)

    # 2. 基础统计
    real_part = data.real
    imag_part = data.imag
    amplitude = np.abs(data)
    
    max_val = np.max(amplitude)
    min_val = np.min(amplitude)
    mean_val = np.mean(amplitude)
    
    # 检查无效值
    has_nan = np.isnan(data).any()
    has_inf = np.isinf(data).any()
    
    print(f"数据健康检查:")
    print(f"  包含 NaN: {'[危险] 是' if has_nan else '否'}")
    print(f"  包含 Inf: {'[危险] 是' if has_inf else '否'}")
    print("-" * 40)
    
    print(f"幅度统计 (Amplitude):")
    print(f"  最大值 (Max): {max_val:.6f}")
    print(f"  最小值 (Min): {min_val:.6f}")
    print(f"  平均值 (Mean): {mean_val:.6f}")
    print(f"  PAPR (峰均比): {10 * np.log10(max_val**2 / (mean_val**2 + 1e-10)):.2f} dB")
    print("-" * 40)
    
    print(f"数值范围 (Raw Value Range):")
    print(f"  实部: [{np.min(real_part):.4f}, {np.max(real_part):.4f}]")
    print(f"  虚部: [{np.min(imag_part):.4f}, {np.max(imag_part):.4f}]")
    
    # 3. 诊断建议
    print("-" * 40)
    print("诊断结论:")
    if max_val == 0:
        print("🔴 [错误] 数据全为 0，NPU 输出无效！")
    elif max_val > 100:
        print("🟠 [警告] 幅度非常大 (>100)。虽然 Python 发射脚本会做归一化，")
        print("   但这可能意味着 NPU 端没有做 IFFT 后的缩放 (1/sqrt(N))。")
        print("   如果数值过大溢出了 float16/32 的精度，会引入误差。")
    elif max_val < 1e-5:
        print("🟠 [警告] 幅度非常小 (<1e-5)。可能由于精度问题变成纯噪声。")
    else:
        print("🟢 [正常] 幅度在合理范围内。")

    # 4. 绘图分析
    plt.figure(figsize=(12, 8))
    
    # 时域波形 (前 1000 点)
    plt.subplot(2, 2, 1)
    limit = min(1000, len(data))
    plt.plot(real_part[:limit], label='Real')
    plt.plot(imag_part[:limit], label='Imag', alpha=0.7)
    plt.title(f"Time Domain (First {limit} samples)")
    plt.legend()
    plt.grid(True)
    
    # 幅度直方图
    plt.subplot(2, 2, 2)
    plt.hist(amplitude, bins=50, color='purple', alpha=0.7)
    plt.title("Amplitude Histogram")
    plt.grid(True)
    
    # 星座图/散点图 (检查是否有规律)
    plt.subplot(2, 2, 3)
    # 取中间一段数据，避免头部可能有的瞬态
    start = len(data) // 2
    subset = data[start : start+2000] if len(data) > 2000 else data
    plt.scatter(subset.real, subset.imag, s=1, alpha=0.5)
    plt.title("Scatter Plot (Complex Plane)")
    plt.axis('equal')
    plt.grid(True)
    
    # 频谱图 (检查是否有空洞或直流)
    plt.subplot(2, 2, 4)
    if len(data) > 0:
        # 简单的 PSD
        plt.psd(data[:4096], NFFT=256, Fs=1.0)
        plt.title("Power Spectral Density")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    analyze_bin_file()