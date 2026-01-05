import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import os

def analyze_raw_comparison():
    # ==================== 1. 加载数据 ====================
    # Python 捕获的二进制数据 (1192 * 256)
    py_path = "tx_out_time_usrp.bin"
    # MATLAB 捕获的数据 (298 * 256)
    mat_path = "output.mat"

    if not os.path.exists(py_path) or not os.path.exists(mat_path):
        print("❌ 错误：请确保脚本目录下存在 tx_out_time_usrp.bin 和 output.mat")
        return

    # 加载 Python 数据：取前 298 个符号对齐 MATLAB
    py_raw = np.fromfile(py_path, dtype=np.complex64).reshape(1192, 256)
    py_sig = py_raw[:298, :].flatten()

    # 加载 MATLAB 数据
    mat_dict = sio.loadmat(mat_path)
    # 自动识别变量名
    var_name = [k for k in mat_dict.keys() if not k.startswith('__')][0]
    mat_sig = mat_dict[var_name].flatten()

    # 长度对齐
    min_len = min(len(py_sig), len(mat_sig))
    py_sig, mat_sig = py_sig[:min_len], mat_sig[:min_len]

    # ==================== 2. 物理参数统计 ====================
    def get_stats(data):
        return {
            "RMS": np.sqrt(np.mean(np.abs(data)**2)),
            "Max": np.max(np.abs(data)),
            "Mean_Abs": np.mean(np.abs(data)),
            "DC_Offset": np.mean(data) # 检查直流分量
        }

    py_s = get_stats(py_sig)
    mat_s = get_stats(mat_sig)

    print(f"\n{'='*25} USRP 捕获原始数据对比 {'='*25}")
    print(f"{'指标':<15} | {'Python (USRP)':<18} | {'MATLAB (USRP)':<18}")
    print("-" * 65)
    for key in py_s.keys():
        print(f"{key:<15} | {py_s[key]:<18} | {mat_s[key]:<18}")

    # ==================== 3. 绘图分析 ====================
    plt.figure(figsize=(15, 12))

    # 子图 1: 时域实部波形 (检查是否对齐或波形畸变)
    plt.subplot(3, 1, 1)
    pts = 512
    plt.plot(py_sig.real[:pts], label='Python Raw (Real)', color='blue', alpha=0.7)
    plt.plot(mat_sig.real[:pts], label='MATLAB Raw (Real)', color='red', linestyle='--', alpha=0.7)
    plt.title(f"原始时域波形对比 (前 {pts} 采样点)")
    plt.legend(); plt.grid(True, alpha=0.3)

    # 子图 2: 幅度分布对比 (检查增益是否饱和/Clipping)
    plt.subplot(3, 1, 2)
    plt.hist(np.abs(py_sig), bins=100, density=True, alpha=0.5, label='Python Magnitude', color='blue')
    plt.hist(np.abs(mat_sig), bins=100, density=True, alpha=0.5, label='MATLAB Magnitude', color='red')
    plt.title("信号幅度概率分布 (PDF) - 检查增益一致性")
    plt.axvline(1.0, color='green', linestyle=':', label='DAC/ADC Limit')
    plt.legend(); plt.grid(True, alpha=0.3)

    # 子图 3: 功率随时间的变化 (检查捕获过程是否平稳)
    plt.subplot(3, 1, 3)
    py_pwr = np.abs(py_sig.reshape(-1, 256))**2
    mat_pwr = np.abs(mat_sig.reshape(-1, 256))**2
    plt.plot(np.mean(py_pwr, axis=1), label='Python Power per Symbol', color='blue')
    plt.plot(np.mean(mat_pwr, axis=1), label='MATLAB Power per Symbol', color='red', alpha=0.6)
    plt.title("符号平均功率稳定性对比")
    plt.ylabel("Average Power"); plt.legend(); plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("usrp_raw_comparison.png")
    print("\n✅ 对比图已保存至 usrp_raw_comparison.png")
    plt.show()

if __name__ == "__main__":
    analyze_raw_comparison()