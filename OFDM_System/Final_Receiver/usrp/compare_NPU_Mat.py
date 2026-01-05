import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import os

def compare_signals():
    # ==================== 1. 加载数据 ====================
    # NPU 全量数据 (1192 * 256)，取前 298 个符号对齐 MATLAB
    bin_path = "tx_out_time_usrp.bin"
    if not os.path.exists(bin_path):
        print(f"❌ 未找到 NPU 数据文件: {bin_path}")
        return
    
    npu_full = np.fromfile(bin_path, dtype=np.complex64).reshape(1192, 256)
    npu_sig = npu_full[:298, :].flatten() # 截取前 1/4

    # 加载 MATLAB 纯 IFFT 数据
    mat_path = "output.mat"
    if not os.path.exists(mat_path):
        print(f"❌ 未找到 MATLAB 数据文件: {mat_path}")
        return
    
    mat_dict = sio.loadmat(mat_path)
    # 自动识别 mat 文件中的变量名
    var_name = [k for k in mat_dict.keys() if not k.startswith('__')][0]
    mat_sig = mat_dict[var_name].flatten()

    # 长度对齐检查
    min_len = min(len(npu_sig), len(mat_sig))
    npu_sig = npu_sig[:min_len]
    mat_sig = mat_sig[:min_len]

    # ==================== 2. 参数统计与对比 ====================
    # 核心相关性 (Pearson Correlation)
    correlation = np.abs(np.corrcoef(npu_sig, mat_sig)[0, 1])
    
    # 能量与幅度统计
    def get_stats(data):
        abs_val = np.abs(data)
        return {
            "RMS": np.sqrt(np.mean(abs_val**2)),
            "Max": np.max(abs_val),
            "Mean": np.mean(abs_val),
            "PAPR (dB)": 10 * np.log10(np.max(abs_val**2) / np.mean(abs_val**2))
        }

    npu_stats = get_stats(npu_sig)
    mat_stats = get_stats(mat_sig)

    # EVM (误差矢量幅度) 计算
    error_vec = npu_sig - mat_sig
    evm = np.sqrt(np.mean(np.abs(error_vec)**2)) / np.sqrt(np.mean(np.abs(mat_sig)**2)) * 100

    # ==================== 3. 打印结果 ====================
    print(f"\n{'='*25} 时域信号对比分析 {'='*25}")
    print(f"{'指标':<15} | {'NPU (1/4)':<15} | {'MATLAB':<15} | {'误差 %':<10}")
    print("-" * 75)
    for key in ["RMS", "Max", "Mean", "PAPR (dB)"]:
        diff = abs(npu_stats[key] - mat_stats[key]) / (mat_stats[key] + 1e-12) * 100
        print(f"{key:<15} | {npu_stats[key]:<15.6f} | {mat_stats[key]:<15.6f} | {diff:<10.4f}%")
    
    print("-" * 75)
    print(f"核心相关性 (Correlation): {correlation:.8f}")
    print(f"相对误差 (EVM):           {evm:.6f}%")

    # ==================== 4. 绘图对比 ====================
    plt.figure(figsize=(15, 10))

    # 子图 1: 实部波形对比 (前 400 点)
    plt.subplot(2, 1, 1)
    pts = 400
    plt.plot(npu_sig.real[:pts], label='NPU Real', color='blue', alpha=0.8)
    plt.plot(mat_sig.real[:pts], label='MATLAB Real', color='red', linestyle='--', alpha=0.7)
    plt.title(f"时域波形实部对比 (前 {pts} 个采样点)")
    plt.legend(); plt.grid(True, alpha=0.3)

    # 子图 2: 幅度分布 (PDF) 对比
    plt.subplot(2, 1, 2)
    plt.hist(np.abs(npu_sig), bins=100, density=True, alpha=0.5, label='NPU Magnitude', color='blue')
    plt.hist(np.abs(mat_sig), bins=100, density=True, alpha=0.5, label='MATLAB Magnitude', color='red')
    plt.title("信号幅度概率分布 (PDF) 对比")
    plt.xlabel("Amplitude"); plt.ylabel("Density")
    plt.legend(); plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("signal_consistency_report.png")
    print(f"\n✅ 对比报告图已保存至 signal_consistency_report.png")
    plt.show()

if __name__ == "__main__":
    compare_signals()