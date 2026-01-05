import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load_complex_bin(filename):
    if not os.path.exists(filename):
        print(f"[Error] 缺失文件: {filename}")
        return None
    return np.fromfile(filename, dtype=np.complex64)

def main():
    FILE_NPU = 'tx_out_time.bin'
    FILE_USRP = 'tx_out_time_usrp.bin'
    
    npu_data = load_complex_bin(FILE_NPU)
    usrp_data = load_complex_bin(FILE_USRP)
    
    if npu_data is None or usrp_data is None: return

    # 归一化以便观察
    npu_data = npu_data / (np.max(np.abs(npu_data)) + 1e-10)
    usrp_data = usrp_data / (np.max(np.abs(usrp_data)) + 1e-10)

    plt.figure(figsize=(15, 12))
    
    # --- 子图 1: 幅度包络对比 ---
    plt.subplot(3, 1, 1)
    plt.plot(np.abs(npu_data[:1000]), label='NPU Source (Original)', color='blue', alpha=0.7)
    plt.plot(np.abs(usrp_data[:1000]), label='USRP Captured (After Air)', color='red', alpha=0.6, linestyle='--')
    plt.title("Amplitude Envelope Comparison (First 1000 Samples)")
    plt.legend(); plt.grid(True)

    # --- 子图 2: 实部波形细节 (寻找相位偏移或反转) ---
    plt.subplot(3, 1, 2)
    plt.plot(npu_data[:200].real, label='NPU Real', color='blue')
    plt.plot(usrp_data[:200].real, label='USRP Real', color='red', linestyle='--')
    plt.title("Real Part Detailed Waveform (First 200 Samples)")
    plt.legend(); plt.grid(True)

    # --- 子图 3: 星座图对比 (查看信道质量) ---
    plt.subplot(3, 2, 5)
    plt.scatter(npu_data[1000:3000].real, npu_data[1000:3000].imag, s=1, alpha=0.5)
    plt.title("NPU Source Scatter Plot")
    plt.axis('equal'); plt.grid(True)

    plt.subplot(3, 2, 6)
    plt.scatter(usrp_data[1000:3000].real, usrp_data[1000:3000].imag, s=1, alpha=0.5)
    plt.title("USRP Captured Scatter Plot")
    plt.axis('equal'); plt.grid(True)

    plt.tight_layout()
    plt.savefig('three_way_comparison.png')
    print("\n[完成] 对比图已保存至: three_way_comparison.png")

    # 打印统计量
    print("-" * 40)
    print(f"NPU 平均幅度: {np.mean(np.abs(npu_data)):.6f}")
    print(f"USRP 平均幅度: {np.mean(np.abs(usrp_data)):.6f}")
    # 检查互相关得分
    corr = np.abs(np.vdot(npu_data[:1000], usrp_data[:1000])) / (np.linalg.norm(npu_data[:1000]) * np.linalg.norm(usrp_data[:1000]))
    print(f"时域直接互相关系数: {corr:.4f} (若 < 0.1 说明未对齐或反转)")

if __name__ == "__main__":
    main()