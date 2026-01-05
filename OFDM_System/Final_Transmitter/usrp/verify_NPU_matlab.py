import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import os

def verify_tx_data_advanced():
    # ==================== 参数定义 ====================
    N_FFT = 256
    N_CP = 16
    N_SYM_MATLAB = 298  # MATLAB 生成的符号数
    
    # MATLAB 帧结构参数
    LEN_ZERO_PAD = 10
    LEN_SYNC_WORD = N_FFT + N_CP  # 272
    
    # 计算 MATLAB 有效数据的起始位置
    # 结构: [Zeros(10), Sync1(272), Sync2(272), Payload...]
    MATLAB_DATA_START_IDX = LEN_ZERO_PAD + LEN_SYNC_WORD * 2
    
    # ==================== 1. 加载数据 ====================
    py_bin_path = "tx_out_time.bin"
    mat_path = "tx_signal.mat"

    if not os.path.exists(py_bin_path) or not os.path.exists(mat_path):
        print(f"❌ 错误：找不到文件。请检查 {py_bin_path} 和 {mat_path}")
        return

    # --- 处理 Python 数据 ---
    # 假设 Python 输出是纯 IFFT 数据 (无 CP)
    # Shape: (1192, 256) -> 取前 298 个符号
    try:
        py_raw = np.fromfile(py_bin_path, dtype=np.complex64)
        py_reshaped = py_raw.reshape(-1, N_FFT) # 自动推断行数
        py_payload = py_reshaped[:N_SYM_MATLAB, :].flatten() # 取前298个符号并展平
        print(f"[Python] 加载成功: 原始形状 {py_reshaped.shape} -> 截取用于对比 {py_payload.shape}")
    except Exception as e:
        print(f"❌ Python 数据加载失败: {e}")
        return

    # --- 处理 MATLAB 数据 ---
    try:
        mat_dict = sio.loadmat(mat_path)
        var_name = [k for k in mat_dict.keys() if not k.startswith('__')][0]
        mat_full = mat_dict[var_name].flatten()
        
        # 1. 跳过同步头 (Slicing)
        # 计算有效负载的总长度 (含 CP): 298 * 272
        payload_len_with_cp = N_SYM_MATLAB * (N_FFT + N_CP)
        mat_payload_with_cp = mat_full[MATLAB_DATA_START_IDX : MATLAB_DATA_START_IDX + payload_len_with_cp]
        
        # 2. 去除 CP (剥离循环前缀)
        # 将一维流重塑为 (符号数, 符号长度) -> (298, 272)
        # 注意：MATLAB flatten 是列优先，但数据本身是按时间顺序排列的 (Sym1, Sym2...)
        # Python reshape 是行优先，正好对应 (Sym1, Sym2...)
        mat_reshaped = mat_payload_with_cp.reshape(N_SYM_MATLAB, N_FFT + N_CP)
        
        # 3. 只保留后 256 点 (去头)
        # MATLAB CP 是加在前面的，所以取 [:, 16:]
        mat_payload_no_cp = mat_reshaped[:, N_CP:] 
        
        mat_sig = mat_payload_no_cp.flatten()
        print(f"[MATLAB] 加载成功: 跳过前 {MATLAB_DATA_START_IDX} 点 -> 去除CP后形状 {mat_sig.shape}")
        
    except Exception as e:
        print(f"❌ MATLAB 数据处理失败: {e}")
        return

    # ==================== 2. 对齐与归一化 ====================
    # 再次确保长度一致
    min_len = min(len(py_payload), len(mat_sig))
    py_sig = py_payload[:min_len]
    mat_sig = mat_sig[:min_len]

    # **关键步骤**：能量归一化对齐
    # 由于浮点精度和比例因子差异，先将两者都归一化到单位能量，再计算相关性
    py_sig_norm = py_sig / np.sqrt(np.mean(np.abs(py_sig)**2))
    mat_sig_norm = mat_sig / np.sqrt(np.mean(np.abs(mat_sig)**2))

    # ==================== 3. 一致性分析 ====================
    # 1. 相关性系数
    correlation = np.abs(np.vdot(py_sig_norm, mat_sig_norm) / len(py_sig_norm))
    # 或者使用 corrcoef (实部虚部分开看，或者取模)
    corr_coef_matrix = np.corrcoef(np.abs(py_sig), np.abs(mat_sig))
    amp_correlation = corr_coef_matrix[0, 1]

    # 2. EVM 计算
    error_vec = py_sig_norm - mat_sig_norm
    evm_db = 10 * np.log10(np.mean(np.abs(error_vec)**2))

    print(f"\n{'='*30} 核心数据一致性报告 {'='*30}")
    print(f"对比样本数:         {min_len}")
    print(f"向量相关性 (Vector): {correlation:.6f} (越接近 1.0 越好)")
    print(f"幅度相关性 (Amp):    {amp_correlation:.6f}")
    print(f"EVM (归一化后):      {evm_db:.2f} dB")
    print("-" * 70)

    # ==================== 4. 可视化 ====================
    plt.figure(figsize=(12, 8))

    # 1. 前 200 个点的波形对比
    plt.subplot(3, 1, 1)
    plot_len = 200
    plt.plot(py_sig_norm.real[:plot_len], label='Python (NPU)', color='blue', linewidth=1.5)
    plt.plot(mat_sig_norm.real[:plot_len], label='MATLAB (Ref)', color='red', linestyle='--', linewidth=1.5)
    plt.title(f"Waveform Comparison (Real Part, First {plot_len} samples)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2. 相位误差分布
    plt.subplot(3, 1, 2)
    phase_diff = np.angle(py_sig) - np.angle(mat_sig)
    # 将相位差限制在 -pi 到 pi
    phase_diff = (phase_diff + np.pi) % (2 * np.pi) - np.pi
    plt.plot(phase_diff[:1000], '.', markersize=2, color='purple')
    plt.title("Phase Difference (First 1000 samples)")
    plt.ylabel("Diff (Rad)")
    plt.grid(True, alpha=0.3)
    
    # 3. 星座图 (时域采样点) - 检查幅度分布是否重合
    plt.subplot(3, 1, 3)
    plt.scatter(py_sig_norm.real[:1000], py_sig_norm.imag[:1000], s=1, label='Python', alpha=0.5, c='blue')
    plt.scatter(mat_sig_norm.real[:1000], mat_sig_norm.imag[:1000], s=1, label='MATLAB', alpha=0.5, c='red')
    plt.title("Constellation Check (Time Domain, Normed)")
    plt.legend()
    plt.axis('equal')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("tx_consistency_advanced.png")
    print("✅ 图表已保存: tx_consistency_advanced.png")
    plt.show()

if __name__ == "__main__":
    verify_tx_data_advanced()