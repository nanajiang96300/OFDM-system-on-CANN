import numpy as np
import scipy.io as sio

def zc_sequence(u, seq_len):
    """生成 Zadoff-Chu 序列"""
    n = np.arange(seq_len)
    return np.exp(-1j * np.pi * u * n * (n + 1) / seq_len)

def generate_tx_signal():
    # ==================== 0. 关键修复：设置随机种子 ====================
    # 设置固定的种子（例如 42），确保每次生成的 bits 序列相同
    np.random.seed(42) 
    # ================================================================

    # --- 参数设置 ---
    n_fft = 256
    n_cp = 16
    n_symbol = 298
    m = 64  # 64QAM
    
    # 子载波索引 (转换为 Python 0-based 索引)
    protect_idx = np.concatenate([
        np.arange(-128, -121), # -128 到 -122
        np.arange(-3, 4),      # -3 到 3
        np.arange(122, 128)    # 122 到 127
    ]) + 128
    
    pilot_idx = np.array([-117,-103,-89,-75,-57,-39,-25,-11,11,25,39,57,75,89,103,117]) + 128
    
    all_indices = np.arange(n_fft)
    used_indices = np.union1d(protect_idx, pilot_idx)
    data_idx = np.setdiff1d(all_indices, used_indices)
    
    n_pilot_sub = len(pilot_idx)
    n_data_sub = len(data_idx)
    
    # --- 1. 生成训练序列 ---
    # 训练序列1 [CP, A, A] (用于粗同步)
    pilot_seq_ts1 = zc_sequence(17, n_fft // 2)
    sw1_freq = np.zeros(n_fft, dtype=complex)
    sw1_freq[::2] = np.sqrt(2) * pilot_seq_ts1
    pre1 = np.fft.ifft(sw1_freq) * np.sqrt(n_fft)
    syncword1 = np.concatenate([pre1[-n_cp:], pre1])
    
    # 训练序列2 [CP, B] (用于精同步/信道估计)
    sw2_freq = zc_sequence(23, n_fft)
    pre2 = np.fft.ifft(sw2_freq) * np.sqrt(n_fft)
    syncword2 = np.concatenate([pre2[-n_cp:], pre2])
    
    # --- 2. 生成数据符号 ---
    # 生成随机比特 (由于设置了种子，这里的输出将是确定的)
    n_bits = n_symbol * n_data_sub * int(np.log2(m))
    bits = np.random.randint(0, 2, n_bits)
    
    # 64QAM 调制
    bits_reshaped = bits.reshape(-1, int(np.log2(m)))
    # 这里的逻辑对应 MATLAB 的 bi2de(x, 'left-msb')
    powers = 1 << np.arange(bits_reshaped.shape[-1] - 1, -1, -1)
    integers = np.sum(bits_reshaped * powers, axis=1)
    
    # 映射到 64QAM 星座点 (此处需确保与接收端判决逻辑完全镜像)
    def qam_mod(qam_idx, m_size):
        side = int(np.sqrt(m_size))
        x = (qam_idx % side) * 2 - (side - 1)
        y = (qam_idx // side) * 2 - (side - 1)
        return x + 1j*y

    x_mod = np.array([qam_mod(i, m) for i in integers])
    # 能量归一化
    norm_factor = np.sqrt(3 / (2 * (m - 1)))
    x_mod_normed = x_mod * norm_factor
    
    # --- 3. 映射到 OFDM 资源格 ---
    pilot_seq_data = zc_sequence(3, n_pilot_sub)
    x_ofdm_grid = np.zeros((n_fft, n_symbol), dtype=complex)
    
    # 填充数据和导频
    x_ofdm_grid[data_idx, :] = x_mod_normed.reshape(n_data_sub, n_symbol, order='F')
    x_ofdm_grid[pilot_idx, :] = np.tile(pilot_seq_data.reshape(-1, 1), (1, n_symbol))
    
    # IFFT 和 CP 添加
    x_time = np.fft.ifft(x_ofdm_grid, axis=0) * np.sqrt(n_fft)
    x_time_cp = np.concatenate([x_time[-n_cp:, :], x_time], axis=0)
    
    # 展平负载数据
    x_flatten = x_time_cp.flatten(order='F') 
    
    # --- 4. 组装最终信号 ---
    tx_signal = np.concatenate([
        np.zeros(10, dtype=complex),
        syncword1,
        syncword2,
        x_flatten,
        np.zeros(10, dtype=complex)
    ])
    
    # 同时保存 tx_signal 和原始 bits (方便接收端对比)
    sio.savemat('tx_data.mat', {
        'tx_signal': tx_signal,
        'sent_bits': bits
    })
    
    print(f"信号生成完成！已设置随机种子 42")
    print(f"总长度: {len(tx_signal)}, 比特数: {len(bits)}")
    return tx_signal

if __name__ == "__main__":
    generate_tx_signal()