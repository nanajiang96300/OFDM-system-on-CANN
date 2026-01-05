import numpy as np
import scipy.io as sio
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

def zc_sequence(u, seq_len):
    """生成 Zadoff-Chu 序列"""
    n = np.arange(seq_len)
    return np.exp(-1j * np.pi * u * n * (n + 1) / seq_len)

def verify_data():
    # --- 参数设置 (必须与发送端一致) ---
    n_fft = 256
    n_symbol = 298
    m = 64
    
    # 子载波索引 (0-based)
    protect_idx = np.concatenate([
        np.arange(-128, -121), np.arange(-3, 4), np.arange(122, 128)
    ]) + 128
    pilot_idx = np.array([-117,-103,-89,-75,-57,-39,-25,-11,11,25,39,57,75,89,103,117]) + 128
    
    all_indices = np.arange(n_fft)
    used_indices = np.union1d(protect_idx, pilot_idx)
    data_idx = np.setdiff1d(all_indices, used_indices)
    
    n_pilot_sub = len(pilot_idx)
    n_data_sub = len(data_idx)
    
    # 生成本地参考比特 (用于计算 BER)
    # 注意：如果发送端使用了固定种子，这里也要设置 rng 种子
    np.random.seed(42) # 假设发送端种子为 42
    n_bits = n_symbol * n_data_sub * int(np.log2(m))
    x_bit = np.random.randint(0, 2, n_bits)

    # --- 读取数据 ---
    try:
        data_mat = sio.loadmat('output.mat')
        output = data_mat['output'].flatten()
    except FileNotFoundError:
        print("错误：未找到 output.mat 文件")
        return

    # --- 1. OFDM 解调 ---
    # 注意：由于发送端是按列展平的，这里需要按列重塑 ('F' order)
    if len(output) < n_fft * n_symbol:
        print(f"警告：数据长度不足，截断处理。当前长度: {len(output)}")
        n_sym_actual = len(output) // n_fft
        output = output[:n_sym_actual * n_fft]
    else:
        n_sym_actual = n_symbol

    rx_signal_reshape = output.reshape((n_fft, n_sym_actual), order='F')
    # FFT 变换并缩放
    rx_signal_fft = np.fft.fft(rx_signal_reshape, axis=0) / np.sqrt(n_fft)

    # --- 2. 信道均衡 (LS + Linear Interpolation) ---
    pilot_seq = zc_sequence(3, n_pilot_sub)
    
    # LS 信道估计：H = Y / X
    # rx_signal_fft[pilot_idx, :] 是接收到的导频
    # 结果 rx_pilot 是导频处的信道响应的倒数 (用于直接乘)
    rx_pilot = np.tile(pilot_seq.reshape(-1, 1), (1, n_sym_actual)) / rx_signal_fft[pilot_idx, :]
    
    # 插值：从导频位置扩展到所有子载波
    # MATLAB 的 interp1(x, v, xq, 'linear', 'extrap')
    f_interp = interp1d(pilot_idx, rx_pilot, axis=0, kind='linear', fill_value="extrapolate")
    h_reci = f_interp(np.arange(n_fft))
    
    # 均衡：数据载波 * 信道响应倒数
    rx_data = rx_signal_fft[data_idx, :]
    rx_data_eq = rx_data * h_reci[data_idx, :]
    
    # 展平星座点用于解调
    rx_eq_flatten = rx_data_eq.flatten(order='F')

    # 绘制星座图
    plt.figure(figsize=(8, 8))
    plt.scatter(rx_eq_flatten.real, rx_eq_flatten.imag, s=1, alpha=0.5)
    plt.title("Equalized Constellation (64QAM)")
    plt.grid(True)
    plt.show()

    # --- 3. QAM 解调 ---
    # 归一化恢复：解调前除以能量因子
    norm_factor = np.sqrt(3 / (2 * (m - 1)))
    rx_norm = rx_eq_flatten / norm_factor
    
    # 简易硬判决解调器 (64QAM)
    def qam_demod(complex_val, m_size):
        side = int(np.sqrt(m_size))
        # 映射回整数坐标
        r = np.round((complex_val.real + (side - 1)) / 2)
        i = np.round((complex_val.imag + (side - 1)) / 2)
        r = np.clip(r, 0, side - 1)
        i = np.clip(i, 0, side - 1)
        return int(i * side + r)

    rx_demod = np.array([qam_demod(val, m) for val in rx_norm])
    
    # 整数转比特 (left-msb)
    def int_to_bits(ints, b_per_sym):
        return np.unpackbits(ints.astype(np.uint8).view(np.uint8)).reshape(-1, 8)[:, -b_per_sym:].flatten()

    # 由于 numpy unpackbits 比较特殊，这里手动转换以匹配 MATLAB de2bi
    b_per_sym = int(np.log2(m))
    rx_bit = np.array([[(val >> j) & 1 for j in range(b_per_sym-1, -1, -1)] for val in rx_demod]).flatten()

    # --- 4. 计算误码率 (BER) ---
    # 截取相同长度进行对比
    min_len = min(len(rx_bit), len(x_bit))
    ber = np.sum(rx_bit[:min_len] != x_bit[:min_len]) / min_len
    print(f"误码率为: {ber:.6f}")

if __name__ == "__main__":
    verify_data()