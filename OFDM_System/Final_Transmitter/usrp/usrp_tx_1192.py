import uhd
import numpy as np
import scipy.io as sio
import time

def zc_sequence(u, seq_len):
    n = np.arange(seq_len)
    return np.exp(-1j * np.pi * u * n * (n + 1) / seq_len)

def generate_full_frame_bursts():
    """
    生成 1192*256 的数据，并切分为 4 个带头的 Burst
    """
    print("正在生成 1192 长度的完整帧...")
    np.random.seed(42) # 固定种子

    # --- 参数设置 ---
    n_fft = 256
    n_cp = 16
    # 关键修改：总长度为 1192
    n_chunk_sym = 298
    n_chunks = 4
    n_symbol_total = n_chunk_sym * n_chunks # 1192
    m = 64
    
    # 索引配置
    protect_idx = np.concatenate([np.arange(-128, -121), np.arange(-3, 4), np.arange(122, 128)]) + 128
    pilot_idx = np.array([-117,-103,-89,-75,-57,-39,-25,-11,11,25,39,57,75,89,103,117]) + 128
    all_indices = np.arange(n_fft)
    used_indices = np.union1d(protect_idx, pilot_idx)
    data_idx = np.setdiff1d(all_indices, used_indices)
    
    n_pilot_sub = len(pilot_idx)
    n_data_sub = len(data_idx)
    
    # --- 生成 1192 符号的完整数据 ---
    n_bits = n_symbol_total * n_data_sub * int(np.log2(m))
    bits = np.random.randint(0, 2, n_bits)
    
    # QAM 调制
    bits_reshaped = bits.reshape(-1, int(np.log2(m)))
    powers = 1 << np.arange(bits_reshaped.shape[-1] - 1, -1, -1)
    integers = np.sum(bits_reshaped * powers, axis=1)
    
    def qam_mod(qam_idx, m_size):
        side = int(np.sqrt(m_size)); x = (qam_idx % side) * 2 - (side - 1); y = (qam_idx // side) * 2 - (side - 1)
        return x + 1j*y

    x_mod = np.array([qam_mod(i, m) for i in integers])
    norm_factor = np.sqrt(3 / (2 * (m - 1)))
    x_mod_normed = x_mod * norm_factor
    
    # OFDM 映射
    pilot_seq_data = zc_sequence(3, n_pilot_sub)
    x_ofdm_grid = np.zeros((n_fft, n_symbol_total), dtype=complex)
    x_ofdm_grid[data_idx, :] = x_mod_normed.reshape(n_data_sub, n_symbol_total, order='F')
    x_ofdm_grid[pilot_idx, :] = np.tile(pilot_seq_data.reshape(-1, 1), (1, n_symbol_total))
    
    # IFFT & CP
    x_time = np.fft.ifft(x_ofdm_grid, axis=0) * np.sqrt(n_fft)
    # x_time_cp: [272, 1192]
    x_time_cp = np.concatenate([x_time[-n_cp:, :], x_time], axis=0) 
    
    # --- 准备训练序列头部 ---
    pilot_seq_ts1 = zc_sequence(17, n_fft // 2)
    sw1_freq = np.zeros(n_fft, dtype=complex)
    sw1_freq[::2] = np.sqrt(2) * pilot_seq_ts1
    pre1 = np.fft.ifft(sw1_freq) * np.sqrt(n_fft)
    syncword1 = np.concatenate([pre1[-n_cp:], pre1])
    
    sw2_freq = zc_sequence(23, n_fft)
    pre2 = np.fft.ifft(sw2_freq) * np.sqrt(n_fft)
    syncword2 = np.concatenate([pre2[-n_cp:], pre2])
    
    # --- 切片并加头 ---
    bursts = []
    for i in range(n_chunks):
        # 切出第 i 块数据
        chunk_data = x_time_cp[:, i*n_chunk_sym : (i+1)*n_chunk_sym]
        chunk_flatten = chunk_data.flatten(order='F')
        
        # 组装: [Silence, SW1, SW2, Payload, Silence]
        full_burst = np.concatenate([
            np.zeros(20, dtype=complex),
            syncword1,
            syncword2,
            chunk_flatten,
            np.zeros(20, dtype=complex)
        ])
        
        # 归一化
        full_burst = full_burst / np.max(np.abs(full_burst)) * 0.8
        bursts.append(full_burst.astype(np.complex64))
        
    # 保存用于验证的完整比特
    sio.savemat('tx_data_1192.mat', {'sent_bits': bits})
    
    return bursts

def main():
    # 1. 生成数据
    bursts = generate_full_frame_bursts()
    print(f"数据生成完毕。由 {len(bursts)} 个切片组成完整帧。")

    # 2. USRP 设置
    usrp = uhd.usrp.MultiUSRP("addr=192.168.10.2")
    usrp.set_tx_gain(31.5)
    usrp.set_tx_antenna("TX/RX")
    usrp.set_tx_freq(2.4e9)
    usrp.set_tx_rate(25e6)
    
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    streamer = usrp.get_tx_stream(st_args)
    md = uhd.types.TXMetadata()
    
    print("开始发送... (每1秒发送一组 4xChunks)")
    
    try:
        while True:
            # 循环发送 4 个切片
            for i, chunk in enumerate(bursts):
                md.start_of_burst = True
                md.end_of_burst = True
                streamer.send(chunk, md)
                
                # [关键点1] 切片间的短间隔，保证接收端能分次收到
                time.sleep(0.02) 
            
            print("Frame Sent (4 chunks).")
            
            # [关键点2] 帧间长间隔
            time.sleep(1.0)
            
    except KeyboardInterrupt:
        print("停止发送")

if __name__ == "__main__":
    main()