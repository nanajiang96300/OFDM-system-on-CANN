import uhd
import numpy as np
import time
import os
import scipy.io as sio 

def zc_sequence(u, seq_len):
    # 生成标准的 ZC 序列
    n = np.arange(seq_len)
    return np.exp(-1j * np.pi * u * n * (n + 1) / seq_len)

def load_and_prepare_data(filename):
    print(f"[TX] 正在读取文件: {filename}")
    if not os.path.exists(filename):
        raise FileNotFoundError(f"未找到 {filename}")

    raw_data = np.fromfile(filename, dtype=np.complex64)
    n_symbol_total = 1192
    n_fft = 256
    
    # 1. Reshape
    try:
        data_time_no_cp = raw_data.reshape(n_symbol_total, n_fft)
    except ValueError:
        print(f"错误：文件大小 {raw_data.size} 不匹配 1192*256")
        return None
    
    # 2. 添加 CP
    n_cp = 16
    cp = data_time_no_cp[:, -n_cp:]
    data_time_with_cp = np.concatenate([cp, data_time_no_cp], axis=1) # (1192, 272)
    # 转置，变成 (272, 1192)，方便按列取数据
    x_time_cp = data_time_with_cp.T 
    
    # 3. 准备训练序列 (Preamble)
    # --- SyncWord 1 (ZC Root 17, 间隔映射) ---
    pilot_seq_ts1 = zc_sequence(17, n_fft // 2)
    sw1_freq = np.zeros(n_fft, dtype=complex)
    sw1_freq[::2] = np.sqrt(2) * pilot_seq_ts1
    pre1 = np.fft.ifft(sw1_freq) * np.sqrt(n_fft)
    syncword1 = np.concatenate([pre1[-n_cp:], pre1]) # [CP, A, A]
    
    # --- SyncWord 2 (ZC Root 23) ---
    sw2_freq = zc_sequence(23, n_fft)
    pre2 = np.fft.ifft(sw2_freq) * np.sqrt(n_fft)
    syncword2 = np.concatenate([pre2[-n_cp:], pre2]) # [CP, B]

    # --- SyncWord 3 (ZC Root 19) 【新增】 ---
    sw3_freq = zc_sequence(19, n_fft)
    pre3 = np.fft.ifft(sw3_freq) * np.sqrt(n_fft)
    syncword3 = np.concatenate([pre3[-n_cp:], pre3]) # [CP, C]

    # 4. 组装整帧数据
    n_chunk_sym = 298 # 每个子帧的符号数
    
    N_SILENCE = 10 
    silence_seq = np.zeros(N_SILENCE, dtype=np.complex64)

    print(f"[TX] 开始组装完整大帧 (Target: MATLAB Logic)...")

    # 提取四个数据块并展平 (order='F' 对应 MATLAB 的按列展开)
    data_chunk1 = x_time_cp[:, 0*n_chunk_sym : 1*n_chunk_sym].flatten(order='F')
    data_chunk2 = x_time_cp[:, 1*n_chunk_sym : 2*n_chunk_sym].flatten(order='F')
    data_chunk3 = x_time_cp[:, 2*n_chunk_sym : 3*n_chunk_sym].flatten(order='F')
    data_chunk4 = x_time_cp[:, 3*n_chunk_sym : 4*n_chunk_sym].flatten(order='F')

    # 按照 MATLAB 逻辑拼接
    tx_signal = np.concatenate([
        silence_seq, 
        syncword1, syncword2, data_chunk1,
        syncword1, syncword3, data_chunk2,
        syncword1, syncword3, data_chunk3,
        syncword1, syncword3, data_chunk4,
        silence_seq
    ])

    tx_signal = tx_signal.astype(np.complex64)

    # ==================== 导出完整帧用于对比 ====================
    export_path = 'tx_signal_py_full.mat'
    sio.savemat(export_path, {'tx_signal': tx_signal.reshape(1, -1)})
    print(f"✔ [DEBUG] 完整帧组装完成，已导出至: {export_path}")
    print(f"  -> 实际生成长度: {tx_signal.size}")

    return tx_signal

def main():
    FILE_INPUT = '../output/tx_out_time.bin' # 确保这个路径指向你的NPU输出文件
    
    # 加载并组装数据
    tx_data = load_and_prepare_data(FILE_INPUT)
    if tx_data is None: return

    print("\n[TX] 初始化 USRP...")
    try:
        usrp = uhd.usrp.MultiUSRP("addr=192.168.10.2")
        usrp.set_tx_gain(31.5) 
        usrp.set_tx_antenna("TX/RX")
        usrp.set_tx_freq(2.4e9)
        usrp.set_tx_rate(25e6)
        
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        streamer = usrp.get_tx_stream(st_args)
        md = uhd.types.TXMetadata()
        
        tx_data = tx_data / 4
        # # 归一化 (整体归一化)
        # max_val = np.max(np.abs(tx_data))
        # if max_val > 0:
            
        #     print(f"[TX] 数据已归一化，最大幅值: {max_val:.4f}")

        # ==================== 【关键修改】添加暖机全零序列 ====================
        # 在真实数据前添加一段全零，防止 USRP PA 瞬态响应或接收端 AGC 使得头部数据丢失
        # 25MSps 下，5000 点对应 200us，足够 PA 稳定
        WARMUP_LEN = 5000  
        warmup_zeros = np.zeros(WARMUP_LEN, dtype=np.complex64)
        
        # 拼接发送数据: [Zeros, Real_Data]
        data_to_send = np.concatenate([warmup_zeros, tx_data])
        
        print(f"[TX] 已添加头部全零序列 (长度 {WARMUP_LEN})")
        print(f"[TX] 开始发送循环 (单一大帧模式)...")
        # ===================================================================

        send_count = 0

        while True:
            send_count += 1
            if send_count % 10 == 1:
                print(f"--- 第 {send_count} 轮发送 ---")
            
            md.start_of_burst = True
            md.end_of_burst = True
            
            # 发送拼接后的数据 (包含头部的 0)
            num_sent = streamer.send(data_to_send, md)
            
            if send_count % 10 == 1:
                print(f"  -> 发送总长度: {len(data_to_send)} (含Warmup), 实际送入Buffer: {num_sent}")
            
            # 发送间隔 1秒
            time.sleep(1.0) 
            
    except Exception as e:
        print(f"USRP 出错: {e}")
    except KeyboardInterrupt:
        print("\n[TX] 停止发送")

if __name__ == "__main__":
    main()