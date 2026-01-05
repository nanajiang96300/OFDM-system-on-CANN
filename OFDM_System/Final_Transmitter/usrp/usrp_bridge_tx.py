import uhd
import numpy as np
import time
import os
import scipy.io as sio # 确保引入了 scipy.io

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
    x_time_cp = data_time_with_cp.T # (272, 1192)
    
    # 3. 准备训练序列 (Preamble)
    pilot_seq_ts1 = zc_sequence(17, n_fft // 2)
    sw1_freq = np.zeros(n_fft, dtype=complex)
    sw1_freq[::2] = np.sqrt(2) * pilot_seq_ts1
    
    # IFFT 并加 CP
    pre1 = np.fft.ifft(sw1_freq) * np.sqrt(n_fft)
    syncword1 = np.concatenate([pre1[-n_cp:], pre1])
    
    sw2_freq = zc_sequence(23, n_fft)
    pre2 = np.fft.ifft(sw2_freq) * np.sqrt(n_fft)
    syncword2 = np.concatenate([pre2[-n_cp:], pre2])

    # 4. 切片并组装
    n_chunk_sym = 298
    n_chunks = 4
    bursts = []
    
    N_SILENCE = 10 
    silence_seq = np.zeros(N_SILENCE, dtype=np.complex64)

    print(f"[TX] 开始切片组装 (Total Chunks: {n_chunks})...")

    for i in range(n_chunks):
        chunk_data = x_time_cp[:, i*n_chunk_sym : (i+1)*n_chunk_sym]
        # order='F' 对应 MATLAB 的 (:) 操作 (按列展开)
        chunk_flatten = chunk_data.flatten(order='F')
        
        full_burst = np.concatenate([
            silence_seq,   # 10 个零
            syncword1,
            syncword2,
            chunk_flatten,
            silence_seq    # 10 个零
        ])
        
        # ==================== 【新增代码】导出第一个切片 ====================
        if i == 0:
            export_path = 'tx_signal_py_chunk0.mat'
            # 将 1D 数组 reshape 为 (1, N) 以匹配 MATLAB 的行向量格式
            # 变量名设为 'tx_signal'，方便在 MATLAB 中直接 load 和对比
            sio.savemat(export_path, {'tx_signal': full_burst.reshape(1, -1)})
            print(f"✔ [DEBUG] 第一个切片组装完成，已导出至: {export_path}")
            print(f"  -> 导出数据长度: {len(full_burst)}")
        # ==================================================================

        bursts.append(full_burst.astype(np.complex64))
        
    return bursts

def main():
    FILE_INPUT = '../output/tx_out_time.bin'
    
    # 调用处理函数（导出会在内部发生）
    bursts = load_and_prepare_data(FILE_INPUT)
    if bursts is None: return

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
        
        print(f"\n[TX] 开始发送循环...")
        send_count = 0

        # 注意：这里的归一化是在导出之后进行的，
        # 所以导出的 mat 文件是未归一化的原始组装数据，应该和 MATLAB 结果完全一致。
        for i, chunk in enumerate(bursts):
            max_val = np.max(np.abs(chunk))
            if max_val > 0:
                bursts[i] = chunk / max_val # 更新 bursts 列表中的数据用于发送

        while True:
            send_count += 1
            print(f"--- 第 {send_count} 轮发送 ---")
            for i, chunk in enumerate(bursts):
                md.start_of_burst = True
                md.end_of_burst = True
                
                num_sent = streamer.send(chunk, md)
                
                print(f"  [Chunk {i}] 发送长度: {len(chunk)}, 实际送入Buffer: {num_sent}")
                
                time.sleep(0.02)
            
            print(f"轮次 {send_count} 完成，等待1秒...\n")
            time.sleep(1.0)
            
    except Exception as e:
        print(f"USRP 出错: {e}")
    except KeyboardInterrupt:
        print("\n[TX] 停止发送")

if __name__ == "__main__":
    main()