import uhd
import numpy as np
import scipy.io as sio
import time
import matplotlib.pyplot as plt

def recv_full_chunk(streamer, metadata, chunk_len, timeout):
    """
    核心函数：循环接收直到填满一个完整的 Chunk (子帧)
    """
    # 接收缓冲区 (大桶)
    chunk_buffer = np.zeros(chunk_len, dtype=np.complex64)
    
    # 临时缓冲区 (小勺子)，大小建议与 MTU 适配，这里用 2048
    recv_buffer = np.zeros(2048, dtype=np.complex64)
    
    samps_collected = 0
    start_time = time.time()
    
    while samps_collected < chunk_len:
        # 1. 计算还需要多少点
        remaining = chunk_len - samps_collected
        
        # 2. 计算这一次允许接收的最大点数
        # 不能超过 recv_buffer 的物理上限，也不能超过还需要接收的剩余量
        n_request = min(len(recv_buffer), remaining)
        
        # 3. 【关键修复】: 必须传入 recv_buffer 的切片！
        # 这样 USRP 看到 buffer 长度只有 n_request，就不会多发数据
        buffer_view = recv_buffer[:n_request]
        
        n_recv = streamer.recv(buffer_view, metadata, timeout)
        
        # 错误检查
        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            if metadata.error_code == uhd.types.RXMetadataErrorCode.timeout:
                return None
            print(f"Error Code: {metadata.error_code}")
            return None
        
        # 搬运数据
        if n_recv > 0:
            # 现在 buffer_view[:n_recv] 的长度一定 <= remaining，不会报错了
            chunk_buffer[samps_collected : samps_collected + n_recv] = buffer_view[:n_recv]
            samps_collected += n_recv
            
        # 强制超时保护
        if (time.time() - start_time) > (timeout + 0.1):
            return None
            
    return chunk_buffer

def main_rx_fixed():
    # === 参数设置 ===
    N_FFT = 220
    N_SYM = 298
    CHUNK_LEN = N_FFT * N_SYM  # 76288 采样点
    TARGET_FRAMES = 5          # 目标接收 5 个大帧
    SAVE_INDEX = 2             # 保存第 3 个 (索引2)
    
    print("初始化 USRP (Rx)...")
    usrp = uhd.usrp.MultiUSRP("addr=192.168.10.3")
    usrp.set_rx_gain(37.5)
    usrp.set_rx_antenna("RX2")
    usrp.set_rx_freq(2.4e9)
    usrp.set_rx_rate(25e6)
    
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = [0]
    md = uhd.types.RXMetadata()
    streamer = usrp.get_rx_stream(st_args)
    
    # 启动流
    stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    stream_cmd.stream_now = True
    streamer.issue_stream_cmd(stream_cmd)
    
    captured_frames = []      # 存放完整大帧
    current_subframes = []    # 存放当前正在组装的 4 个子帧
    
    print(f"开始接收... 目标: {TARGET_FRAMES} 个大帧")
    print("-" * 50)
    
    try:
        while len(captured_frames) < TARGET_FRAMES:
            # === 超时策略 ===
            # 如果 current_subframes 为空，说明在等新的一组，给长超时 (1.5s)
            # 如果不为空，说明在接收组内的连续子帧，给短超时 (0.2s)
            is_first_subframe = (len(current_subframes) == 0)
            timeout = 1.5 if is_first_subframe else 0.5
            
            # === 调用填桶函数 ===
            chunk_data = recv_full_chunk(streamer, md, CHUNK_LEN, timeout)
            
            if chunk_data is not None:
                # 成功收到一个完整的子帧
                current_subframes.append(chunk_data)
                # print(f"  -> Got subframe {len(current_subframes)}/4")
                
                # 检查是否凑齐 4 个
                if len(current_subframes) == 4:
                    full_frame = np.concatenate(current_subframes) # 拼接
                    captured_frames.append(full_frame)
                    
                    print(f"✅ 已捕获完整大帧 {len(captured_frames)} / {TARGET_FRAMES}")
                    
                    # 每次收完一组，清空子帧缓存，准备下一组
                    current_subframes = [] 
            
            else:
                # === 超时/丢包处理 ===
                if len(current_subframes) > 0:
                    print(f"⚠️  组帧中断 (已收 {len(current_subframes)}/4 子帧)，发生超时或错位，丢弃当前组，重置...")
                    current_subframes = [] # 丢弃残缺数据，防止错位
                # 如果是第一帧超时，说明发射机还没发数据，静默等待即可，不用打印警告

    except KeyboardInterrupt:
        print("\n用户停止接收")
    finally:
        # 停止流
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))

    # === 保存逻辑 ===
    if len(captured_frames) > SAVE_INDEX:
        save_data = captured_frames[SAVE_INDEX]
        
        # 1. 保存为二进制 (与发射机输入格式一致)
        bin_filename = "tx_out_time_usrp.bin"
        save_data.tofile(bin_filename)
        
        # 2. 保存为 MAT
        mat_filename = "tx_out_time_usrp.mat"
        sio.savemat(mat_filename, {'rx_data': save_data})
        
        print(f"\n[保存完成]")
        print(f"Target Frame (Index {SAVE_INDEX}) saved to {bin_filename} & {mat_filename}")
        
        # 简单绘图验证
        plt.figure(figsize=(12, 4))
        plt.plot(save_data.real[:1000], label="Real Part")
        plt.plot(save_data.imag[:1000], label="Imag Part", alpha=0.7)
        plt.title(f"Captured Frame {SAVE_INDEX} (First 1000 samples)")
        plt.legend()
        plt.show()
    else:
        print("未接收到足够的数据进行保存。")

if __name__ == "__main__":
    main_rx_fixed()