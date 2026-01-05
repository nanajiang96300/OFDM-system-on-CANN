import uhd
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.interpolate import interp1d
import time



# ==================== 2. 接收主循环 (先存后算) ====================
def main_rx():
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
    
    # 单个 Chunk 的大小
    chunk_len = 256 * 298
    chunk_buffer = np.zeros((1, chunk_len), dtype=np.complex64)
    
    # === 存储队列 ===
    TARGET_FRAMES = 5
    captured_frames = []      # 存放拼接好的完整帧
    current_chunks_buffer = [] # 存放当前正在接收的切片
    
    streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.start_cont))
    
    print(f"开始高速接收... 目标: {TARGET_FRAMES} 帧")
    print("------------------------------------------------")
    
    try:
        while len(captured_frames) < TARGET_FRAMES:
            # 接收一个 Chunk
            streamer.recv(chunk_buffer, md, 0.2)
            
            if md.error_code == uhd.types.RXMetadataErrorCode.none:
                # [收到数据]
                current_chunks_buffer.append(chunk_buffer[0].copy())
                
                # 收齐 4 个切片 -> 拼成一帧
                if len(current_chunks_buffer) == 4:
                    full_frame = np.concatenate(current_chunks_buffer)
                    captured_frames.append(full_frame)
                    
                    print(f"  [接收中] 已捕获完整帧 {len(captured_frames)}/{TARGET_FRAMES}")
                    
                    # 清空切片缓存
                    current_chunks_buffer = []
                    
            elif md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                # [超时逻辑]
                # 只有当切片缓存不为空时，超时才意味着丢包
                if len(current_chunks_buffer) > 0:
                    print(f"  [警告] 帧接收中断 (Timeout)，丢弃残缺帧。")
                    current_chunks_buffer = []
            
            elif md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                print("  [严重] Buffer Overflow! 正在丢失数据...")
                current_chunks_buffer = []

    except KeyboardInterrupt:
        print("用户中断接收")
    finally:
        # === 停止 USRP ===
        print("------------------------------------------------")
        print("停止接收流...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
        


if __name__ == "__main__":
    main_rx()