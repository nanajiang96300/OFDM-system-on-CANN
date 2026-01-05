import uhd
import numpy as np
import scipy.io as sio
import time

def generate_tx_chunks():
    """生成 4 个切片数据，不包含任何额外 ID"""
    # ... (前面的生成逻辑与你原始代码一致，为了简洁省略生成过程) ...
    # 假设你已经生成好了 full_signal (1192*256 对应的时域数据)
    # 这里直接加载或生成示例数据
    
    # 临时模拟数据生成 (请替换为你真实的 generate_tx_signal 函数)
    # 假设数据已经是去除了 FPGA 训练序列的纯净 Payload，或者包含 FPGA 需要的头
    # 这里按照你之前的逻辑，生成包含 4 个 Chunk 的大数组
    
    # 假设 total_len = 4 * chunk_len
    # 这里的 chunk_len 取决于是否包含 CP，以及 FPGA 是否需要头
    # 既然你说 FPGA 处理头，那我们发给 USRP 的可能是带头的，但为了严格匹配
    # 我们假设这里生成的是最终要送入 USRP 的流
    
    # 为了演示，生成随机复数
    import os
    if os.path.exists('tx_signal.mat'):
        tx_file = sio.loadmat('tx_signal.mat')
        full_signal = tx_file['tx_signal'][0]
    else:
        # 兜底生成
        full_signal = np.random.randn(100000) + 1j * np.random.randn(100000)
        
    return full_signal

def main():
    tx_data = generate_tx_chunks()
    
    # 将大数组切分成 4 份
    n_chunks = 4
    chunk_len = len(tx_data) // n_chunks
    chunks = [tx_data[i*chunk_len : (i+1)*chunk_len] for i in range(n_chunks)]
    
    print(f"数据准备完毕，单帧总长: {len(tx_data)}，切片大小: {chunk_len}")

    # --- USRP 设置 ---
    usrp = uhd.usrp.MultiUSRP("addr=192.168.10.2")
    usrp.set_tx_gain(31.5)
    usrp.set_tx_freq(2.4e9)
    usrp.set_tx_rate(25e6)
    
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    streamer = usrp.get_tx_stream(st_args)
    md = uhd.types.TXMetadata()
    
    # 关键设置：告诉 USRP 这是一个 Burst，希望它们紧密发送
    md.start_of_burst = True
    md.end_of_burst = False
    
    try:
        while True:
            # === 1. 快速连发 4 个 Chunk ===
            for i, chunk in enumerate(chunks):
                # 最后一个包标记 Burst 结束
                if i == n_chunks - 1:
                    md.end_of_burst = True
                else:
                    md.end_of_burst = False
                
                # 发送 (send 会阻塞直到数据推入 Buffer)
                streamer.send(chunk, md)
                
                # 重置 start，只有第一个包是 start
                md.start_of_burst = False 
            
            # 恢复标记以备下一轮
            md.start_of_burst = True
            md.end_of_burst = False

            print("已发送一帧 (4 Chunks)")

            # === 2. 严格等待 1 秒 ===
            # 这 1 秒的静默是接收端同步的唯一依据
            time.sleep(1.0) 

    except KeyboardInterrupt:
        print("\n已停止发射")

if __name__ == "__main__":
    main()