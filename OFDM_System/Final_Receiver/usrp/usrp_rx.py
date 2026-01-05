import uhd
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

frame_length = 220 * 298
buffer_length = 220

rx_data = np.zeros(frame_length,dtype=np.complex64)

# 设置usrp参数
usrp = uhd.usrp.MultiUSRP("addr=192.168.10.3")
usrp.set_rx_gain(37.5)
usrp.set_rx_antenna("RX2")
usrp.set_rx_freq(2.4e9)
usrp.set_rx_rate(25e6)
# 设置stream
st_args = uhd.usrp.StreamArgs("fc32", "sc16")
st_args.channels = [0]
md = uhd.types.RXMetadata()
streamer = usrp.get_rx_stream(st_args)
rx_buffer = np.zeros((1, buffer_length), dtype=np.complex64)
# 启动 Stream
stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
stream_cmd.stream_now = True
streamer.issue_stream_cmd(stream_cmd)

try:
    for i in range(5):
        for n in range(frame_length//buffer_length):
            # 阻塞接收，直到接收到数据或超时，往后运行
            # 超时时间根据发射机速率设置，大于两次发射的间隔即可
            streamer.recv(rx_buffer, md, 0.1)          
            rx_data[n*buffer_length:(n+1)*buffer_length] = rx_buffer[0]
        sio.savemat('output.mat',{'output':rx_data}) 
        plt.plot(np.real(rx_data))
        plt.show()
        print("1frame OK")

except KeyboardInterrupt:
    stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    streamer.issue_stream_cmd(stream_cmd)
    print("\n已停止接收流\n")
