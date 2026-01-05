import uhd
import numpy as np
import scipy.io as sio
import time

##设置usrp参数
usrp = uhd.usrp.MultiUSRP("addr=192.168.10.2")
usrp.set_tx_gain(31.5)
usrp.set_tx_antenna("TX/RX")
usrp.set_tx_freq(2.4e9)
usrp.set_tx_rate(25e6)
#设置Stream
st_args = uhd.usrp.StreamArgs("fc32", "sc16")
streamer = usrp.get_tx_stream(st_args)
#设置元数据
md = uhd.types.TXMetadata()
md.start_of_burst = False
md.end_of_burst = False 
md.has_time_spec = False

##usrp发射
#基带数据
tx_file = sio.loadmat('tx_signal_LDPC.mat')
tx_data = np.array(tx_file['tx_signal'][0],dtype=np.complex64)
tx_data = tx_data/np.max(np.abs(tx_data))

#循环发送
try:
    while True:
        streamer.send(tx_data,md)
except KeyboardInterrupt:
    print("\n已停止发射\n")
