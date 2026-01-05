import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import uhd
import ctypes
import io
import threading
import subprocess
import cv2

# 引用算子模块
sys.path.append(os.getcwd())
try:
    # 移除 ldpc_encode_custom
    from pybind import qam64_mod_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
M, K, N = 256, 256, 512
BATCH_SIZE = 1192
N_FFT = 256
NUM_DATA_CARRIERS = 220

# 修改：直接对应 QAM64 (6bit) * 数据子载波 * 符号数
# 1192 * 220 * 6 = 1,573,440 bits
OFDM_CAPACITY_BITS = 1573440 

# USRP 配置
USRP_ADDR = "addr=192.168.10.2"
TX_GAIN   = 0
TX_FREQ   = 2.45e9
TX_RATE   = 10e6  
WARMUP_ZEROS_LEN = 5000

# ==================== 摄像头管道 ====================
class CameraPipeline:
    def __init__(self):
        # 使用 ffmpeg 采集并压缩为 mjpeg 流
        # 注意：为了适配更大的数据量，可能需要调整 -q:v 参数或分辨率来保证画质/大小平衡
        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', '640x480', '-r', '12',  # 帧率 12 FPS
            '-i', '-', '-c:v', 'mjpeg', '-q:v', '5', '-f', 'mjpeg', '-' # q:v 调小一点以利用更大带宽
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.buffer = io.BytesIO()
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            data = self.proc.stdout.read(4096)
            if not data: break
            with self.lock: 
                self.buffer.seek(0, 2) 
                self.buffer.write(data)

    def get_packet(self, size): 
        with self.lock:
            current_len = self.buffer.tell()
            self.buffer.seek(0)
            
            if current_len >= size:
                # 数据充足，取一段
                data = self.buffer.read(size)
                # 将剩余的数据移到前面
                remaining = self.buffer.read()
                self.buffer.seek(0)
                self.buffer.truncate()
                self.buffer.write(remaining)
            else:
                # 数据不足，全部取出并补零
                data = self.buffer.read()
                padding_size = size - len(data)
                data += b'\x00' * padding_size
                # print(f"padding_size {padding_size} | data_size: {size-padding_size}byte ")
                
                # 清空 buffer
                self.buffer.seek(0)
                self.buffer.truncate()
            
            self.buffer.seek(0, 2)
            return data

    def write(self, frame):
        if self.proc.poll() is None:
            self.proc.stdin.write(frame)

# ==================== ACL 处理器 ====================
class FFTProcessor:
    def __init__(self, model_path, batch_size=BATCH_SIZE): # 确保 batch_size 对应 1192
        self.model_path = model_path
        self.batch_size = batch_size
        self.model_id = None
        self.io_res = None
        self.ACL_MEM_MALLOC_NORMAL_ONLY = 0
        self.ACL_MEMCPY_HOST_TO_DEVICE = 0
        self.ACL_MEMCPY_DEVICE_TO_HOST = 1
        self._init_resource()

    def _check_ret(self, msg, ret):
        if ret != 0: raise RuntimeError(f"{msg} failed ret={ret}")

    def _init_resource(self):
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        self._check_ret("load_model", ret)
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        self._check_ret("get_desc", ret)

        input_shape = (self.batch_size, 2, 256)
        input_size = int(np.prod(input_shape) * 4) 
        input_dev, ret = acl.rt.malloc(input_size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
        input_buf = acl.create_data_buffer(input_dev, input_size)
        input_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(input_ds, input_buf)

        output_ds = acl.mdl.create_dataset()
        out_num = acl.mdl.get_num_outputs(self.model_desc)
        out_devs, out_sizes = [], []
        for i in range(out_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            dev, _ = acl.rt.malloc(size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
            buf = acl.create_data_buffer(dev, size)
            acl.mdl.add_dataset_buffer(output_ds, buf)
            out_devs.append(dev); out_sizes.append(size)

        self.io_res = {
            "input_dev": input_dev, "input_size": input_size, 
            "input_ds": input_ds, "output_ds": output_ds,
            "out_dev": out_devs, "out_sizes": out_sizes,
            "input_shape": input_shape
        }

    def forward(self, host_x):
        input_ptr = acl.util.bytes_to_ptr(host_x.tobytes())
        acl.rt.memcpy(self.io_res["input_dev"], self.io_res["input_size"], 
                      input_ptr, self.io_res["input_size"], self.ACL_MEMCPY_HOST_TO_DEVICE)
        ret = acl.mdl.execute(self.model_id, self.io_res["input_ds"], self.io_res["output_ds"])
        self._check_ret("execute", ret)
        out_size = self.io_res["out_sizes"][0]
        host_out_buf = ctypes.create_string_buffer(out_size)
        host_out_ptr = ctypes.addressof(host_out_buf)
        acl.rt.memcpy(host_out_ptr, out_size, self.io_res["out_dev"][0], 
                      out_size, self.ACL_MEMCPY_DEVICE_TO_HOST)
        out_data = np.frombuffer(acl.util.ptr_to_bytes(host_out_ptr, out_size), dtype=np.float32)
        return out_data.reshape(self.io_res["input_shape"])

    def release(self):
        acl.rt.free(self.io_res["input_dev"])
        for dev in self.io_res["out_dev"]: acl.rt.free(dev)
        acl.mdl.unload(self.model_id)

# ==================== 映射处理类 ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        pilot_offsets = [-120, -104, -88, -72, -56, -40, -24, -8, 8, 24, 40, 56, 72, 88, 104, 120]
        self.pilot_indices = np.array([128 + x for x in pilot_offsets], dtype=np.int32)
        guard_indices = set(range(0, 8)) | set(range(126, 131)) | set(range(249, 256))
        excluded = set(self.pilot_indices) | guard_indices
        self.data_indices_single = np.array([i for i in range(N_FFT) if i not in excluded], dtype=np.int32)
        
        self.frame_buffer = np.zeros((batch_size, N_FFT), dtype=np.complex64)
        pilot_values = np.tile([-1, 1], 8).astype(np.complex64)
        self.frame_buffer[:, self.pilot_indices] = pilot_values
        
        row_offsets = np.arange(batch_size)[:, None] * N_FFT
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_to_frame(self, real, imag):
        data_syms = ((real + 1j * imag)).astype(np.complex64)
        self.frame_buffer.ravel()[self.flat_data_indices] = data_syms.ravel()
        return self.frame_buffer

def zc_sequence(u, seq_len):
    n = np.arange(seq_len)
    return np.exp(-1j * np.pi * u * n * (n + 1) / seq_len)

# ==================== TX 系统 ====================
class TXSystem:
    def __init__(self):
        self.acl_init = False
        self.ifft_op = None
        self.mapper = None
        self._init_sync_words()
        
        # 移除 LDPC 相关的矩阵加载
        # self.h_matrix = ... 
        self.warmup_zeros = np.zeros(WARMUP_ZEROS_LEN, dtype=np.complex64)

    def _init_sync_words(self):
        n_cp = 16
        pilot_seq_ts1 = zc_sequence(17, N_FFT // 2)
        sw1_freq = np.zeros(N_FFT, dtype=complex)
        sw1_freq[::2] = np.sqrt(2) * pilot_seq_ts1
        pre1 = np.fft.ifft(sw1_freq) * np.sqrt(N_FFT)
        self.syncword1 = np.concatenate([pre1[-n_cp:], pre1])

        sw2_freq = zc_sequence(23, N_FFT)
        pre2 = np.fft.ifft(sw2_freq) * np.sqrt(N_FFT)
        self.syncword2 = np.concatenate([pre2[-n_cp:], pre2])

        sw3_freq = zc_sequence(19, N_FFT)
        pre3 = np.fft.ifft(sw3_freq) * np.sqrt(N_FFT)
        self.syncword3 = np.concatenate([pre3[-n_cp:], pre3])
        self.silence_seq = np.zeros(10, dtype=np.complex64)

    def init_hardware(self):
        acl.init()
        torch.npu.set_device(0)
        self.acl_init = True
        try:
            print("[Init] Loading IFFT Model...")
            self.ifft_op = FFTProcessor("model/idft256_mat_1192.om")
            self.mapper = OFDMFrameMapper()
            # 移除了 LDPC 相关的 Tensor 初始化
        except Exception as e:
            print(f"❌ Hardware Init Failed: {e}")
            sys.exit(1)

    def process_one_frame(self, data_bytes=None):
        t0 = time.perf_counter()
        
        # 1. 准备数据位 (无 LDPC)
        if data_bytes is None:
            # 用于 warmup
            bits = np.zeros(OFDM_CAPACITY_BITS, dtype=np.int8)
        else:
            bits = np.unpackbits(np.frombuffer(data_bytes, dtype=np.uint8)).astype(np.int8)
            
            # 严格控制数据长度匹配 OFDM 容量
            if len(bits) < OFDM_CAPACITY_BITS:
                bits = np.pad(bits, (0, OFDM_CAPACITY_BITS - len(bits)))
            else:
                bits = bits[:OFDM_CAPACITY_BITS]

        # 2. 直接 QAM 调制
        # 此时 bits 应该是 1,573,440 长度，直接送入 QAM 算子
        # 需要确保 bits 是 uint8 类型 (pybind 接口通常要求)
        qam_in_bits_np = bits.astype(np.uint8)
        qam_in_npu = torch.from_numpy(qam_in_bits_np).to("npu:0").contiguous()
        
        qam_real_npu, qam_imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
        torch.npu.synchronize()
        
        # 3. 映射到 OFDM 帧
        qam_real_cpu = qam_real_npu.cpu().float().numpy()
        qam_imag_cpu = qam_imag_npu.cpu().float().numpy()
        tx_freq_frame = self.mapper.map_to_frame(qam_real_cpu, qam_imag_cpu)
        
        # 4. IFFT 变换
        ifft_in_np = np.stack([tx_freq_frame.real, tx_freq_frame.imag], axis=1).astype(np.float32)
        time_domain_raw = self.ifft_op.forward(ifft_in_np)
        
        # 5. 加 CP 和 串行化
        tx_time_frame = (time_domain_raw[:, 0, :] + 1j * time_domain_raw[:, 1, :]) * 16.0
        
        n_cp = 16
        cp = tx_time_frame[:, -n_cp:]
        tx_with_cp = np.concatenate([cp, tx_time_frame], axis=1) 
        x_time_cp = tx_with_cp.T 
        
        # 这里的分割逻辑 (split chunks) 保持不变，还是4段？
        # 1192 符号 / 4 = 298 符号/段。如果不改 chunk 逻辑，这里没问题。
        n_chunk_sym = 298
        data_c1 = x_time_cp[:, 0*n_chunk_sym : 1*n_chunk_sym].flatten(order='F')
        data_c2 = x_time_cp[:, 1*n_chunk_sym : 2*n_chunk_sym].flatten(order='F')
        data_c3 = x_time_cp[:, 2*n_chunk_sym : 3*n_chunk_sym].flatten(order='F')
        data_c4 = x_time_cp[:, 3*n_chunk_sym : 4*n_chunk_sym].flatten(order='F')
        
        full_signal = np.concatenate([
            self.silence_seq, 
            self.syncword1, self.syncword2, data_c1,
            self.syncword1, self.syncword3, data_c2,
            self.syncword1, self.syncword3, data_c3,
            self.syncword1, self.syncword3, data_c4,
            self.silence_seq
        ])
        
        final_tx_data = np.concatenate([self.warmup_zeros, full_signal]).astype(np.complex64)
        final_tx_data = final_tx_data / 4.0
        
        t_total = (time.perf_counter() - t0) * 1000
        return final_tx_data, t_total

    def warmup(self, count=20):
        print(f"\n[System] Warming up NPU ({count} iterations)...")
        # dummy_data 大小需要匹配新的 OFDM 容量 (bytes)
        dummy_data = np.random.bytes(OFDM_CAPACITY_BITS // 8)
        for i in range(count):
            _, t = self.process_one_frame(dummy_data)
        print("[System] Warmup Complete.\n")

    def release(self):
        if self.ifft_op: self.ifft_op.release()

# ==================== 主程序 ====================
def main():
    tx_sys = TXSystem()
    tx_sys.init_hardware()
    tx_sys.warmup(20)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 12)
    video_pipe = CameraPipeline()
    
    print("[USRP] Initializing...")
    try:
        usrp = uhd.usrp.MultiUSRP(USRP_ADDR)
        usrp.set_tx_gain(TX_GAIN) 
        usrp.set_tx_antenna("TX/RX")
        usrp.set_tx_freq(TX_FREQ)
        usrp.set_tx_rate(TX_RATE)
        
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        streamer = usrp.get_tx_stream(st_args)
        md = uhd.types.TXMetadata()
        
        print("\n🚀 [System] Starting Video Transmission (1 frame every 0.5 second)...")
        send_count = 0
        last_send_time = time.time()
        
        # 计算每包需要的字节数：1,573,440 bits / 8 = 196,680 bytes
        REQUIRED_PACKET_SIZE = OFDM_CAPACITY_BITS // 8
        
        while True:
            # 1. 持续读取摄像头以保持 Buffer 更新
            ret, frame = cap.read()
            if not ret: break
            video_pipe.write(frame.tobytes())
            
            # 2. 控制发送间隔：由 1.0s 改为 0.5s
            current_time = time.time()
            if current_time - last_send_time >= 0.5:
                # 重置计时器
                last_send_time = current_time
                
                # 获取数据包 (根据新计算的字节数)
                pkt = video_pipe.get_packet(size=REQUIRED_PACKET_SIZE) 
                
                # 【统计】
                num_jpg_headers = pkt.count(b'\xff\xd8')
                
                # 处理并生成信号
                tx_data, t_proc = tx_sys.process_one_frame(pkt)
                send_count += 1
                
                # 发送
                md.start_of_burst = True
                md.end_of_burst = True
                num_sent = streamer.send(tx_data, md)
                
                print(f"Frame {send_count:<4} | Time: {t_proc:.1f}ms | Video Frames in Packet: {num_jpg_headers}")
            
            else:
                time.sleep(0.005) # 稍微减少 sleep 时间以提高响应
            
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    except KeyboardInterrupt:
        print("\n[System] Stopping...")
    finally:
        tx_sys.release()
        cap.release()

if __name__ == "__main__":
    main()