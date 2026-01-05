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
import cv2
import queue

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from pybind import qam64_mod_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220
QAM_BITS = 6
N_FFT = 256
OFDM_CAPACITY_BITS = BATCH_SIZE * NUM_DATA_CARRIERS * QAM_BITS 
OFDM_CAPACITY_BYTES = OFDM_CAPACITY_BITS // 8                  

USRP_ADDR = "addr=192.168.10.2"
TX_GAIN   = 31.5
TX_FREQ   = 2.45e9
TX_RATE   = 10e6
WARMUP_ZEROS_LEN = 5000

# ==================== 1. 独立的摄像头采集线程 ====================
class AsyncCamera(threading.Thread):
    def __init__(self, target_count=3): 
        super().__init__(daemon=True)
        self.target_count = target_count
        self.frame_queue = queue.Queue(maxsize=100) 
        self.running = True
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("❌ Cannot open camera")
            self.running = False
            return
            
        # 【修改1】将摄像头帧率设置为 24 FPS
        # 配合 256x256 图像尺寸
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 24) 
        
        self.scramble_mask = None
        self._init_scramble()
        self.start()

    def _init_scramble(self):
        np.random.seed(42)
        self.scramble_mask = np.random.randint(0, 256, size=200000, dtype=np.uint8)

    def run(self):
        counter = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret: 
                time.sleep(0.01)
                continue
            
            counter += 1
            # 【修改2】抽帧逻辑调整为 /2
            # 摄像头 24FPS，每 2 帧取 1 帧 = 12 FPS
            # 12 FPS / 3张每包 = 4 包/秒 (正好对应 0.25s 间隔)
            if counter % 2 != 0:
                continue
                
            # 尺寸维持 256x256
            img_small = cv2.resize(frame, (256, 256))
            img_gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
            raw_bytes = img_gray.tobytes()
            
            # 队列防堵塞逻辑
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            
            self.frame_queue.put(raw_bytes)
        
        self.cap.release()

    def get_packet_data(self):
        """
        主线程调用：一次性取走 target_count (3) 帧并打包
        """
        frames_list = []
        while len(frames_list) < self.target_count:
            try:
                # 不阻塞，有多少拿多少
                data = self.frame_queue.get_nowait()
                frames_list.append(data)
            except queue.Empty:
                break
        
        if len(frames_list) == 0:
            return None, 0
            
        # 拼接
        raw_payload = b''.join(frames_list)
        frames_included = len(frames_list)
        
        # 加扰
        payload_np = np.frombuffer(raw_payload, dtype=np.uint8)
        mask = self.scramble_mask[:len(payload_np)]
        scrambled_np = np.bitwise_xor(payload_np, mask)
        scrambled_bytes = scrambled_np.tobytes()

        # 补零
        current_len = len(scrambled_bytes)
        if current_len < OFDM_CAPACITY_BYTES:
            padding = b'\x00' * (OFDM_CAPACITY_BYTES - current_len)
            final_data = scrambled_bytes + padding
        else:
            final_data = scrambled_bytes[:OFDM_CAPACITY_BYTES]
            
        return final_data, frames_included

# ==================== ACL 处理器 (保持不变) ====================
class FFTProcessor:
    def __init__(self, model_path, batch_size=1192):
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

class TXSystem:
    def __init__(self):
        self.acl_init = False
        self.ifft_op = None
        self.mapper = None
        self._init_sync_words()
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
        except Exception as e:
            print(f"❌ Hardware Init Failed: {e}")
            sys.exit(1)

    def process_one_frame(self, data_bytes=None):
        t0 = time.perf_counter()
        if data_bytes is None:
            bits = np.zeros(OFDM_CAPACITY_BITS, dtype=np.uint8)
        else:
            bits = np.unpackbits(np.frombuffer(data_bytes, dtype=np.uint8))
            if len(bits) < OFDM_CAPACITY_BITS:
                bits = np.pad(bits, (0, OFDM_CAPACITY_BITS - len(bits)))
            else:
                bits = bits[:OFDM_CAPACITY_BITS]
        
        qam_in_bits_np = bits.astype(np.uint8)
        qam_in_npu = torch.from_numpy(qam_in_bits_np).to("npu:0").contiguous()
        qam_real_npu, qam_imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
        torch.npu.synchronize()
        
        qam_real_cpu = qam_real_npu.cpu().float().numpy()
        qam_imag_cpu = qam_imag_npu.cpu().float().numpy()
        tx_freq_frame = self.mapper.map_to_frame(qam_real_cpu, qam_imag_cpu)
        
        ifft_in_np = np.stack([tx_freq_frame.real, tx_freq_frame.imag], axis=1).astype(np.float32)
        time_domain_raw = self.ifft_op.forward(ifft_in_np)
        
        tx_time_frame = (time_domain_raw[:, 0, :] + 1j * time_domain_raw[:, 1, :]) * 16.0
        n_cp = 16
        cp = tx_time_frame[:, -n_cp:]
        tx_with_cp = np.concatenate([cp, tx_time_frame], axis=1) 
        x_time_cp = tx_with_cp.T 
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
        dummy_data = np.random.bytes(OFDM_CAPACITY_BYTES)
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
    
    # 启动独立采集线程，target=3
    camera_thread = AsyncCamera(target_count=3)
    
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
        
        print(f"\n🚀 [System] Starting Threaded TX...")
        print(f"Packet Size: {OFDM_CAPACITY_BYTES} bytes")
        
        send_count = 0
        last_send_time = time.time()
        
        while True:
            current_time = time.time()
            # 【修改3】时间间隔修改为 0.25s (4Hz)
            if current_time - last_send_time >= 0.25:
                last_send_time = current_time
                
                pkt_data, frames_in_pkt = camera_thread.get_packet_data()
                
                if pkt_data is not None:
                    tx_data, t_proc = tx_sys.process_one_frame(pkt_data)
                    send_count += 1
                    
                    md.start_of_burst = True
                    md.end_of_burst = True
                    num_sent = streamer.send(tx_data, md)
                    
                    print(f"Frame {send_count:<4} | Time: {t_proc:.1f}ms | Frames Sent: {frames_in_pkt}/3")
            
            else:
                # 缩短 Sleep 时间以保证 0.25s 间隔的精度
                time.sleep(0.0002)
            
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    except KeyboardInterrupt:
        print("\n[System] Stopping...")
    finally:
        tx_sys.release()
        camera_thread.running = False

if __name__ == "__main__":
    main()