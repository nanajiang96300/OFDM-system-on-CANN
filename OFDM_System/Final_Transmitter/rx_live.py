import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import ctypes
import cv2
import socket
import struct
import time
import subprocess
import threading
import queue
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization, ldpc_custom
except ImportError:
    pass

# ==================== 配置 ====================
LISTEN_PORT = 9999
BATCH_SIZE = 1192
N_FFT = 256
FRAME_SIZE_BYTES = BATCH_SIZE * N_FFT * 8
TARGET_VIDEO_SIZE = 96768

LDPC_TOTAL_BITS = 1572864 
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072
NUM_CHUNKS = 12
M = 256

FILE_MATRIX_H = "./input/matrix_H.bin"
FILE_LS_MAT = "./input/LS_x2.bin"

# ==================== 辅助类 (PersistentDecoder) ====================
class PersistentDecoder:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.frame_size = width * height * 3
        self.proc = subprocess.Popen(
            ['ffmpeg', '-y', '-f', 'mjpeg', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )
        # 增大队列缓存，防止 ffmpeg 输出太快导致丢帧
        self.frame_queue = queue.Queue(maxsize=50)
        self.running = True
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

    def _reader_loop(self):
        while self.running:
            try:
                raw_frame = self.proc.stdout.read(self.frame_size)
                if len(raw_frame) == self.frame_size:
                    if self.frame_queue.full():
                        try: self.frame_queue.get_nowait()
                        except queue.Empty: pass
                    self.frame_queue.put(raw_frame)
                elif len(raw_frame) == 0:
                    time.sleep(0.01)
            except Exception as e:
                break

    def feed_data(self, chunk_data):
        try:
            self.proc.stdin.write(chunk_data)
            self.proc.stdin.flush()
        except BrokenPipeError:
            pass

    def get_frame(self):
        try: return self.frame_queue.get_nowait()
        except queue.Empty: return None

    def close(self):
        self.running = False
        self.proc.terminate()

# ==================== FFTProcessor ====================
class FFTProcessor:
    def __init__(self, model_path):
        self.model_path = model_path
        self._init_resource()

    def _init_resource(self):
        self.model_id, _ = acl.mdl.load_from_file(self.model_path)
        self.model_desc = acl.mdl.create_desc()
        acl.mdl.get_desc(self.model_desc, self.model_id)
        
        input_size = BATCH_SIZE * 2 * 256 * 4
        self.in_dev, _ = acl.rt.malloc(input_size, 0)
        self.input_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(self.input_ds, acl.create_data_buffer(self.in_dev, input_size))
        
        output_size = acl.mdl.get_output_size_by_index(self.model_desc, 0)
        self.out_dev, _ = acl.rt.malloc(output_size, 0)
        self.output_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(self.output_ds, acl.create_data_buffer(self.out_dev, output_size))
        
        self.io_sizes = (input_size, output_size)

    def forward(self, host_data):
        ptr = acl.util.bytes_to_ptr(host_data.tobytes())
        acl.rt.memcpy(self.in_dev, self.io_sizes[0], ptr, self.io_sizes[0], 1)
        acl.mdl.execute(self.model_id, self.input_ds, self.output_ds)
        
        out_host = ctypes.create_string_buffer(self.io_sizes[1])
        acl.rt.memcpy(ctypes.addressof(out_host), self.io_sizes[1], self.out_dev, self.io_sizes[1], 2)
        return np.frombuffer(out_host, dtype=np.float32).reshape(BATCH_SIZE, 2, N_FFT)

# ==================== RX_Engine (跳过 LS/ZF 版本) ====================
class RX_Engine:
    def __init__(self):
        h = np.fromfile(FILE_MATRIX_H, dtype=np.int8).reshape(LDPC_K, LDPC_N)
        self.h_tensor = torch.from_numpy(h).to("npu:0")
        
        ls_mat = np.fromfile(FILE_LS_MAT, dtype=np.float16).reshape(32, 512)
        self.ls_tensor = torch.from_numpy(ls_mat).to("npu:0").contiguous()
        
        self.ls_est = LSEstimator(batch_size=BATCH_SIZE)
        
        pilot_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
        self.pilot_indices = sorted([128 - x for x in pilot_offsets] + [128 + x for x in pilot_offsets])
        
        excluded = set(self.pilot_indices) | set(range(0, 7)) | set(range(250, 256)) | set(range(125, 132))
        self.data_indices = np.array([i for i in range(256) if i not in excluded], dtype=np.int32)
        
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.gray_map = np.array([[0,0,0], [0,0,1], [0,1,1], [0,1,0], [1,1,0], [1,1,1], [1,0,1], [1,0,0]], dtype=np.uint8)

    def process(self, rx_freq):
        # 此时输入的 rx_freq 已经是频域数据
        p_rx = rx_freq[:, self.pilot_indices]
        p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
        p_npu = torch.from_numpy(p_comb).npu().half()
        
        h_est = self.ls_est.run(p_npu, self.ls_tensor)
        
        h_cpu = h_est.cpu().float().numpy()
        h_r, h_i = h_cpu[:, :256], h_cpu[:, 256:]
        
        h_r_npu = torch.from_numpy(np.ascontiguousarray(h_r)).npu().half()
        h_i_npu = torch.from_numpy(np.ascontiguousarray(h_i)).npu().half()
        y_r_npu = torch.from_numpy(np.ascontiguousarray(rx_freq.real)).npu().half()
        y_i_npu = torch.from_numpy(np.ascontiguousarray(rx_freq.imag)).npu().half()
        
        xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
        torch.npu.synchronize()
        

        xr = xr_npu.float().cpu().numpy()[:, self.data_indices]
        xi = xi_npu.float().cpu().numpy()[:, self.data_indices]

        # --- 测试代码：直接提取数据，跳过 LS/ZF ---
        if isinstance(rx_freq, torch.Tensor):
             rx_freq_np = rx_freq.cpu().numpy()
        else:
             rx_freq_np = rx_freq
             
        xr = rx_freq_np[:, self.data_indices].real
        xi = rx_freq_np[:, self.data_indices].imag
        # -------------------------------------

        current_power = np.mean(xr**2 + xi**2)
        if current_power > 1e-9:
            scale_factor = 1.0 / np.sqrt(current_power)
            xr *= scale_factor
            xi *= scale_factor
                
        r_idx = np.digitize(xr * 6.48, self.thresholds)
        i_idx = np.digitize(xi * 6.48, self.thresholds)
        bits = np.concatenate([self.gray_map[r_idx], self.gray_map[i_idx]], axis=-1).flatten()
        bits = bits[:LDPC_TOTAL_BITS]
        
        rx_tensor = torch.from_numpy(bits.reshape(NUM_CHUNKS*M, LDPC_N)).to("npu:0").to(torch.uint8)
        ldpc_custom.run_ldpc_decode(rx_tensor, self.h_tensor)
        decoded = rx_tensor.cpu().numpy()[:, :LDPC_K].flatten()
        
        return np.packbits(decoded.astype(np.uint8))

def recvall(sock, n):
    data = bytearray()
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet: return None
            data.extend(packet)
        except:
            return None
    return data

# ==================== 主流程 ====================
def main():
    torch.npu.set_device(0)
    print(f"[RX] Listening on port {LISTEN_PORT}...")
    
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("0.0.0.0", LISTEN_PORT))
    server.listen(1)
    
    rx_engine = RX_Engine()
    print("[RX] Loading FFT Model...")
    fft_op = FFTProcessor("model/dft256_mat_1192.om")
    
    decoder = PersistentDecoder() 
    
    conn, addr = server.accept()
    print(f"[RX] Connected by {addr}")
    
    frame_count = 0
    
    try:
        while True:
            # 1. 接收数据包
            raw_bytes = recvall(conn, FRAME_SIZE_BYTES)
            if not raw_bytes: break
            
            t0 = time.time()
            rx_time_complex = np.frombuffer(raw_bytes, dtype=np.complex64).reshape(BATCH_SIZE, N_FFT)
            
            # 2. FFT
            rx_in_npu = np.stack([rx_time_complex.real, rx_time_complex.imag], axis=1).astype(np.float32)
            freq_data_raw = fft_op.forward(rx_in_npu)
            rx_freq = freq_data_raw[:, 0, :] + 1j * freq_data_raw[:, 1, :]
            
            # 3. 解调处理
            video_bytes = rx_engine.process(rx_freq)
            if len(video_bytes) > TARGET_VIDEO_SIZE:
                video_bytes = video_bytes[:TARGET_VIDEO_SIZE]
            
            # 4. 喂入解码器
            decoder.feed_data(video_bytes)
            
            # 1. 稍作等待，让后台线程有时间完成解码并填入队列 (经验值0.05~0.1秒)
            time.sleep(0.05)
            
            # 2. 一次性取出当前队列中所有就绪的帧
            frames_buffer = []
            while True:
                raw_frame = decoder.get_frame()
                if raw_frame is None:
                    break
                frames_buffer.append(raw_frame)
            
            num_frames = len(frames_buffer)
            
            # 3. 平铺播放
            if num_frames > 0:
                # 计算每帧的间隔。预留一点时间(用950ms而不是1000ms)以防止累积延迟
                delay_time = int(950 / num_frames)
                if delay_time < 1: delay_time = 1
                
                print(f"Batch frames: {num_frames}, Delay per frame: {delay_time}ms")
                
                for raw_frame in frames_buffer:
                    frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((480, 640, 3)).copy()
                    cv2.imshow("OFDM Live Receiver", frame)
                    
                    # 【关键】这里使用计算出的动态延时，实现平滑播放
                    if cv2.waitKey(delay_time) & 0xFF == ord('q'):
                        raise KeyboardInterrupt
                    
                    frame_count += 1
            
            
            latency = (time.time() - t0) * 1000
            print(f"✅ Packet Decoded | Latency: {latency:.1f}ms | Frames shown: {frame_count} | Total: {frame_count}")
            
    except KeyboardInterrupt:
        print("\n[RX] Stopping...")
    finally:
        conn.close()
        server.close()
        decoder.close()
        cv2.destroyAllWindows() # 关闭窗口

if __name__ == "__main__":
    main()