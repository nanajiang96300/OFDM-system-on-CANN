import cv2
import time
import subprocess
import threading
import os
import sys
import io
import numpy as np
import torch
import torch_npu
import socket
import struct
import acl          # <--- 新增
import ctypes       # <--- 新增

# ==================== 配置 ====================
sys.path.append(os.getcwd())
try:
    from pybind import ldpc_encode_custom
except ImportError:
    pass

# 参数必须与接收端完全一致
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
BATCH_SIZE = 1192
N_FFT = 256
LDPC_INPUT_TOTAL = NUM_CHUNKS * M * K
LDPC_OUTPUT_TOTAL = NUM_CHUNKS * M * N
OFDM_CAPACITY_BITS = 1573440
PADDING_LEN = OFDM_CAPACITY_BITS - LDPC_OUTPUT_TOTAL

# 目标 IP 和端口
DEST_IP = "127.0.0.1" 
DEST_PORT = 9999

FILE_MATRIX_G = "./input/matrix_G.bin"

# ==================== 新增：FFTProcessor (从接收端复制过来) ====================
class FFTProcessor:
    def __init__(self, model_path):
        self.model_path = model_path
        self._init_resource()

    def _init_resource(self):
        self.model_id, _ = acl.mdl.load_from_file(self.model_path)
        self.model_desc = acl.mdl.create_desc()
        acl.mdl.get_desc(self.model_desc, self.model_id)
        
        # 输入: Batch x 2(实虚部) x N_FFT x 4(float32字节数)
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
        # host_data expect shape: [BATCH, 2, N_FFT], float32
        ptr = acl.util.bytes_to_ptr(host_data.tobytes())
        acl.rt.memcpy(self.in_dev, self.io_sizes[0], ptr, self.io_sizes[0], 1)
        acl.mdl.execute(self.model_id, self.input_ds, self.output_ds)
        
        out_host = ctypes.create_string_buffer(self.io_sizes[1])
        acl.rt.memcpy(ctypes.addressof(out_host), self.io_sizes[1], self.out_dev, self.io_sizes[1], 2)
        return np.frombuffer(out_host, dtype=np.float32).reshape(BATCH_SIZE, 2, N_FFT)

# ==================== 辅助类 ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        pilot_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
        self.pilot_indices = sorted([128 - x for x in pilot_offsets] + [128 + x for x in pilot_offsets])
        
        excluded = set(self.pilot_indices) | set(range(0, 7)) | set(range(250, 256)) | set(range(125, 132))
        self.data_indices_single = np.array([i for i in range(N_FFT) if i not in excluded], dtype=np.int32)
        
        self.frame_buffer = np.zeros((batch_size, N_FFT), dtype=np.complex64)
        
        pilot_values = np.array([
            0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
            0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
            -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
            0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
        ], dtype=np.complex64)
        
        self.frame_buffer[:, self.pilot_indices] = pilot_values
        row_offsets = np.arange(batch_size)[:, None] * N_FFT
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_to_frame(self, data_symbols):
        self.frame_buffer.ravel()[self.flat_data_indices] = data_symbols.ravel()
        return self.frame_buffer

class TX_Engine:
    def __init__(self):
        g = np.fromfile(FILE_MATRIX_G, dtype=np.int8).reshape(K, N)
        self.g_tensor = torch.from_numpy(g).to("npu:0").contiguous()
        self.mapper = OFDMFrameMapper()
        self.qam_lut = np.array([-7, -5, -1, -3, 7, 5, 1, 3], dtype=np.float32) / 6.4807

    def process(self, video_bytes):
        bits = np.unpackbits(np.frombuffer(video_bytes, dtype=np.uint8)).astype(np.int8)
        if len(bits) < LDPC_INPUT_TOTAL:
            bits = np.pad(bits, (0, LDPC_INPUT_TOTAL - len(bits)))
        else:
            bits = bits[:LDPC_INPUT_TOTAL]
            
        in_tensor = torch.from_numpy(bits.reshape(NUM_CHUNKS*M, K)).to("npu:0").contiguous()
        enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, self.g_tensor)
        torch.npu.synchronize()
        enc_bits = enc_tensor.cpu().numpy().flatten()
        
        padded = np.pad(enc_bits, (0, PADDING_LEN))
        bits_r = padded.reshape(-1, 6)
        val_i = (bits_r[:,0]<<2) + (bits_r[:,1]<<1) + bits_r[:,2]
        val_q = (bits_r[:,3]<<2) + (bits_r[:,4]<<1) + bits_r[:,5]
        qam_syms = (self.qam_lut[val_i] + 1j * self.qam_lut[val_q]).astype(np.complex64)
        
        freq_frame = self.mapper.map_to_frame(qam_syms)
        return freq_frame

class CameraPipeline:
    def __init__(self):
        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', '640x480', '-r', '12',
            '-i', '-', '-c:v', 'mjpeg', '-q:v', '10', '-f', 'mjpeg', '-'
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

    def get_packet(self, size=96768):
        with self.lock:
            current_len = self.buffer.tell()
            if current_len < size: return None
            self.buffer.seek(0)
            data = self.buffer.read(size)
            remaining = self.buffer.read()
            self.buffer.seek(0)
            self.buffer.truncate()
            self.buffer.write(remaining)
            self.buffer.seek(0, 2)
            return data

    def write(self, frame):
        if self.proc.poll() is None:
            self.proc.stdin.write(frame)

def main():
    torch.npu.set_device(0)
    print(f"[TX] Connecting to Receiver at {DEST_IP}:{DEST_PORT}...")
    
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    while True:
        try:
            client.connect((DEST_IP, DEST_PORT))
            print("[TX] Connected!")
            break
        except ConnectionRefusedError:
            print("[TX] Waiting for Receiver...")
            time.sleep(1)

    tx_engine = TX_Engine()
    
    # 1. 【新增】初始化 IFFT 处理器 (确保 model 目录下有该文件)
    # 作用：将频域数据 (Frequency Domain) -> 时域数据 (Time Domain)
    print("[TX] Loading IFFT Model...")
    ifft_op = FFTProcessor("model/idft256_mat_1192.om")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        for i in [1, 2, 10]:
            cap = cv2.VideoCapture(i)
            if cap.isOpened(): break
    
    if not cap.isOpened():
        print("[TX] No Camera found")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 12)
    
    video_pipe = CameraPipeline()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            video_pipe.write(frame.tobytes())
            pkt = video_pipe.get_packet()

            if pkt:
                # 1. 生成频域数据 (Batch, 256) Complex64
                freq_data = tx_engine.process(pkt)
                
                # 2. 【新增】准备 IFFT 输入
                # OM模型输入格式: [Batch, 2, 256] Float32 (Channel 0=Real, 1=Imag)
                tx_in_npu = np.stack([freq_data.real, freq_data.imag], axis=1).astype(np.float32)
                
                # 3. 【新增】执行 IFFT
                # 输出格式: [Batch, 2, 256] Float32
                time_data_raw = ifft_op.forward(tx_in_npu)
                
                # 4. 【新增】合并回 Complex64 以便传输
                # 此时发送的是 时域信号 (Time Domain Signal)
                time_data_complex = time_data_raw[:, 0, :] + 1j * time_data_raw[:, 1, :]
                
                tx_bytes = time_data_complex.astype(np.complex64).tobytes()
                
                try:
                    client.sendall(tx_bytes)
                    print(f"[TX] Sent Time-Domain Frame ({len(tx_bytes)} bytes)")
                except BrokenPipeError:
                    print("[TX] Receiver disconnected.")
                    break
            else:
                time.sleep(0.01)
            
    except KeyboardInterrupt:
        print("\n[TX] Stopping...")
    finally:
        client.close()
        cap.release()

if __name__ == "__main__":
    main()