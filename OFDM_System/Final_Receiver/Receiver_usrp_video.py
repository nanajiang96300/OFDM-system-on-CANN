import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import uhd
# import cv2  # 注释掉 cv2，调试阶段不需要显示
# import subprocess # 注释掉解码器相关
import threading
import queue
# import matplotlib.pyplot as plt # 不需要绘图

sys.path.append(os.getcwd())
try:
    from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220 
LDPC_TOTAL_BITS = 1572864 
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072

# USRP 配置
USRP_ADDR = "addr=192.168.10.3"
RX_GAIN   = 0
RX_FREQ   = 2.45e9
RX_RATE   = 10e6  # 5Msps
RX_ANT    = "RX2"

FILE_H_MATRIX = "./input/matrix_H_1227.bin"
TARGET_VIDEO_SIZE = 96768 

# 调试参数
DEBUG_SAVE_DIR = "./debug_images"
MAX_SAVE_COUNT = 20
global_saved_count = 0  # 全局计数器

if not os.path.exists(DEBUG_SAVE_DIR):
    os.makedirs(DEBUG_SAVE_DIR)

# ==================== 显示线程 (已注释) ====================
# class AsyncDisplay(threading.Thread):
#     def __init__(self, window_name="OFDM Live Receiver"):
#         super().__init__(daemon=True)
#         self.window_name = window_name
#         self.frame_queue = queue.Queue(maxsize=100) 
#         self.running = True
#         self.start()

#     def update(self, frame):
#         if not self.running: return
#         try:
#             if self.frame_queue.full():
#                 try: self.frame_queue.get_nowait()
#                 except queue.Empty: pass
#             self.frame_queue.put(frame)
#         except Exception:
#             pass

#     def run(self):
#         while self.running:
#             if self.frame_queue.empty():
#                 time.sleep(0.01)
#                 continue
#             frame = self.frame_queue.get()
#             cv2.imshow(self.window_name, frame)
#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 self.running = False
#                 os._exit(0) 
#         cv2.destroyAllWindows()

# ==================== 视频解码器 (已注释) ====================
# class PersistentDecoder:
#     def __init__(self, width=640, height=480):
#         self.width = width
#         self.height = height
#         self.frame_size = width * height * 3
#         self.proc = subprocess.Popen(
#             ['ffmpeg', '-y', '-f', 'mjpeg', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
#             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
#         )
#         self.frame_queue = queue.Queue(maxsize=50)
#         self.running = True
#         self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
#         self.reader_thread.start()

#     def _reader_loop(self):
#         while self.running:
#             try:
#                 raw_frame = self.proc.stdout.read(self.frame_size)
#                 if len(raw_frame) == self.frame_size:
#                     if self.frame_queue.full():
#                         try: self.frame_queue.get_nowait()
#                         except queue.Empty: pass
#                     self.frame_queue.put(raw_frame)
#                 elif len(raw_frame) == 0:
#                     time.sleep(0.01)
#             except Exception:
#                 break

#     def feed_data(self, chunk_data):
#         try:
#             self.proc.stdin.write(chunk_data)
#             self.proc.stdin.flush()
#         except BrokenPipeError: pass

#     def get_frame(self):
#         try: return self.frame_queue.get_nowait()
#         except queue.Empty: return None

#     def close(self):
#         self.running = False; self.proc.terminate()

# ==================== QAM 解调器 ====================
class CPUQAM64Demodulator:
    def __init__(self):
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.norm_factor = np.sqrt(42.0)
        self.lut_inverse_map = np.array([
            [0,0,0], [0,0,1], [0,1,1], [0,1,0], 
            [1,1,0], [1,1,1], [1,0,1], [1,0,0]
        ], dtype=np.uint8)

    def demodulate(self, xr_np, xi_np):
        r = xr_np * self.norm_factor
        i = xi_np * self.norm_factor
        idx_r = np.digitize(r, self.thresholds)
        idx_i = np.digitize(i, self.thresholds)
        return np.concatenate([self.lut_inverse_map[idx_r], self.lut_inverse_map[idx_i]], axis=-1)

def load_bin_data(path, shape, dtype=np.int8):
    if not os.path.exists(path): return None
    raw = np.fromfile(path, dtype=dtype)
    expected = np.prod(shape)
    if raw.size < expected:
        repeats = int(np.ceil(expected / raw.size))
        raw = np.tile(raw, repeats)[:expected]
    elif raw.size > expected:
        raw = raw[:expected]
    return raw.reshape(shape)

# ==================== RX 系统 ====================
class RXSystem:
    def __init__(self):
        self.demodulator = CPUQAM64Demodulator()
        self.h_matrix_npu = None
        self.frame_len = BATCH_SIZE * NUM_DATA_CARRIERS
        self._init_hardware()
        self._load_resources()

    def _init_hardware(self):
        acl.init()
        torch.npu.set_device(0)
        print("[Init] Hardware initialized.")

    def _load_resources(self):
        if os.path.exists(FILE_H_MATRIX):
            h_matrix = load_bin_data(FILE_H_MATRIX, (LDPC_K, LDPC_N), dtype=np.int8)
            self.h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
        else:
            print(f"❌ Error: H Matrix not found at {FILE_H_MATRIX}")
            sys.exit(1)

    def process_frame(self, rx_raw_data):
        t_start = time.perf_counter()
        if rx_raw_data.size != self.frame_len:
            rx_raw_data = rx_raw_data.flatten()[:self.frame_len]
        
        zf_out_data = rx_raw_data.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
        zf_out_data = zf_out_data * 2.0 # Scaling
        
        xr = zf_out_data.real
        xi = zf_out_data.imag
        rx_bits_matrix = self.demodulator.demodulate(xr, xi)
        rx_bits_raw = rx_bits_matrix.flatten() 
        rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]

        rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_N)).to("npu:0").to(torch.uint8)
        ldpc_custom.run_ldpc_decode(rx_tensor, self.h_matrix_npu)
        
        decoded_bits_all = rx_tensor.cpu().numpy()
        decoded_bits_all[:,1] = decoded_bits_all[:,502] 
        decoded_info_bits = decoded_bits_all[:, :LDPC_K].flatten()
        
        t_cost = (time.perf_counter() - t_start) * 1000
        video_bytes = np.packbits(decoded_info_bits.astype(np.uint8)).tobytes()
        return video_bytes, t_cost

    def warmup(self, count=20):
        print(f"\n[System] Warming up NPU ({count} iterations)...")
        dummy = (np.random.randn(self.frame_len) + 1j * np.random.randn(self.frame_len)).astype(np.complex64)
        for i in range(count): self.process_frame(dummy)
        print("[System] Warmup Complete.\n")

# ==================== 调试辅助函数 ====================
def debug_parse_and_save(data_bytes, frame_idx):
    """
    分析数据包中的 JPEG 图像：
    1. 寻找所有的 FF D8 (SOI) 和 FF D9 (EOI)。
    2. 打印包含的图片数量和每张图片的大小。
    3. 如果全局计数未满20，保存图片。
    """
    global global_saved_count
    
    # 转换为 bytes 方便搜索
    # 注意：data_bytes 已经是 bytes 类型
    
    start_marker = b'\xff\xd8'
    end_marker = b'\xff\xd9'
    
    start_indices = []
    end_indices = []
    
    # 简单的搜索算法，不考虑缩略图内嵌的情况，这对于调试足够了
    pos = 0
    while True:
        idx = data_bytes.find(start_marker, pos)
        if idx == -1: break
        start_indices.append(idx)
        pos = idx + 2

    pos = 0
    while True:
        idx = data_bytes.find(end_marker, pos)
        if idx == -1: break
        end_indices.append(idx)
        pos = idx + 2
        
    num_starts = len(start_indices)
    num_ends = len(end_indices)
    
    print(f"-------- Frame {frame_idx} Analysis --------")
    print(f"Packet Total Size: {len(data_bytes)} bytes")
    print(f"Found JPEG SOI (Start): {num_starts}")
    print(f"Found JPEG EOI (End)  : {num_ends}")
    
    if num_starts == 0:
        print("⚠️ No JPEG headers found in this packet.")
        return

    # 尝试配对并提取
    # 假设图像是顺序排列的：Start1 ... End1, Start2 ... End2
    image_sizes = []
    found_images = []
    
    # 配对逻辑：每个 Start 找它后面最近的一个 End
    current_start_idx = 0
    current_end_idx = 0
    
    processed_starts = 0
    
    for s_idx in start_indices:
        # 找这个 start 之后最近的 end
        # 简单的贪婪匹配
        best_e_idx = -1
        for e_idx in end_indices:
            if e_idx > s_idx:
                best_e_idx = e_idx
                # 找到第一个大于 start 的 end，我们就认为这是一张图（虽然可能包含错误，但调试用足够）
                # 这里为了避免同一个 end 被多次使用，最好加个标记，但简单起见我们每次只找最近的
                # 更严谨的做法是两个列表双指针
                break
        
        if best_e_idx != -1:
            # 提取图像
            # 图像长度 = (end位置 + 2) - start位置
            img_data = data_bytes[s_idx : best_e_idx + 2]
            size = len(img_data)
            image_sizes.append(size)
            found_images.append(img_data)
        else:
            image_sizes.append(-1) # -1 表示不完整

    print(f"Parsed Images: {len(found_images)}")
    print(f"Image Sizes: {image_sizes}")
    
    # 保存逻辑
    for i, img in enumerate(found_images):
        if global_saved_count < MAX_SAVE_COUNT:
            filename = f"{DEBUG_SAVE_DIR}/pkg{frame_idx}_img{i}_{len(img)}B.jpg"
            try:
                with open(filename, "wb") as f:
                    f.write(img)
                print(f"  [Saved] {filename}")
                global_saved_count += 1
            except Exception as e:
                print(f"  [Error Saving] {e}")
        else:
            pass # 已经存够了，不再存

    print("---------------------------------------")

# ==================== 主程序 ====================
def main():
    rx_sys = RXSystem()
    rx_sys.warmup(20)
    # decoder = PersistentDecoder() # 注释掉
    # display_thread = AsyncDisplay() # 注释掉

    print("[USRP] Initializing...")
    try:
        usrp = uhd.usrp.MultiUSRP(USRP_ADDR)
        usrp.set_rx_gain(RX_GAIN)
        usrp.set_rx_antenna(RX_ANT)
        usrp.set_rx_freq(RX_FREQ)
        usrp.set_rx_rate(RX_RATE)
        
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        st_args.channels = [0]
        streamer = usrp.get_rx_stream(st_args)
        md = uhd.types.RXMetadata()
        
        frame_len = BATCH_SIZE * NUM_DATA_CARRIERS
        buffer_len = 220 
        rx_buffer = np.zeros((1, buffer_len), dtype=np.complex64)
        full_frame_buffer = np.zeros(frame_len, dtype=np.complex64)
        
        print(f"\n🚀 [System] Starting DEBUG Mode (No Display, Saving Images)...")
        print(f"Target Save Directory: {os.path.abspath(DEBUG_SAVE_DIR)}")
        
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        streamer.issue_stream_cmd(stream_cmd)
        
        frame_count = 0
        valid_frames_count = 0
        
        while True:
            # 1. 接收一整帧
            recv_valid = True
            for n in range(frame_len // buffer_len):
                streamer.recv(rx_buffer, md, 2.0)
                if md.error_code != uhd.types.RXMetadataErrorCode.none:
                    if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                        pass
                    else:
                        print(f"Rx Error: {md.error_code}")
                    recv_valid = False
                full_frame_buffer[n*buffer_len : (n+1)*buffer_len] = rx_buffer[0]
            
            frame_count += 1
            if not recv_valid:
                continue

            # 2. 处理数据 (解调 + LDPC)
            video_bytes, t_proc = rx_sys.process_frame(full_frame_buffer)
            
            # 3. 头部检测 (保留此逻辑以判断包是否完全错误)
            header = video_bytes[:2].hex()
            if header.lower() != 'ffd8':
                # 如果包头不对，可能发生了错位，或者这个包根本不包含图像起始
                # 但既然是调试，我们也可以把这个打印出来看看它是啥
                # print(f"Frame {frame_count}: Invalid Header {header}")
                # continue # 调试时可以选择不 continue，进去搜搜看有没有 FF D8 在中间
                pass 
            
            # 4. 【修改】不再解码显示，而是分析并保存
            valid_frames_count += 1
            if len(video_bytes) > TARGET_VIDEO_SIZE:
                video_bytes = video_bytes[:TARGET_VIDEO_SIZE]

            # 调用分析函数
            print(f"\nFrame {frame_count} | Valid: {valid_frames_count} | Proc: {t_proc:.1f}ms")
            debug_parse_and_save(video_bytes, frame_count)

            # 停止条件：如果已经存够了20张，且你想自动退出，可以在这里加 break
            if global_saved_count >= MAX_SAVE_COUNT:
                print("\n[Debug] Captured 20 images. You can stop now or continue monitoring.")
                # break # 如果想自动结束，取消注释这行

    except KeyboardInterrupt:
        print("\n[System] Stopping...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    finally:
        # decoder.close() # 注释掉
        pass

if __name__ == "__main__":
    main()