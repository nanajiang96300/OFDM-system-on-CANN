import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import uhd
import cv2
import threading
import queue

sys.path.append(os.getcwd())

try:
    pass
except ImportError:
    pass

# ==================== 全局配置 ====================
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220
QAM_BITS = 6

# 容量与发射端对齐
OFDM_CAPACITY_BITS = BATCH_SIZE * NUM_DATA_CARRIERS * QAM_BITS  # 1,573,440 bits
OFDM_CAPACITY_BYTES = OFDM_CAPACITY_BITS // 8                   # 196,680 bytes

# USRP 配置
USRP_ADDR = "addr=192.168.10.3"
RX_GAIN   = 0
RX_FREQ   = 2.45e9
RX_RATE   = 10e6
RX_ANT    = "RX2"

FILE_H_MATRIX = "./input/matrix_H_1227.bin"

# 图像参数
IMG_W = 256
IMG_H = 256
IMG_SIZE = 65536 
FRAMES_PER_PACKET = 3 

# 生成解扰掩码 (与发射端 Seed 42 保持一致)
np.random.seed(42)
SCRAMBLE_MASK = np.random.randint(0, 256, size=FRAMES_PER_PACKET * IMG_SIZE, dtype=np.uint8)


# ==================== Raw Gray 显示线程 ====================
class RawGrayVisualizer(threading.Thread):
    def __init__(self, window_name="Robust Raw Stream"):
        super().__init__(daemon=True)
        self.window_name = window_name
        self.queue = queue.Queue(maxsize=100)
        self.running = True
        
        # 【核心修改】适应新的 12 FPS (0.25s 发 3 帧)
        # 1000ms / 12帧 ≈ 83ms
        self.frame_delay = int(1000 / 12) 
        self.start()

    def update(self, frames_list):
        if not self.running: return
        for f in frames_list:
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put(f)

    def run(self):
        while self.running:
            if self.queue.empty():
                time.sleep(0.01)
                continue
            
            raw_data = self.queue.get()
            try:
                # 1. 还原 256x256
                img = raw_data.reshape((IMG_H, IMG_W)).astype(np.uint8)
                
                # 2. Resize 到 640x640
                img_display = cv2.resize(img, (640, 640), interpolation=cv2.INTER_LINEAR)
                
                cv2.imshow(self.window_name, img_display)
                
                if cv2.waitKey(self.frame_delay) & 0xFF == ord('q'):
                    self.running = False
                    os._exit(0)
            except Exception as e:
                print(f"[Visualizer Error] {e}")
        cv2.destroyAllWindows()


# ==================== QAM 解调器 (保持不变) ====================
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


# ==================== RX 系统 (保持不变) ====================
class RXSystem:
    def __init__(self):
        self.demodulator = CPUQAM64Demodulator()
        self.frame_len = BATCH_SIZE * NUM_DATA_CARRIERS
        self._init_hardware()

    def _init_hardware(self):
        acl.init()
        torch.npu.set_device(0)
        print("[Init] Hardware initialized.")

    def process_frame(self, rx_raw_data):
        t_start = time.perf_counter()
        if rx_raw_data.size != self.frame_len:
            rx_raw_data = rx_raw_data.flatten()[:self.frame_len]
        
        zf_out_data = rx_raw_data.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
        zf_out_data = zf_out_data * 2.0
        
        xr = zf_out_data.real
        xi = zf_out_data.imag
        
        # 1. 解调
        rx_bits_matrix = self.demodulator.demodulate(xr, xi)
        rx_bits_raw = rx_bits_matrix.flatten()
        rx_bits_valid = rx_bits_raw[:OFDM_CAPACITY_BITS]

        # 2. 打包 (Uncoded)
        video_bytes = np.packbits(rx_bits_valid.astype(np.uint8)).tobytes()
        
        t_cost = (time.perf_counter() - t_start) * 1000
        return video_bytes, t_cost

    def warmup(self, count=20):
        print(f"\n[System] Warming up ({count} iterations)...")
        dummy = (np.random.randn(self.frame_len) + 1j * np.random.randn(self.frame_len)).astype(np.complex64)
        for i in range(count):
            self.process_frame(dummy)
        print("[System] Warmup Complete.\n")


# ==================== 主程序 ====================
def main():
    rx_sys = RXSystem()
    rx_sys.warmup(20)
    
    # 启动可视化器
    visualizer = RawGrayVisualizer()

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
        
        print(f"\n🚀 [System] Starting RAW Gray Video Reception (12 FPS Mode)...")
        print(f"Expecting Packet Size: {OFDM_CAPACITY_BYTES} bytes")
        
        # ==================== 图片保存配置 ====================
        SAVE_DIR = "./captured_frames"
        os.makedirs(SAVE_DIR, exist_ok=True)
        saved_count = 0
        MAX_SAVE_COUNT = 20
        print(f"📸 Images will be saved to {SAVE_DIR} (Target: {MAX_SAVE_COUNT} frames)")
        # ====================================================

        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        streamer.issue_stream_cmd(stream_cmd)
        
        frame_count = 0
        valid_frames_count = 0
        
        payload_size = FRAMES_PER_PACKET * IMG_SIZE
        
        while True:
            # 1. 接收
            recv_valid = True
            for n in range(frame_len // buffer_len):
                streamer.recv(rx_buffer, md, 2.0)
                if md.error_code != uhd.types.RXMetadataErrorCode.none:
                    if md.error_code != uhd.types.RXMetadataErrorCode.overflow:
                        print(f"Rx Error: {md.error_code}")
                    recv_valid = False
                full_frame_buffer[n * buffer_len : (n + 1) * buffer_len] = rx_buffer[0]
            
            frame_count += 1
            if not recv_valid: continue

            # 2. 处理 (Demod -> Bytes)
            video_bytes, t_proc = rx_sys.process_frame(full_frame_buffer)
            
            # 3. 定点解包 + 解扰
            valid_frames_count += 1
            
            end_data = payload_size
            
            # 检查剩余数据长度是否足够
            if end_data <= len(video_bytes):
                # 取出数据
                scrambled_chunk = video_bytes[0 : end_data]
                
                # 解扰
                scrambled_np = np.frombuffer(scrambled_chunk, dtype=np.uint8)
                descrambled_np = np.bitwise_xor(scrambled_np, SCRAMBLE_MASK)
                
                # 切分显示
                extracted_frames = []
                for i in range(FRAMES_PER_PACKET):
                    f_start = i * IMG_SIZE
                    f_end = f_start + IMG_SIZE
                    frame_data = descrambled_np[f_start : f_end]
                    extracted_frames.append(frame_data)
                
                # ==================== 保存第一张图 ====================
                if saved_count < MAX_SAVE_COUNT:
                    # 取本包的第一张图
                    first_frame_data = extracted_frames[0]
                    # Reshape 为 256x256
                    img_raw = first_frame_data.reshape((IMG_H, IMG_W))
                    
                    # Resize 为 640x640 保存
                    img_to_save = cv2.resize(img_raw, (640, 640), interpolation=cv2.INTER_LINEAR)
                    
                    save_path = os.path.join(SAVE_DIR, f"frame_{saved_count}_640x640.png")
                    cv2.imwrite(save_path, img_to_save)
                    
                    saved_count += 1
                    print(f"✅ [Capture] Saved {save_path} ({saved_count}/{MAX_SAVE_COUNT})")
                    
                    if saved_count == MAX_SAVE_COUNT:
                        print(f"🎉 Capture Complete! 20 frames saved to {SAVE_DIR}")
                # ====================================================

                visualizer.update(extracted_frames)
                
                if frame_count % 10 == 0:
                    print(f"Frame {frame_count:<5} | Valid (256x256) | Proc: {t_proc:.1f}ms")
            else:
                print(f"Frame {frame_count:<5} | ⚠️ Data Truncated (Expected {end_data} bytes, got {len(video_bytes)})")

    except KeyboardInterrupt:
        print("\n[System] Stopping...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    finally:
        pass

if __name__ == "__main__":
    main()