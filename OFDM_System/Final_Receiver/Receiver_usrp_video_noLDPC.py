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
    # 【修改】移除了 LDPC 引用
    pass 
    # from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220 

# 【修改】更新为新的数据量: 1192 * 220 * 6 = 1,573,440 bits
LDPC_TOTAL_BITS = 1573440 

# LDPC 相关参数不再使用，但保留定义以免报错（或者您可以直接注释掉）
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072

# USRP 配置
USRP_ADDR = "addr=192.168.10.3"
RX_GAIN   = 0
RX_FREQ   = 2.45e9
RX_RATE   = 10e6  # 5Msps
RX_ANT    = "RX2"

# 【修改】不再需要 H 矩阵文件
# FILE_H_MATRIX = "./input/matrix_H_1227.bin"

# 【修改】更新目标字节数: 1,573,440 / 8 = 196,680 bytes
TARGET_VIDEO_SIZE = 196680 

# 调试参数
DEBUG_SAVE_DIR = "./debug_images"
MAX_SAVE_COUNT = 20
global_saved_count = 0  # 全局计数器

if not os.path.exists(DEBUG_SAVE_DIR):
    os.makedirs(DEBUG_SAVE_DIR)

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
        # 【修改】移除了 H 矩阵加载逻辑
        pass

    def process_frame(self, rx_raw_data):
        t_start = time.perf_counter()
        if rx_raw_data.size != self.frame_len:
            rx_raw_data = rx_raw_data.flatten()[:self.frame_len]
        
        # 保持原有的 Reshape 和 Scaling 逻辑
        zf_out_data = rx_raw_data.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
        zf_out_data = zf_out_data * 2.0 # Scaling
        
        xr = zf_out_data.real
        xi = zf_out_data.imag
        rx_bits_matrix = self.demodulator.demodulate(xr, xi)
        rx_bits_raw = rx_bits_matrix.flatten() 
        
        # 【修改】直接截取有效数据长度 (1,573,440 bits)
        if len(rx_bits_raw) >= LDPC_TOTAL_BITS:
             rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
        else:
             rx_bits_valid = rx_bits_raw

        # 【修改】移除 LDPC 解码部分，直接打包
        # 原代码：rx_tensor -> run_ldpc_decode -> decoded_info_bits
        # 新代码：直接将 QAM 解调后的 bits 打包
        video_bytes = np.packbits(rx_bits_valid.astype(np.uint8)).tobytes()
        
        t_cost = (time.perf_counter() - t_start) * 1000
        return video_bytes, t_cost

    def warmup(self, count=20):
        print(f"\n[System] Warming up NPU ({count} iterations)...")
        dummy = (np.random.randn(self.frame_len) + 1j * np.random.randn(self.frame_len)).astype(np.complex64)
        for i in range(count): self.process_frame(dummy)
        print("[System] Warmup Complete.\n")

# ==================== 调试辅助函数 ====================
def debug_parse_and_save(data_bytes, frame_idx):
    global global_saved_count
    
    start_marker = b'\xff\xd8'
    end_marker = b'\xff\xd9'
    
    start_indices = []
    end_indices = []
    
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

    image_sizes = []
    found_images = []
    
    current_start_idx = 0
    current_end_idx = 0
    
    for s_idx in start_indices:
        best_e_idx = -1
        for e_idx in end_indices:
            if e_idx > s_idx:
                best_e_idx = e_idx
                break
        
        if best_e_idx != -1:
            img_data = data_bytes[s_idx : best_e_idx + 2]
            size = len(img_data)
            image_sizes.append(size)
            found_images.append(img_data)
        else:
            image_sizes.append(-1) 

    print(f"Parsed Images: {len(found_images)}")
    print(f"Image Sizes: {image_sizes}")
    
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
            pass 

    print("---------------------------------------")

# ==================== 主程序 ====================
def main():
    rx_sys = RXSystem()
    rx_sys.warmup(20)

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

            # 2. 处理数据
            video_bytes, t_proc = rx_sys.process_frame(full_frame_buffer)
            
            # 3. 头部检测
            header = video_bytes[:2].hex()
            if header.lower() != 'ffd8':
                pass 
            
            # 4. 分析并保存
            valid_frames_count += 1
            if len(video_bytes) > TARGET_VIDEO_SIZE:
                video_bytes = video_bytes[:TARGET_VIDEO_SIZE]

            print(f"\nFrame {frame_count} | Valid: {valid_frames_count} | Proc: {t_proc:.1f}ms")
            debug_parse_and_save(video_bytes, frame_count)

            if global_saved_count >= MAX_SAVE_COUNT:
                print("\n[Debug] Captured 20 images. You can stop now or continue monitoring.")
                # break 

    except KeyboardInterrupt:
        print("\n[System] Stopping...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    finally:
        pass

if __name__ == "__main__":
    main()