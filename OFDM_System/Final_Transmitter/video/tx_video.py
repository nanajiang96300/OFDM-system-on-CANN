import cv2
import subprocess
import threading
import io
import os
import sys
import time
import socket
import numpy as np

# ==================== 配置 (必须与接收端完全一致) ====================
# 1. 包结构定义
SYNC_HEADER = b'\xDE\xAD\xBE\xEF'
HEADER_LEN = len(SYNC_HEADER)

# 2. 计算物理层容量 (基于你的 OFDM 系统参数)
M, K = 256, 256
NUM_CHUNKS = 12
LDPC_INPUT_BITS = NUM_CHUNKS * M * K   # 786,432 bits
LDPC_INPUT_BYTES = LDPC_INPUT_BITS // 8 # 98,304 bytes

# 3. 每次截取的有效视频数据长度
VIDEO_PAYLOAD_SIZE = LDPC_INPUT_BYTES - HEADER_LEN # 98,300 bytes

# 4. 网络配置
DEST_IP = "127.0.0.1" # 如果接收端在另一台电脑，请修改为那台电脑的 IP
DEST_PORT = 9999

# ==================== 视频编码管线 (CBR) ====================
class CBRCameraPipeline:
    def __init__(self, width=640, height=480, fps=12):
        # 使用 FFmpeg 进行 M-JPEG 编码，并控制码率
        # 目标是填满 7.7Mbps 的带宽，所以这里设置 maxrate 为 7000k
        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{width}x{height}', '-r', str(fps),
            '-i', '-', 
            '-c:v', 'mjpeg', 
            '-b:v', '7000k',        # 目标码率 7Mbps
            '-maxrate', '7000k',    # 严格限制最大码率
            '-bufsize', '3500k',    # 码率控制缓冲区
            '-threads', '4',        # 多核加速
            '-pix_fmt', 'yuvj420p', # 颜色空间转换加速
            '-f', 'mjpeg', '-'
        ]
        # 创建子进程
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.buffer = io.BytesIO()
        self.lock = threading.Lock()
        self.running = True
        
        # 启动后台读取线程
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        """后台线程：不断从 FFmpeg 读取压缩后的数据流存入 Buffer"""
        while self.running:
            data = self.proc.stdout.read(4096)
            if not data: break
            with self.lock: 
                self.buffer.seek(0, 2) # 移动到末尾
                self.buffer.write(data)

    def write(self, frame_bytes):
        """主线程调用：将原始图像写入 FFmpeg"""
        if self.proc.poll() is None:
            self.proc.stdin.write(frame_bytes)
            self.proc.stdin.flush()

    def pop_fixed_chunk(self, size):
        """核心逻辑：从 Buffer 头部切出固定长度的数据"""
        with self.lock:
            current_size = self.buffer.tell()
            if current_size < size:
                return None # 数据不够一个包，返回空
            
            # 1. 读取头部固定长度
            self.buffer.seek(0)
            chunk = self.buffer.read(size)
            
            # 2. 将剩余数据搬运到头部 (类似 Ring Buffer)
            remaining = self.buffer.read()
            self.buffer.seek(0)
            self.buffer.truncate()
            self.buffer.write(remaining)
            self.buffer.seek(0, 2) # 恢复指针到末尾
            
            return chunk

    def stop(self):
        self.running = False
        self.proc.terminate()

# ==================== 主逻辑 ====================
def run_tx_direct():
    print(f"--- 视频直连发射机 (Skip OFDM) ---")
    print(f"Payload Size: {VIDEO_PAYLOAD_SIZE} bytes")
    print(f"Total Packet: {LDPC_INPUT_BYTES} bytes (incl. Header)")
    
    # 1. 初始化网络连接
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    print(f"[*] 正在连接接收端 {DEST_IP}:{DEST_PORT} ...")
    while True:
        try:
            client.connect((DEST_IP, DEST_PORT))
            print("[*] 连接成功!")
            break
        except ConnectionRefusedError:
            time.sleep(1)
            print("... 等待接收端启动 ...")

    # 2. 初始化摄像头
    cap = cv2.VideoCapture(0)
    # 尝试设置分辨率 (视摄像头支持情况而定)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 12)

    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return

    # 3. 启动编码管线
    pipeline = CBRCameraPipeline(width=640, height=480, fps=12)
    
    packet_count = 0
    
    try:
        print("🚀 开始传输视频流...")
        while True:
            # A. 采集图像
            ret, frame = cap.read()
            if ret:
                # B. 送入编码器
                pipeline.write(frame.tobytes())
            
            # C. 尝试获取定长切片
            payload = pipeline.pop_fixed_chunk(VIDEO_PAYLOAD_SIZE)
            
            if payload:
                # D. 拼装包头并发送
                # 包结构: [SyncHeader 4B] + [VideoPayload 98300B]
                full_packet = SYNC_HEADER + payload
                
                try:
                    client.sendall(full_packet)
                    packet_count += 1
                    print(f"\r[TX] Sent Packet {packet_count} | Size: {len(full_packet)}", end="")
                except BrokenPipeError:
                    print("\n[-] 接收端断开连接")
                    break
            else:
                # 如果缓冲区数据不足，稍微等待一下，避免空转占用 CPU
                time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[TX] 停止发送")
    finally:
        pipeline.stop()
        cap.release()
        client.close()

if __name__ == "__main__":
    run_tx_direct()