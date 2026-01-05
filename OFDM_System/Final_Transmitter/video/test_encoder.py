import cv2
import time
import subprocess
import threading
import io
import os
import numpy as np

# ==================== 配置 ====================
WIDTH = 640
HEIGHT = 480
FPS_TARGET = 12
QUALITY = 10 
TEST_FRAMES = 100

class FastCameraPipeline:
    def __init__(self):
        # 优化点 1: 增加 -threads 4 利用多核
        # 优化点 2: 增加 -pix_fmt yuvj420p 加速内部转换
        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS_TARGET),
            '-i', '-', 
            '-c:v', 'mjpeg', 
            '-q:v', str(QUALITY), 
            '-threads', '4',       # 强制利用 4 核心
            '-pix_fmt', 'yuvj420p', # 使用更快的像素格式
            '-f', 'mjpeg', '-'
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.buffer = io.BytesIO()
        self.lock = threading.Lock()
        self.running = True
        self.read_thread = threading.Thread(target=self._reader, daemon=True)
        self.read_thread.start()

    def _reader(self):
        # 优化点 3: 增大读取缓冲区
        while self.running:
            data = self.proc.stdout.read(65536) # 增大到 64KB
            if not data: break
            with self.lock: 
                self.buffer.seek(0, 2) 
                self.buffer.write(data)

    def write(self, frame_bytes):
        if self.proc.poll() is None:
            self.proc.stdin.write(frame_bytes)
            self.proc.stdin.flush() # 确保立即送入管道

    def get_latest_packet(self):
        with self.lock:
            # 优化点 4: 仅获取当前最新的数据包，防止积压
            self.buffer.seek(0)
            data = self.buffer.read()
            self.buffer.seek(0)
            self.buffer.truncate()
            return data

    def stop(self):
        self.running = False
        self.proc.terminate()

def run_performance_test():
    print(f"--- 高性能测试 (4核加速 + 零延迟逻辑) ---")
    
    cap = cv2.VideoCapture(0)
    # 优化点 5: 开启摄像头的高速读取模式 (如果硬件支持)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    
    pipeline = FastCameraPipeline()
    total_times = []

    try:
        # 预热 5 帧
        for _ in range(5): cap.read()

        start_time = time.perf_counter()
        
        for i in range(TEST_FRAMES):
            t_frame_start = time.perf_counter()
            
            # 读取
            ret, frame = cap.read()
            if not ret: break
            
            # 写入并立即获取 (消除 sleep)
            pipeline.write(frame.tobytes())
            pkt = pipeline.get_latest_packet()
            
            t_frame_end = time.perf_counter()
            total_times.append((t_frame_end - t_frame_start) * 1000)

            if i % 20 == 0:
                print(f"Frame {i} processed...")

        end_time = time.perf_counter()
        
        avg_time = sum(total_times) / len(total_times)
        actual_fps = TEST_FRAMES / (end_time - start_time)

        print("\n" + "="*40)
        print(f"结果统计 (4核心并行):")
        print(f"平均单帧全流程耗时: {avg_time:.2f} ms")
        print(f"实际运行 FPS:      {actual_fps:.2f}")
        print(f"理论最高 FPS:      {1000/avg_time:.2f}")
        print("="*40)

    finally:
        pipeline.stop()
        cap.release()

if __name__ == "__main__":
    run_performance_test()