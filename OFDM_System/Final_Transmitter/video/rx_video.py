import socket
import struct
import numpy as np
import cv2
import time

# ==================== 配置 ====================
# 必须与发射端完全一致
SYNC_HEADER = b'\xDE\xAD\xBE\xEF'
HEADER_LEN = len(SYNC_HEADER)

# 计算物理层容量 (与 TX 端一致)
M, K = 256, 256
NUM_CHUNKS = 12
LDPC_INPUT_BITS = NUM_CHUNKS * M * K  # 786432 bits
LDPC_INPUT_BYTES = LDPC_INPUT_BITS // 8 # 98304 bytes

# 有效视频载荷大小
VIDEO_PAYLOAD_SIZE = LDPC_INPUT_BYTES - HEADER_LEN 
# 完整包大小 (Header + Payload)
FULL_PACKET_SIZE = LDPC_INPUT_BYTES

# 网络配置
HOST_IP = "0.0.0.0"
HOST_PORT = 9999

def run_rx_server():
    print(f"--- 视频直连测试接收端 (Skip OFDM) ---")
    print(f"期望包大小: {FULL_PACKET_SIZE} 字节 (Header: {HEADER_LEN} + Payload: {VIDEO_PAYLOAD_SIZE})")
    
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind((HOST_IP, HOST_PORT))
    server.listen(1)
    
    print(f"[*] 监听端口 {HOST_PORT}, 等待 TX 连接...")
    conn, addr = server.accept()
    print(f"[*] 连接来自: {addr}")

    buffer = b""
    frame_count = 0
    
    # 视频解码缓冲区 (用于累积 M-JPEG 流)
    jpeg_buffer = b""
    
    try:
        while True:
            # 1. 接收数据
            # 为了防止粘包，每次尝试多读一点
            data = conn.recv(FULL_PACKET_SIZE * 2)
            if not data:
                print("[-] 连接断开")
                break
                
            buffer += data
            
            # 2. 寻找并处理包
            while len(buffer) >= FULL_PACKET_SIZE:
                # 寻找同步头
                header_idx = buffer.find(SYNC_HEADER)
                
                if header_idx == -1:
                    # 没找到头，保留最后几个字节防止头被截断，其余丢弃
                    buffer = buffer[-HEADER_LEN:]
                    continue
                
                # 如果头不在起始位置，丢弃前面的垃圾数据
                if header_idx > 0:
                    buffer = buffer[header_idx:]
                    
                # 再次检查长度
                if len(buffer) < FULL_PACKET_SIZE:
                    break # 数据不够一个包，继续接收
                
                # 3. 提取有效负载
                # 跳过 Header (4 bytes)
                payload = buffer[HEADER_LEN : FULL_PACKET_SIZE]
                
                # 从缓冲区移除已处理的数据
                buffer = buffer[FULL_PACKET_SIZE:]
                
                frame_count += 1
                
                # 4. 视频流重组与解码
                # 我们的 payload 是连续的 M-JPEG 字节流片段
                # M-JPEG 流中包含 SOI (FF D8) 和 EOI (FF D9) 标记
                jpeg_buffer += payload
                
                # 尝试寻找完整的 JPEG 帧 (FF D8 ... FF D9)
                start_idx = jpeg_buffer.find(b'\xff\xd8')
                end_idx = jpeg_buffer.find(b'\xff\xd9')
                
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    # 提取出一张完整的 JPEG
                    jpg_data = jpeg_buffer[start_idx : end_idx + 2]
                    
                    # 移动缓冲区指针
                    jpeg_buffer = jpeg_buffer[end_idx + 2:]
                    
                    # 解码
                    try:
                        nparr = np.frombuffer(jpg_data, np.uint8)
                        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        
                        if img is not None:
                            cv2.imshow('RX Video Stream', img)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                return
                            print(f"\r[RX] Decoded Frame {frame_count} | Buffer: {len(buffer)}", end="")
                        else:
                            print("\n[RX] Decode Warning: Bad JPEG data")
                            
                    except Exception as e:
                        print(f"\n[RX] Decode Error: {e}")

    except KeyboardInterrupt:
        print("\n[RX] 停止接收")
    finally:
        conn.close()
        server.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_rx_server()