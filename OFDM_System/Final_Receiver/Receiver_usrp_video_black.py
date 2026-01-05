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
import ctypes
import gc  # 垃圾回收

sys.path.append(os.getcwd())
try:
    from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
# 1. 物理层参数
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220
QAM_BITS = 6
OFDM_CAPACITY_BITS = BATCH_SIZE * NUM_DATA_CARRIERS * QAM_BITS 
OFDM_CAPACITY_BYTES = OFDM_CAPACITY_BITS // 8 

# 2. LDPC 参数
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
BATCH_SIZE_LDPC = NUM_CHUNKS * M 
LDPC_N = N 
LDPC_K = K 
LDPC_K_INFO = 252

LDPC_CODED_BITS = BATCH_SIZE_LDPC * LDPC_N 

# 3. 图像参数 (178x178)
IMG_W = 178
IMG_H = 178
IMG_SIZE = 31684 
FRAMES_PER_PACKET = 3 

FILE_H_MATRIX = "./input/matrix_H_1227.bin"

# USRP 配置
USRP_ADDR = "addr=192.168.10.3"
RX_GAIN   = 37.5
RX_FREQ   = 2.45e9
RX_RATE   = 10e6
RX_ANT    = "RX2"

np.random.seed(42)
SCRAMBLE_MASK = np.random.randint(0, 256, size=FRAMES_PER_PACKET * IMG_SIZE, dtype=np.uint8)

# ==================== YOLO 配置 (保持不变) ====================
MODEL_PATH = "./person_yolo11n.om"
CONF_THRESH = 0.25
IOU_THRESH = 0.45
ACL_MEM_MALLOC_NORMAL_ONLY = 0
ACL_MEMCPY_HOST_TO_DEVICE = 0
ACL_MEMCPY_DEVICE_TO_HOST = 1
ACL_SUCCESS = 0

def check_ret(msg, ret):
    if ret != ACL_SUCCESS:
        raise RuntimeError(f"{msg} failed ret={ret}")

class YoloDetector:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model_id = None
        self.context = None
        self.stream = None
        self._init_resource()

    def _init_resource(self):
        ret = acl.rt.set_device(0); check_ret("acl.rt.set_device", ret)
        self.context, ret = acl.rt.create_context(0); check_ret("acl.rt.create_context", ret)
        self.stream, ret = acl.rt.create_stream(); check_ret("acl.rt.create_stream", ret)
        
        self.model_id, ret = acl.mdl.load_from_file(self.model_path); check_ret("acl.mdl.load_from_file", ret)
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id); check_ret("acl.mdl.get_desc", ret)
        
        input_shape = (1, 3, 640, 640)
        input_size = int(np.prod(input_shape) * 4) 
        self.input_dev, ret = acl.rt.malloc(input_size, ACL_MEM_MALLOC_NORMAL_ONLY); check_ret("malloc input", ret)
        self.input_buf = acl.create_data_buffer(self.input_dev, input_size)
        self.input_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(self.input_ds, self.input_buf)
        self.input_size = input_size

        out_num = acl.mdl.get_num_outputs(self.model_desc)
        self.output_ds = acl.mdl.create_dataset()
        self.out_devs = []
        self.out_sizes = []
        self.out_bufs = []
        for i in range(out_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            dev, ret = acl.rt.malloc(size, ACL_MEM_MALLOC_NORMAL_ONLY); check_ret("malloc output", ret)
            buf = acl.create_data_buffer(dev, size)
            acl.mdl.add_dataset_buffer(self.output_ds, buf)
            self.out_devs.append(dev)
            self.out_sizes.append(size)
            self.out_bufs.append(buf)

    def preprocess(self, img_bgr):
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = img.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0
        return img.copy() 

    def postprocess(self, pred):
        arr = pred[0]
        if arr.ndim == 3 and arr.shape[0] == 1: arr = arr.squeeze(0)
        if arr.shape == (5, 8400): arr = arr.transpose(1, 0)
        
        conf_mask = arr[:, 4] > CONF_THRESH
        detections = []
        for i in range(arr.shape[0]):
            if not conf_mask[i]: continue
            cx, cy, w, h = arr[i, :4]
            conf = arr[i, 4]
            x1 = int(cx - w/2); y1 = int(cy - h/2)
            x2 = int(cx + w/2); y2 = int(cy + h/2)
            detections.append([x1, y1, x2, y2, float(conf), 0])
        
        boxes = [d[:4] for d in detections]
        scores = [d[4] for d in detections]
        indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESH, IOU_THRESH)
        
        if len(indices) == 0: return []
        if isinstance(indices, np.ndarray): indices = indices.flatten()
        else: indices = [i[0] if isinstance(i, (list, tuple, np.ndarray)) else i for i in indices]
        return [detections[i] for i in indices]

    def draw_boxes(self, img, detections):
        for det in detections:
            x1, y1, x2, y2, score, cls_id = det
            label = f"person {score:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return img

    def infer(self, img_bgr):
        host_x = self.preprocess(img_bgr)
        input_ptr = acl.util.bytes_to_ptr(host_x.tobytes())
        acl.rt.memcpy(self.input_dev, self.input_size, input_ptr, self.input_size, ACL_MEMCPY_HOST_TO_DEVICE)
        ret = acl.mdl.execute(self.model_id, self.input_ds, self.output_ds); check_ret("execute", ret)
        
        out_size = self.out_sizes[0]
        host_out_buf = ctypes.create_string_buffer(out_size)
        host_out_ptr = ctypes.addressof(host_out_buf)
        acl.rt.memcpy(host_out_ptr, out_size, self.out_devs[0], out_size, ACL_MEMCPY_DEVICE_TO_HOST)
        
        host_out_bytes = acl.util.ptr_to_bytes(host_out_ptr, out_size)
        host_out = np.frombuffer(host_out_bytes, dtype=np.float32).reshape(1, 5, 8400)
        detections = self.postprocess(host_out)
        return detections

    def release(self):
        acl.rt.free(self.input_dev)
        for dev in self.out_devs: acl.rt.free(dev)
        acl.mdl.unload(self.model_id)
        acl.rt.destroy_stream(self.stream)
        acl.rt.destroy_context(self.context)

# ==================== 显示线程 ====================
class Visualizer(threading.Thread):
    def __init__(self, window_name="YOLO Result"):
        super().__init__(daemon=True)
        self.window_name = window_name
        self.queue = queue.Queue(maxsize=100)
        self.running = True
        
        # 【修改1】适应新的 10 FPS (0.3s 发 3 帧)
        # 1000ms / 10帧 = 100ms
        self.frame_delay = 100 
        self.start()

    def update(self, frames_list):
        if not self.running: return
        for f in frames_list:
            if self.queue.full():
                try: self.queue.get_nowait()
                except queue.Empty: pass
            self.queue.put(f)

    def run(self):
        while self.running:
            if self.queue.empty():
                time.sleep(0.01)
                continue
            
            img_bgr = self.queue.get()
            try:
                cv2.imshow(self.window_name, img_bgr)
                if cv2.waitKey(self.frame_delay) & 0xFF == ord('q'):
                    self.running = False
                    os._exit(0)
            except Exception as e:
                print(f"[Vis Error] {e}")
        cv2.destroyAllWindows()

# ==================== RX 系统 ====================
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

class RXSystem:
    def __init__(self):
        self.demodulator = CPUQAM64Demodulator()
        self.frame_len = BATCH_SIZE * NUM_DATA_CARRIERS
        self.h_matrix_npu = None
        self._init_hardware()
        self._load_resources()

    def _init_hardware(self):
        try: acl.init()
        except Exception: pass
        torch.npu.set_device(0)
        print("[Init] RX Hardware initialized.")

    def _load_resources(self):
        print(f"[Init] Loading Matrix H from {FILE_H_MATRIX}...")
        if not os.path.exists(FILE_H_MATRIX):
            raise RuntimeError(f"Matrix file not found: {FILE_H_MATRIX}")
        h_matrix = np.fromfile(FILE_H_MATRIX, dtype=np.int8).reshape(LDPC_K, LDPC_N)
        self.h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")

    def process_frame(self, rx_raw_data):
        t_start = time.perf_counter()
        if rx_raw_data.size != self.frame_len:
            rx_raw_data = rx_raw_data.flatten()[:self.frame_len]
        
        zf_out_data = rx_raw_data.reshape(BATCH_SIZE, NUM_DATA_CARRIERS) * 2.0
        xr = zf_out_data.real
        xi = zf_out_data.imag
        rx_bits_raw = self.demodulator.demodulate(xr, xi).flatten()
        
        rx_bits_interleaved = rx_bits_raw[:LDPC_CODED_BITS]
        
        rx_transposed = rx_bits_interleaved.reshape(LDPC_N, BATCH_SIZE_LDPC)
        rx_bits_valid = rx_transposed.T.flatten() 
        
        rx_tensor = torch.from_numpy(rx_bits_valid.reshape(BATCH_SIZE_LDPC, LDPC_N)).to("npu:0").to(torch.uint8)
        ldpc_custom.run_ldpc_decode(rx_tensor, self.h_matrix_npu)
        
        decoded_bits_all = rx_tensor.cpu().numpy()
        decoded_bits_all[:,1] = decoded_bits_all[:,502] 
        decoded_info_bits = decoded_bits_all[:, :LDPC_K_INFO].flatten()
        
        video_bytes = np.packbits(decoded_info_bits.astype(np.uint8)).tobytes()
        t_cost = (time.perf_counter() - t_start) * 1000
        return video_bytes, t_cost

    def warmup(self, count=20):
        print(f"\n[System] Warming up ({count} iterations)...")
        dummy = (np.random.randn(self.frame_len) + 1j * np.random.randn(self.frame_len)).astype(np.complex64)
        for i in range(count): self.process_frame(dummy)
        print("[System] Warmup Complete.\n")

# ==================== 缓冲区清空函数 ====================
def flush_usrp_buffer(streamer, rx_buffer, md):
    dropped = 0
    while True:
        streamer.recv(rx_buffer, md, 0.0)
        if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
            break
        dropped += 1
        if dropped > 50000: break
    return dropped

# ==================== 主程序 ====================
def main():
    rx_sys = RXSystem()
    rx_sys.warmup(20)
    
    print("[YOLO] Loading model...")
    yolo = YoloDetector(MODEL_PATH)
    print("[YOLO] Model loaded.")

    visualizer = Visualizer(window_name="YOLO Detection (RX)")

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
        
        print(f"\n🚀 [System] RX Started (10 FPS).")
        
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        streamer.issue_stream_cmd(stream_cmd)

        # 【1. Start-up Flush】(我把它取消注释了，因为这是解决启动时延的关键)
        print("Initial flushing...")
        time.sleep(0.1)
        dropped_init = flush_usrp_buffer(streamer, rx_buffer, md)
        print(f"✅ Initial Flush Done (Dropped {dropped_init}).")
        
        frame_count = 0
        payload_size = FRAMES_PER_PACKET * IMG_SIZE 
        
        while True:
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

            video_bytes, t_proc = rx_sys.process_frame(full_frame_buffer)
            
            if payload_size <= len(video_bytes):
                scrambled_np = np.frombuffer(video_bytes[0:payload_size], dtype=np.uint8)
                descrambled_np = np.bitwise_xor(scrambled_np, SCRAMBLE_MASK)
                
                frames_to_show = []
                current_packet_detections = []
                
                for i in range(FRAMES_PER_PACKET):
                    f_start = i * IMG_SIZE
                    f_end = f_start + IMG_SIZE
                    
                    img_raw = descrambled_np[f_start : f_end].reshape((IMG_H, IMG_W))
                    
                    img_resized = cv2.resize(img_raw, (640, 640), interpolation=cv2.INTER_LINEAR)
                    img_bgr = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2BGR)
                    
                    if i == 0:
                        t_yolo_start = time.perf_counter()
                        current_packet_detections = yolo.infer(img_bgr)
                        t_yolo = (time.perf_counter() - t_yolo_start) * 1000
                        if frame_count % 10 == 0:
                            print(f"Frame {frame_count} | Proc: {t_proc:.1f}ms | YOLO: {t_yolo:.1f}ms | Obj: {len(current_packet_detections)}")
                    
                    if len(current_packet_detections) > 0:
                        img_bgr = yolo.draw_boxes(img_bgr, current_packet_detections)
                    
                    frames_to_show.append(img_bgr)
                
                visualizer.update(frames_to_show)

            # 【2. Periodic Flush】(同样取消注释并调整参数)
            # 60s / 0.3s = 200 帧
            if frame_count % 200 == 0:
                dropped = flush_usrp_buffer(streamer, rx_buffer, md)
                gc.collect() 
                print(f"  [Maintenance] Flushed {dropped} packets. GC collected.")

    except KeyboardInterrupt:
        print("\n[System] Stopping...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    finally:
        yolo.release()
        try: acl.finalize()
        except: pass

if __name__ == "__main__":
    main()