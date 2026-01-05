import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import uhd
import matplotlib.pyplot as plt

# 引用算子模块 (已移除 LDPC)
sys.path.append(os.getcwd())
try:
    # [修改] 移除了 ldpc_custom，因为我们只做解调验证
    pass 
except ImportError:
    pass

# ==================== 全局配置 ====================
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220 
LDPC_TOTAL_BITS = 1572864 
# [注意] 下面这些参数主要用于切片，保持不变
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072

# USRP 配置
USRP_ADDR = "addr=192.168.10.3"
RX_GAIN   = 0
RX_FREQ   = 2.45e9
RX_RATE   = 10e6
RX_ANT    = "RX2"

# 调试配置
PLOT_DIR = "./output/rx_debug_plots"
if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

# [修改] 对比文件改为发射端保存的编码后数据
FILE_TX_DEBUG_BITS = "debug_tx_encoded_bits.npy"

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

# ==================== RX 系统核心类 ====================
class RXSystem:
    def __init__(self):
        self.demodulator = CPUQAM64Demodulator()
        self.tx_encoded_bits = None
        self.frame_len = BATCH_SIZE * NUM_DATA_CARRIERS
        
        self._init_hardware()
        self._load_resources()

    def _init_hardware(self):
        acl.init()
        torch.npu.set_device(0)
        print("[Init] Hardware initialized.")

    def _load_resources(self):
        # [修改] 加载 debug_tx_encoded_bits.npy 作为 Golden Data
        if os.path.exists(FILE_TX_DEBUG_BITS):
            try:
                print(f"[Init] Loading reference encoded bits from {FILE_TX_DEBUG_BITS}...")
                self.tx_encoded_bits = np.load(FILE_TX_DEBUG_BITS).flatten()
                
                # 简单校验
                if self.tx_encoded_bits.size != LDPC_TOTAL_BITS:
                    print(f"⚠️ Warning: Reference bits size {self.tx_encoded_bits.size} != Expected {LDPC_TOTAL_BITS}")
            except Exception as e:
                print(f"❌ Error loading reference bits: {e}")
                sys.exit(1)
        else:
            print(f"❌ Error: Reference file {FILE_TX_DEBUG_BITS} not found!")
            print("Please run the transmitter code first to generate this file.")
            sys.exit(1)

    def process_frame(self, rx_raw_data, frame_idx):
        t_start = time.perf_counter()

        if rx_raw_data.size != self.frame_len:
            rx_raw_data = rx_raw_data.flatten()[:self.frame_len]
        
        zf_out_data = rx_raw_data.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
        
        # 1. Scaling Correction (*2.0)
        zf_out_data = zf_out_data * 2.0
        
        # 2. Demodulation
        xr = zf_out_data.real
        xi = zf_out_data.imag
        rx_bits_matrix = self.demodulator.demodulate(xr, xi)
        
        # 3. Flatten
        rx_bits_raw = rx_bits_matrix.flatten() 
        rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]

        # =======================================================
        # 4. LDPC Decoding (已移除)
        # =======================================================
        # 原步骤4已删除
        
        # =======================================================
        # 5. BER Calculation (改为直接对比编码比特)
        # =======================================================
        ber = -1.0
        errors = 0
        
        if self.tx_encoded_bits is not None:
            # 确保长度一致
            cmp_len = min(self.tx_encoded_bits.size, rx_bits_valid.size)
            
            # 计算误码 (Pre-LDPC BER)
            # 注意类型一致性，通常两者都是 int8/uint8
            errors = np.count_nonzero(self.tx_encoded_bits[:cmp_len] != rx_bits_valid[:cmp_len])
            ber = errors / cmp_len

        t_cost = (time.perf_counter() - t_start) * 1000
        return ber, errors, t_cost

    def warmup(self, count=20):
        print(f"\n[System] Warming up ({count} iterations)...")
        dummy_data = (np.random.randn(self.frame_len) + 1j * np.random.randn(self.frame_len)).astype(np.complex64)
        for i in range(count):
            self.process_frame(dummy_data, 9999) 
        print("[System] Warmup Complete.\n")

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
        
        print("\n🚀 [System] Starting Real-time Reception (No LDPC Decoding)...")
        print(f"Comparing against: {FILE_TX_DEBUG_BITS}")
        print(f"{'Frame':<6} | {'Proc Time':<12} | {'Raw BER':<12} | {'Errors':<10} | {'Status'}")
        print("-" * 65)

        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        streamer.issue_stream_cmd(stream_cmd)
        
        frame_count = 0
        
        while True:
            # 接收一帧
            for n in range(frame_len // buffer_len):
                streamer.recv(rx_buffer, md, 2.0)
                if md.error_code != uhd.types.RXMetadataErrorCode.none:
                    print(f"Rx Error: {md.error_code}")
                    break
                full_frame_buffer[n*buffer_len : (n+1)*buffer_len] = rx_buffer[0]
            
            frame_count += 1
            
            # 处理一帧
            ber, errs, t_proc = rx_sys.process_frame(full_frame_buffer, frame_count)
            
            status = "✅ PASS" if errs == 0 else "❌ FAIL"
            # 稍微调整了打印格式，BER 精度提高以便观察
            print(f"{frame_count:<6} | {t_proc:.2f} ms    | {ber:.6f}      | {errs:<10} | {status}")

    except KeyboardInterrupt:
        print("\n[System] Stopping...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")

if __name__ == "__main__":
    main()