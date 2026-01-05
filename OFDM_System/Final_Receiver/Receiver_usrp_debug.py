import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import uhd
import scipy.io as sio
import matplotlib.pyplot as plt

# 引用算子模块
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
RX_GAIN   = 37.5
RX_FREQ   = 2.45e9
RX_RATE   = 10e6
RX_ANT    = "RX2"

# 调试配置
DEBUG_PLOT_COUNT = 20
PLOT_DIR = "./output/rx_debug_plots"
if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

FILE_GOLDEN_BITS = "./input/x1_gm.bin"
FILE_H_MATRIX = "./input/matrix_H_1227.bin"
FILE_TX_DEBUG_BITS = "debug_tx_encoded_bits.npy"  # [新增] 发射端保存的对比文件路径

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

# ==================== 辅助函数 ====================
def load_bin_data(path, shape, dtype=np.int8):
    if not os.path.exists(path):
        return None
    raw = np.fromfile(path, dtype=dtype)
    expected = np.prod(shape)
    if raw.size < expected:
        repeats = int(np.ceil(expected / raw.size))
        raw = np.tile(raw, repeats)[:expected]
    elif raw.size > expected:
        raw = raw[:expected]
    return raw.reshape(shape)

# ==================== RX 系统核心类 ====================
class RXSystem:
    def __init__(self):
        self.demodulator = CPUQAM64Demodulator()
        self.h_matrix_npu = None
        self.golden_bits = None
        self.tx_encoded_bits = None # [新增] 用于存储发射端发来的LDPC编码后数据
        self.frame_len = BATCH_SIZE * NUM_DATA_CARRIERS
        
        self._init_hardware()
        self._load_resources()

    def _init_hardware(self):
        acl.init()
        torch.npu.set_device(0)
        print("[Init] Hardware initialized.")

    def _load_resources(self):
        # 1. 加载 H 矩阵
        if os.path.exists(FILE_H_MATRIX):
            h_matrix = load_bin_data(FILE_H_MATRIX, (LDPC_K, LDPC_N), dtype=np.int8)
            self.h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
        else:
            print(f"❌ Error: H Matrix not found at {FILE_H_MATRIX}")
            sys.exit(1)

        # 2. 加载 Golden Bits (最终 BER 对比用)
        if os.path.exists(FILE_GOLDEN_BITS):
            raw_input = np.fromfile(FILE_GOLDEN_BITS, dtype=np.int8)
            total_info_bits = LDPC_ROWS * LDPC_K
            repeats = int(np.ceil(total_info_bits / raw_input.size))
            self.golden_bits = np.tile(raw_input, repeats)[:total_info_bits]

        # 3. [新增] 加载发射端保存的 LDPC 编码后数据 (Pre-LDPC BER 对比用)
        if os.path.exists(FILE_TX_DEBUG_BITS):
            try:
                self.tx_encoded_bits = np.load(FILE_TX_DEBUG_BITS)
                print(f"[Init] Loaded TX Debug Bits for Pre-LDPC BER check. Shape: {self.tx_encoded_bits.shape}")
            except Exception as e:
                print(f"[Init] ⚠️ Failed to load {FILE_TX_DEBUG_BITS}: {e}")
                self.tx_encoded_bits = None
        else:
            print(f"[Init] ⚠️ Warning: {FILE_TX_DEBUG_BITS} not found. Pre-LDPC BER will be skipped.")

    def save_debug_plot(self, xr, xi, frame_idx, ber, power):
        """保存星座图，不显示"""
        plt.figure(figsize=(8, 8))
        step = 5 
        plt.scatter(xr.flatten()[::step], xi.flatten()[::step], s=2, c='royalblue', alpha=0.5, label='Rx')
        
        norm_factor = np.sqrt(42.0)
        levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / norm_factor
        gx, gy = np.meshgrid(levels, levels)
        plt.scatter(gx.flatten(), gy.flatten(), s=50, c='red', marker='x', label='Ideal')
        
        plt.title(f"Frame {frame_idx} | BER: {ber:.4f} | Pwr: {power:.4f}")
        plt.xlim(-1.5, 1.5); plt.ylim(-1.5, 1.5)
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(PLOT_DIR, f"frame_{frame_idx:03d}.png")
        plt.savefig(save_path, dpi=80) 
        plt.close()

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
        
        # 3. Flatten (Current: C-Order)
        rx_bits_raw = rx_bits_matrix.flatten() 
        rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]

        # =======================================================
        # [新增] Pre-LDPC BER Calculation (内存对比，无IO)
        # =======================================================
        pre_ldpc_ber = -1.0
        if self.tx_encoded_bits is not None:
            # 确保长度一致进行切片 (处理可能存在的尾部差异)
            cmp_len = min(self.tx_encoded_bits.size, rx_bits_valid.size)
            # 计算误码数
            diff_count = np.count_nonzero(self.tx_encoded_bits[:cmp_len] != rx_bits_valid[:cmp_len])
            pre_ldpc_ber = diff_count / cmp_len
        # =======================================================

        # 4. LDPC Decoding
        rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_N)).to("npu:0").to(torch.uint8)
        ldpc_custom.run_ldpc_decode(rx_tensor, self.h_matrix_npu)
        
        decoded_bits_all = rx_tensor.cpu().numpy()
        decoded_bits_all[:,1] = decoded_bits_all[:,502] 
        decoded_info_bits = decoded_bits_all[:, :LDPC_K].flatten()
        
        t_cost = (time.perf_counter() - t_start) * 1000

        # 5. BER Calculation (Post-LDPC)
        ber = -1.0
        errors = 0
        if self.golden_bits is not None:
            errors = np.sum(decoded_info_bits != self.golden_bits)
            ber = errors / self.golden_bits.size

        # 返回值增加了 pre_ldpc_ber
        return ber, errors, t_cost, pre_ldpc_ber

    def warmup(self, count=20):
        print(f"\n[System] Warming up NPU ({count} iterations)...")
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
        
        print("\n🚀 [System] Starting Real-time Reception...")
        print(f"Check {PLOT_DIR} for constellation plots.")
        # 更新表头，增加 Pre-LDPC 列
        print(f"{'Frame':<6} | {'Proc Time':<10} | {'Pre-LDPC':<10} | {'Post-LDPC':<10} | {'Errors':<8} | {'Status'}")
        print("-" * 80)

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
            # 获取 4 个返回值
            ber, errs, t_proc, pre_ber = rx_sys.process_frame(full_frame_buffer, frame_count)
            
            status = "✅" if errs == 0 else "❌"
            
            # 格式化输出
            # pre_ber_str: 如果是 -1 说明没加载文件
            pre_ber_str = f"{pre_ber:.5f}" if pre_ber >= 0 else "N/A"
            
            print(f"{frame_count:<6} | {t_proc:.2f} ms   | {pre_ber_str:<10} | {ber:.8f}   | {errs:<8} | {status}")

    except KeyboardInterrupt:
        print("\n[System] Stopping...")
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")

if __name__ == "__main__":
    main()