import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time  # 引入时间模块

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization
    from pybind import ldpc_custom
except ImportError:
    print("❌ Error: Custom operators not found. Make sure .so files are compiled.")

# ==================== 配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
CORE_NUM = 8
BATCH_PER_CORE = 149

# 维度定义
OFDM_CAPACITY_BITS = 1573440  # 1192 * 220 * 6
LDPC_TOTAL_BITS    = 1572864  # 12 * 256 * 512 (3072行)
PADDING_BITS_LEN   = OFDM_CAPACITY_BITS - LDPC_TOTAL_BITS 

LDPC_K = 512
LDPC_N = 256 
LDPC_ROWS = 3072 
LDPC_ITER = 20

# 导频配置
PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128
QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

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

class CPUQAM64Demodulator:
    def __init__(self):
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.gray_map = np.array([
            [0,0,0], [0,0,1], [0,1,1], [0,1,0], 
            [1,1,0], [1,1,1], [1,0,1], [1,0,0]
        ], dtype=np.uint8)
        self.norm_factor = np.sqrt(42.0)

    def demodulate(self, xr_np, xi_np):
        r = xr_np * self.norm_factor
        i = xi_np * self.norm_factor
        idx_r = np.digitize(r, self.thresholds)
        idx_i = np.digitize(i, self.thresholds)
        bits_r = self.gray_map[idx_r]
        bits_i = self.gray_map[idx_i]
        bits = np.concatenate([bits_r, bits_i], axis=-1)
        return bits

def qam64_modulate_bits(bits_in):
    # 简化版调制，仅用于产生测试信号
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / np.sqrt(42.0)
    gray_decode_map = {0:0, 1:1, 3:2, 2:3, 6:4, 7:5, 5:6, 4:7}
    num_symbols = bits_in.size // 6
    bits_reshaped = bits_in.reshape(num_symbols, 6)
    bits_i = bits_reshaped[:, :3]
    bits_q = bits_reshaped[:, 3:]
    val_i = bits_i[:,0]*4 + bits_i[:,1]*2 + bits_i[:,2]
    val_q = bits_q[:,0]*4 + bits_q[:,1]*2 + bits_q[:,2]
    idx_i = np.array([gray_decode_map[v] for v in val_i])
    idx_q = np.array([gray_decode_map[v] for v in val_q])
    symbols = levels[idx_i] + 1j * levels[idx_q]
    return symbols.astype(np.complex64)

def get_subcarrier_indices():
    pilots_visual = sorted([VISUAL_CENTER - x for x in PILOT_OFFSETS] + 
                          [VISUAL_CENTER + x for x in PILOT_OFFSETS])
    dc_indices = list(range(125, 132))
    guard_left = list(range(0, 7))
    guard_right = list(range(250, 256))
    all_excluded = set(pilots_visual + dc_indices + guard_left + guard_right)
    data_indices = [i for i in range(N_FFT) if i not in all_excluded]
    return pilots_visual, data_indices

PILOT_INDICES, DATA_INDICES = get_subcarrier_indices()
NUM_DATA_CARRIERS = len(DATA_INDICES)

# ==================== 主测试流程 ====================
def run_scan():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n{'='*90}")
    print(f"🚀 Performance Test: RX Full Pipeline (LS->ZF->QAM->LDPC)")
    print(f"{'='*90}")
    
    # ==================== 0. 准备静态资源 (Setup) ====================
    # 这些是系统启动时加载一次的资源，不计入运行时间
    
    # 加载 H 矩阵 (常驻 NPU)
    h_matrix = load_bin_data("./input/LDPC_H_Matrix.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    if h_matrix is None:
        print("❌ input/LDPC_H_Matrix.bin missing!")
        return
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
    
    # 加载 LS 插值矩阵 (常驻 NPU)
    if not os.path.exists("./input/LS_x2.bin"):
        print("❌ input/LS_x2.bin missing!")
        return
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()

    # 加载/生成发射数据 (用于生成 RX 信号源)
    tx_valid_bits = load_bin_data("./input/LDPC_input.bin", (LDPC_TOTAL_BITS,), dtype=np.int8)
    if tx_valid_bits is None:
        tx_valid_bits = np.random.randint(0, 2, LDPC_TOTAL_BITS, dtype=np.int8) # Fallback
        
    padding = np.zeros(PADDING_BITS_LEN, dtype=np.int8)
    tx_bits_padded = np.concatenate([tx_valid_bits, padding])
    x_data_symbols = qam64_modulate_bits(tx_bits_padded).reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
    
    x_tx = np.zeros((BATCH_SIZE, N_FFT), dtype=np.complex64)
    x_tx[:, DATA_INDICES] = x_data_symbols
    for i, pilot_idx in enumerate(PILOT_INDICES):
        x_tx[:, pilot_idx] = QPSK_PILOT_VALUES[i]

    # 生成模拟接收信号 (y_rx)
    # 我们假设接收到的信号在频域，这一步代表 ADC+FFT 后的结果
    N_TAPS = 2
    h_time = (np.random.randn(BATCH_SIZE, N_TAPS) + 1j * np.random.randn(BATCH_SIZE, N_TAPS)).astype(np.complex64)
    h_time[:, 0] += 50.0 + 0j 
    h_true = np.fft.fft(h_time, n=N_FFT, axis=1).astype(np.complex64)
    y_rx = h_true * x_tx # 这是我们要处理的每一帧的输入源
    
    # 预先提取导频部分 (模拟从总线上拿到数据)
    p_rx = y_rx[:, PILOT_INDICES]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    
    # 预先提取 Y 的实部虚部 (模拟数据准备)
    y_r_np = np.ascontiguousarray(y_rx.real)
    y_i_np = np.ascontiguousarray(y_rx.imag)

    # 实例化解调器
    demodulator = CPUQAM64Demodulator()
    ls_est_op = LSEstimator(batch_size=BATCH_SIZE) # 实例化算子类

    # ==================== 1. 预热 (Warm-up) ====================
    WARMUP_LOOPS = 5
    print(f"\n🔥 Warming up NPU ({WARMUP_LOOPS} runs)...")
    
    for _ in range(WARMUP_LOOPS):
        # 完整跑一遍流程，但不计时
        # 1. LS Input
        p_npu = torch.from_numpy(p_comb).npu().half()
        h_combined = ls_est_op.run(p_npu, m_npu)
        
        # 2. ZF Input
        h_r_npu = h_combined[:, :256]
        h_i_npu = h_combined[:, 256:]
        y_r_npu = torch.from_numpy(y_r_np).npu().half()
        y_i_npu = torch.from_numpy(y_i_np).npu().half()
        
        # 3. ZF Exec
        xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
        
        # 4. Device -> Host (Data Extraction)
        xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
        xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]
        
        # 5. QAM Demod (CPU)
        rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
        rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS] # De-padding
        
        # 6. Host -> Device (LDPC Input)
        rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_K)).to("npu:0").to(torch.uint8)
        
        # 7. LDPC Exec
        ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu, LDPC_ITER)
        
        # 8. Device -> Host (Output Readout - Optional but realistic)
        _ = rx_tensor.cpu()

    # ==================== 2. 正式压测 (Benchmarking) ====================
    TEST_LOOPS = 100
    print(f"\n⚡ Starting Benchmark ({TEST_LOOPS} loops)...")
    print(f"   Includes: Host->Device copy, LS, ZF, Device->Host copy, QAM(CPU), LDPC Input Copy, LDPC")

    # 强制同步，确保前面所有操作完成
    torch.npu.synchronize()
    start_time = time.perf_counter() # 使用高精度计时器

    for i in range(TEST_LOOPS):
        # ------------------- 计时开始区域 -------------------
        
        # Step 1: 导频数据搬运 (Host -> NPU) [模拟每一帧新数据到达]
        p_npu = torch.from_numpy(p_comb).npu().half()
        
        # Step 2: LS 信道估计
        h_combined = ls_est_op.run(p_npu, m_npu)
        
        # Step 3: 准备 ZF 数据
        h_r_npu = h_combined[:, :256]
        h_i_npu = h_combined[:, 256:]
        # 接收信号数据搬运 (Host -> NPU) [模拟每一帧新数据到达]
        y_r_npu = torch.from_numpy(y_r_np).npu().half()
        y_i_npu = torch.from_numpy(y_i_np).npu().half()
        
        # Step 4: ZF 均衡
        xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
        
        # Step 5: 均衡后数据回传 (NPU -> Host) [这是目前的大瓶颈]
        xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
        xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]
        
        # Step 6: QAM 解调 (CPU 计算)
        rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
        
        # Step 7: 去补零 (CPU)
        rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
        
        # Step 8: LDPC 输入搬运 (Host -> NPU)
        rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_K)).to("npu:0").to(torch.uint8)
        
        # Step 9: LDPC 解码
        ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu, LDPC_ITER)
        
        # Step 10: (可选) 结果回读，如果你需要把结果给下一级应用，这行不能省
        # 如果不需要回读，可以注释掉这行以测试纯处理能力
        # _ = rx_tensor.cpu() 
        
        # ------------------- 计时结束区域 -------------------

    # 强制同步，等待 NPU 上最后一个任务完成
    torch.npu.synchronize()
    end_time = time.perf_counter()

    # ==================== 3. 结果统计 ====================
    total_time_ms = (end_time - start_time) * 1000
    avg_latency = total_time_ms / TEST_LOOPS
    
    total_data_bits = LDPC_TOTAL_BITS * TEST_LOOPS
    throughput_mbps = (total_data_bits / (total_time_ms / 1000)) / 1e6
    
    print(f"\n{'='*90}")
    print(f"📊 Benchmark Results (Average of {TEST_LOOPS} runs)")
    print(f"{'='*90}")
    print(f"  Total Time:       {total_time_ms:.2f} ms")
    print(f"  Avg Latency:      {avg_latency:.3f} ms / frame")
    print(f"  Frame Size:       {LDPC_TOTAL_BITS / 8 / 1024:.2f} KB (Data only)")
    print(f"  Throughput:       {throughput_mbps:.2f} Mbps")
    print(f"{'='*90}")
    
    if throughput_mbps < 50:
        print("\n💡 分析:")
        print("   吞吐量受限于 CPU <-> NPU 的频繁交互。")
        print("   关键路径: ZF(NPU) -> numpy(CPU) -> QAM(CPU) -> Tensor(NPU) -> LDPC(NPU)")
        print("   建议: 将 QAM 解调移至 NPU 或使用 PyTorch 操作在 NPU 上实现，以避免回传。")

if __name__ == "__main__":
    run_scan()