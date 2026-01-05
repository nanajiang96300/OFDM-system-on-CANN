import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization
    from pybind import ldpc_custom
except ImportError:
    print("❌ Error: Custom operators not found.")

# ==================== 配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
LDPC_TOTAL_BITS = 1572864
LDPC_K = 512
LDPC_N = 256 
LDPC_ROWS = 3072 
LDPC_ITER = 20

# 导频参数
PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128
QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

# ==================== 计时辅助类 ====================
class StepProfiler:
    def __init__(self):
        self.stats = {}
        self.current_start = 0

    def tick(self):
        torch.npu.synchronize() # 确保上一步彻底完成
        self.current_start = time.perf_counter()

    def tock(self, name):
        torch.npu.synchronize() # 确保这一步彻底完成
        duration = time.perf_counter() - self.current_start
        if name not in self.stats:
            self.stats[name] = 0.0
        self.stats[name] += duration
        self.current_start = time.perf_counter() # 重置起点为当前时间

    def print_summary(self, loops):
        print(f"\n{'='*80}")
        print(f"⏱️  Step-by-Step Latency Breakdown (Avg over {loops} frames)")
        print(f"{'='*80}")
        print(f"{'Step Name':<25} | {'Time (ms)':<10} | {'Percentage':<10} | {'Bar Chart'}")
        print(f"{'-'*25}-+-{'-'*10}-+-{'-'*10}-+-{'-'*20}")
        
        total_time = sum(self.stats.values())
        for name, total_duration in self.stats.items():
            avg_ms = (total_duration / loops) * 1000
            pct = (total_duration / total_time) * 100
            bar = "█" * int(pct / 5)
            print(f"{name:<25} | {avg_ms:10.3f} | {pct:9.1f}% | {bar}")
        
        print(f"{'-'*80}")
        print(f"{'TOTAL LATENCY':<25} | {(total_time/loops)*1000:10.3f} |    100.0% |")
        print(f"{'='*80}\n")

# ==================== 辅助函数与类 ====================
# (保持之前的辅助函数不变，为了节省篇幅，这里折叠了 QAM 和 Helper 代码)
def load_bin_data(path, shape, dtype=np.int8):
    if not os.path.exists(path): return None
    raw = np.fromfile(path, dtype=dtype)
    expected = np.prod(shape)
    if raw.size < expected: raw = np.tile(raw, int(np.ceil(expected/raw.size)))[:expected]
    return raw.reshape(shape)

class CPUQAM64Demodulator:
    def __init__(self):
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.gray_map = np.array([[0,0,0], [0,0,1], [0,1,1], [0,1,0], [1,1,0], [1,1,1], [1,0,1], [1,0,0]], dtype=np.uint8)
        self.norm_factor = np.sqrt(42.0)
    def demodulate(self, xr_np, xi_np):
        r = xr_np * self.norm_factor; i = xi_np * self.norm_factor
        idx_r = np.digitize(r, self.thresholds); idx_i = np.digitize(i, self.thresholds)
        return np.concatenate([self.gray_map[idx_r], self.gray_map[idx_i]], axis=-1)

def get_subcarrier_indices():
    pilots = sorted([VISUAL_CENTER - x for x in PILOT_OFFSETS] + [VISUAL_CENTER + x for x in PILOT_OFFSETS])
    others = set(pilots + list(range(125, 132)) + list(range(0, 7)) + list(range(250, 256)))
    return pilots, [i for i in range(N_FFT) if i not in others]

PILOT_INDICES, DATA_INDICES = get_subcarrier_indices()
NUM_DATA_CARRIERS = len(DATA_INDICES)

# ==================== 主流程 ====================
def run_profile():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n[System] Initializing Profiling Run...")
    
    # 0. 静态资源准备
    h_matrix = load_bin_data("./input/LDPC_H_Matrix.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    if h_matrix is None: return
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
    
    if not os.path.exists("./input/LS_x2.bin"): return
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()

    # 生成模拟数据源
    x_tx = np.zeros((BATCH_SIZE, N_FFT), dtype=np.complex64) # 简化TX生成，只关注RX耗时
    h_time = (np.random.randn(BATCH_SIZE, 2) + 1j * np.random.randn(BATCH_SIZE, 2)).astype(np.complex64)
    h_time[:, 0] += 50.0 + 0j
    y_rx = np.fft.fft(h_time, n=N_FFT, axis=1).astype(np.complex64) * x_tx
    
    # 预准备 CPU 端数据源
    p_comb = np.ascontiguousarray(np.concatenate([y_rx[:, PILOT_INDICES].real, y_rx[:, PILOT_INDICES].imag], axis=1))
    y_r_np = np.ascontiguousarray(y_rx.real)
    y_i_np = np.ascontiguousarray(y_rx.imag)

    demodulator = CPUQAM64Demodulator()
    ls_est_op = LSEstimator(batch_size=BATCH_SIZE)
    profiler = StepProfiler()

    # 1. 预热
    print("🔥 Warming up NPU (15 loops)...")
    for _ in range(15):
        p_npu = torch.from_numpy(p_comb).npu().half()
        h_comb = ls_est_op.run(p_npu, m_npu)
        xr, xi = zf_equalization.run_zf_equalization(h_comb[:,:256], h_comb[:,256:], torch.from_numpy(y_r_np).npu().half(), torch.from_numpy(y_i_np).npu().half())
        _ = xr.float().cpu(); _ = xi.float().cpu() # Dummy copy

    # 2. 详细计时测试
    TEST_LOOPS = 50
    print(f"⚡ Running Profiling Loop ({TEST_LOOPS} frames)...")
    
    for i in range(TEST_LOOPS):
        # 每一帧的处理开始
        profiler.tick() 

        # Step A: LS输入搬运 (Host -> Device)
        p_npu = torch.from_numpy(p_comb).npu().half()
        profiler.tock("1. H2D_Copy (Pilot)")

        # Step B: LS 计算 (NPU)
        h_combined = ls_est_op.run(p_npu, m_npu)
        profiler.tock("2. LS_Estimate (NPU)")

        # Step C: ZF输入搬运 (Host -> Device) - 模拟Y信号到达
        y_r_npu = torch.from_numpy(y_r_np).npu().half()
        y_i_npu = torch.from_numpy(y_i_np).npu().half()
        h_r_npu = h_combined[:, :256] # slice无耗时，但也算准备工作
        h_i_npu = h_combined[:, 256:]
        profiler.tock("3. H2D_Copy (Data)")

        # Step D: ZF 计算 (NPU)
        xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
        profiler.tock("4. ZF_Equalize (NPU)")

        # Step E: 均衡后回传 (Device -> Host)
        xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
        xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]
        profiler.tock("5. D2H_Copy (Result)")

        # Step F: QAM 解调 (CPU)
        rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
        rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS] # De-pad
        profiler.tock("6. QAM_Demod (CPU)")

        # Step G: LDPC 输入搬运 (Host -> Device)
        rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_K)).to("npu:0").to(torch.uint8)
        profiler.tock("7. H2D_Copy (LDPC)")

        # Step H: LDPC 解码 (NPU)
        ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu)
        profiler.tock("8. LDPC_Decode (NPU)")

    # 3. 输出报告
    profiler.print_summary(TEST_LOOPS)

if __name__ == "__main__":
    run_profile()