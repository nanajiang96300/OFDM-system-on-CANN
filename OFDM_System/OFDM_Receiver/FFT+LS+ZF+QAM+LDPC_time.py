import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import ctypes
import time

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization
    from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
WARMUP_LOOPS = 15
PROFILE_LOOPS = 50

BATCH_SIZE = 1192
N_FFT = 256
LDPC_TOTAL_BITS = 1572864 
PADDING_BITS_LEN = 1573440 - LDPC_TOTAL_BITS
LDPC_K = 512
LDPC_N = 256 
LDPC_ROWS = 3072 
LDPC_ITER = 20

PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128
PILOT_INDICES = sorted([128 - x for x in PILOT_OFFSETS] + [128 + x for x in PILOT_OFFSETS])

QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

# ==================== 计时工具类 ====================
class StepProfiler:
    def __init__(self):
        self.timings = {}
        self.current_start = 0

    def start_frame(self):
        torch.npu.synchronize()
        self.current_start = time.perf_counter()

    def tick(self, name):
        torch.npu.synchronize()
        now = time.perf_counter()
        duration = (now - self.current_start) * 1000 # 转 ms
        if name not in self.timings:
            self.timings[name] = []
        self.timings[name].append(duration)
        self.current_start = now

    def print_report(self):
        print(f"\n{'='*80}")
        print(f"📊 System Performance Report (Avg over {PROFILE_LOOPS} frames)")
        print(f"{'='*80}")
        print(f"{'Module':<25} | {'Time (ms)':<15} | {'Percentage':<10}")
        print("-" * 80)
        
        avgs = {k: np.mean(v) for k, v in self.timings.items()}
        total_time = sum(avgs.values())
        
        for name, avg_ms in avgs.items():
            print(f"{name:<25} | {avg_ms:10.3f} ms | {avg_ms/total_time*100:9.2f}%")
            
        print("-" * 80)
        print(f"{'TOTAL LATENCY':<25} | {total_time:10.3f} ms |")
        
        # 计算吞吐量
        throughput_mbps = (LDPC_TOTAL_BITS / (total_time / 1000)) / 1e6
        print(f"{'SYSTEM THROUGHPUT':<25} | {throughput_mbps:10.2f} Mbps |")
        print(f"{'='*80}\n")

# ==================== FFT 处理器 ====================
class FFTProcessor:
    def __init__(self, model_path):
        self.model_id, _ = acl.mdl.load_from_file(model_path)
        self.model_desc = acl.mdl.create_desc()
        acl.mdl.get_desc(self.model_desc, self.model_id)
        
        self.size = 1192 * 2 * 256 * 4
        self.dev_in, _ = acl.rt.malloc(self.size, 0)
        self.dev_out, _ = acl.rt.malloc(self.size, 0)
        self.ds_in = acl.mdl.create_dataset()
        self.ds_out = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(self.ds_in, acl.create_data_buffer(self.dev_in, self.size))
        acl.mdl.add_dataset_buffer(self.ds_out, acl.create_data_buffer(self.dev_out, self.size))

    def forward(self, host_x):
        ptr = acl.util.bytes_to_ptr(host_x.tobytes())
        acl.rt.memcpy(self.dev_in, self.size, ptr, self.size, 0) # H2D
        acl.mdl.execute(self.model_id, self.ds_in, self.ds_out)
        out = ctypes.create_string_buffer(self.size)
        acl.rt.memcpy(ctypes.addressof(out), self.size, self.dev_out, self.size, 1) # D2H
        return np.frombuffer(out, dtype=np.float32).reshape(1192, 2, 256)

    def release(self):
        acl.rt.free(self.dev_in); acl.rt.free(self.dev_out); acl.mdl.unload(self.model_id)

# ==================== 辅助类与函数 ====================
class CPUQAM64Demodulator:
    def __init__(self):
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.gray_map = np.array([[0,0,0], [0,0,1], [0,1,1], [0,1,0], 
                                  [1,1,0], [1,1,1], [1,0,1], [1,0,0]], dtype=np.uint8)
        self.norm_factor = np.sqrt(42.0)

    def demodulate(self, xr_np, xi_np):
        r = xr_np * self.norm_factor
        i = xi_np * self.norm_factor
        return np.concatenate([self.gray_map[np.digitize(r, self.thresholds)], 
                               self.gray_map[np.digitize(i, self.thresholds)]], axis=-1)

def qam64_modulate_bits(bits_in):
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / np.sqrt(42.0)
    gray_map = {0:0, 1:1, 3:2, 2:3, 6:4, 7:5, 5:6, 4:7}
    bits = bits_in.reshape(-1, 6)
    vi = bits[:,0]*4 + bits[:,1]*2 + bits[:,2]
    vq = bits[:,3]*4 + bits[:,4]*2 + bits[:,5]
    idx_i = [gray_map[v] for v in vi]
    idx_q = [gray_map[v] for v in vq]
    return (levels[idx_i] + 1j * levels[idx_q]).astype(np.complex64)

def load_bin_data(path, shape, dtype=np.int8):
    if not os.path.exists(path): return None
    raw = np.fromfile(path, dtype=dtype)
    if raw.size < np.prod(shape): 
        raw = np.tile(raw, int(np.ceil(np.prod(shape)/raw.size)))[:np.prod(shape)]
    return raw.reshape(shape)

def get_subcarrier_indices():
    pilots = sorted([128-x for x in PILOT_OFFSETS] + [128+x for x in PILOT_OFFSETS])
    others = set(pilots + list(range(125,132)) + list(range(0,7)) + list(range(250,256)))
    return pilots, [i for i in range(256) if i not in others]

# ==================== 单次处理流程 (核心) ====================
def run_pipeline(ifft_op, fft_op, ls_est, demod, h_mat_npu, m_npu, tx_valid_bits, profiler=None):
    # --- Step 1: 发送端处理 (TX) - 移出计时范围 ---
    padding = np.zeros(PADDING_BITS_LEN, dtype=np.int8)
    tx_bits_padded = np.concatenate([tx_valid_bits, padding])
    x_data = qam64_modulate_bits(tx_bits_padded).reshape(BATCH_SIZE, -1)
    
    x_tx = np.zeros((BATCH_SIZE, N_FFT), dtype=np.complex64)
    pilots_v, data_idx = get_subcarrier_indices()
    x_tx[:, data_idx] = x_data
    for i, p in enumerate(pilots_v): x_tx[:, p] = QPSK_PILOT_VALUES[i]
    
    # 在 TX 逻辑完成后开始计时
    if profiler: profiler.start_frame()

    # --- IFFT & FFT (Hardware Loopback) ---
    tx_in_npu = np.stack([x_tx.real, x_tx.imag], axis=1).astype(np.float32)
    x_time = ifft_op.forward(tx_in_npu)
    if profiler: profiler.tick("1. IFFT (NPU)")
    
    x_rx_raw = fft_op.forward(x_time)
    x_rx_freq = x_rx_raw[:, 0, :] + 1j * x_rx_raw[:, 1, :]
    if profiler: profiler.tick("2. FFT (NPU)")

    # --- Step 2: Channel ---
    y_rx = x_rx_freq * 1.0 # Ideal channel
    if profiler: profiler.tick("3. Channel (CPU)")

    # --- Step 3-5: RX Front-end (LS) ---
    p_rx = y_rx[:, pilots_v]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    p_npu = torch.from_numpy(p_comb).npu().half()
    
    h_combined = ls_est.run(p_npu, m_npu)
    if profiler: profiler.tick("4. LS_Est (NPU)")

    # --- Step 5: ZF Prep ---
    h_cpu = h_combined.cpu().float()
    h_r_est, h_i_est = h_cpu[:, :256].numpy(), h_cpu[:, 256:].numpy()
    
    h_r_npu = torch.from_numpy(np.ascontiguousarray(h_r_est)).npu().half()
    h_i_npu = torch.from_numpy(np.ascontiguousarray(h_i_est)).npu().half()
    y_r_npu = torch.from_numpy(np.ascontiguousarray(y_rx.real)).npu().half()
    y_i_npu = torch.from_numpy(np.ascontiguousarray(y_rx.imag)).npu().half()
    if profiler: profiler.tick("5. ZF_Prep (CPU_Copy)")

    # --- ZF Exec ---
    xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
    xr_data = xr_npu.float().cpu().numpy()[:, data_idx]
    xi_data = xi_npu.float().cpu().numpy()[:, data_idx]
    if profiler: profiler.tick("6. ZF_Exec (NPU)")

    # --- Step 6: Demod ---
    rx_bits_raw = demod.demodulate(xr_data, xi_data).flatten()
    rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
    if profiler: profiler.tick("7. Demod (CPU)")

    # --- Step 7: LDPC ---
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_K)).to("npu:0").to(torch.uint8)
    ldpc_custom.run_ldpc_decode(rx_tensor, h_mat_npu)
    decoded_bits = rx_tensor.cpu().numpy()
    if profiler: profiler.tick("8. LDPC (NPU)")

    return decoded_bits

# ==================== 主程序 ====================
def main():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n{'='*80}")
    print(f"🚀 Full System Benchmark (Warmup={WARMUP_LOOPS}, Loops={PROFILE_LOOPS})")
    print(f"{'='*80}")

    print("[Init] Loading Resources...")
    h_matrix = load_bin_data("./input/LDPC_H_Matrix.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    golden_bits = load_bin_data("./output/LDPC_golden.bin", (LDPC_ROWS, LDPC_K), dtype=np.int8)
    tx_valid_bits = load_bin_data("./input/LDPC_input.bin", (LDPC_TOTAL_BITS,), dtype=np.int8)
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    
    ifft_op = FFTProcessor("model/idft256_mat_1192.om")
    fft_op = FFTProcessor("model/dft256_mat_1192.om")
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    demod = CPUQAM64Demodulator()
    
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
    m_npu = torch.from_numpy(m_real_np).to("npu:0").contiguous()

    print(f"\n🔥 Warming up...")
    for _ in range(WARMUP_LOOPS):
        run_pipeline(ifft_op, fft_op, ls_est, demod, h_matrix_npu, m_npu, tx_valid_bits)
    print("   Done.")

    print(f"\n⚡ Running Benchmark...")
    profiler = StepProfiler()
    
    for i in range(PROFILE_LOOPS):
        decoded_bits = run_pipeline(ifft_op, fft_op, ls_est, demod, h_matrix_npu, m_npu, tx_valid_bits, profiler)
        if (i+1) % 10 == 0:
            print(f"   Processed {i+1}/{PROFILE_LOOPS}")

    errors = np.sum(decoded_bits != golden_bits)
    print(f"\n{'='*60}")
    print(f"Accuracy Check: {'✅ PASSED' if errors == 0 else f'❌ FAILED (Errors: {errors})'}")
    print(f"{'='*60}")

    profiler.print_report()
    ifft_op.release(); fft_op.release()

if __name__ == "__main__":
    main()