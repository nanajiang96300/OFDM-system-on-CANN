import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import ctypes

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization
    from pybind import ldpc_custom
except ImportError:
    print("⚠️ 无法导入自定义算子，请检查编译环境")

# ==================== 全局配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
NUM_CHUNKS = 12
LDPC_TOTAL_BITS = 1572864 
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072

PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128

# ==================== FFT 处理器 ====================
class FFTProcessor:
    def __init__(self, model_path, batch_size=1192):
        self.model_path = model_path
        self.batch_size = batch_size
        self.model_id = None
        self.io_res = None
        self.ACL_MEM_MALLOC_NORMAL_ONLY = 0
        self.ACL_MEMCPY_HOST_TO_DEVICE = 0
        self.ACL_MEMCPY_DEVICE_TO_HOST = 1
        self._init_resource()

    def _check_ret(self, msg, ret):
        if ret != 0: raise RuntimeError(f"{msg} failed ret={ret}")

    def _init_resource(self):
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        self._check_ret("load_model", ret)
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        self._check_ret("get_desc", ret)

        input_shape = (self.batch_size, 2, 256)
        input_size = int(np.prod(input_shape) * 4) 
        input_dev, ret = acl.rt.malloc(input_size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
        input_buf = acl.create_data_buffer(input_dev, input_size)
        input_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(input_ds, input_buf)

        output_ds = acl.mdl.create_dataset()
        out_num = acl.mdl.get_num_outputs(self.model_desc)
        out_devs, out_sizes = [], []
        for i in range(out_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            dev, _ = acl.rt.malloc(size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
            buf = acl.create_data_buffer(dev, size)
            acl.mdl.add_dataset_buffer(output_ds, buf)
            out_devs.append(dev); out_sizes.append(size)

        self.io_res = {
            "input_dev": input_dev, "input_size": input_size, 
            "input_ds": input_ds, "output_ds": output_ds,
            "out_dev": out_devs, "out_sizes": out_sizes,
            "input_shape": input_shape
        }

    def forward(self, host_x):
        input_ptr = acl.util.bytes_to_ptr(host_x.tobytes())
        acl.rt.memcpy(self.io_res["input_dev"], self.io_res["input_size"], 
                      input_ptr, self.io_res["input_size"], self.ACL_MEMCPY_HOST_TO_DEVICE)
        ret = acl.mdl.execute(self.model_id, self.io_res["input_ds"], self.io_res["output_ds"])
        self._check_ret("execute", ret)
        out_size = self.io_res["out_sizes"][0]
        host_out_buf = ctypes.create_string_buffer(out_size)
        host_out_ptr = ctypes.addressof(host_out_buf)
        acl.rt.memcpy(host_out_ptr, out_size, self.io_res["out_dev"][0], 
                      out_size, self.ACL_MEMCPY_DEVICE_TO_HOST)
        out_data = np.frombuffer(acl.util.ptr_to_bytes(host_out_ptr, out_size), dtype=np.float32)
        return out_data.reshape(self.io_res["input_shape"])

    def release(self):
        acl.rt.free(self.io_res["input_dev"])
        for dev in self.io_res["out_dev"]: acl.rt.free(dev)
        acl.mdl.unload(self.model_id)

# ==================== QAM Demod ====================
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
        return np.concatenate([self.gray_map[idx_r], self.gray_map[idx_i]], axis=-1)

# ==================== 工具函数 ====================
def get_subcarrier_indices():
    pilots_visual = sorted([VISUAL_CENTER - x for x in PILOT_OFFSETS] + 
                           [VISUAL_CENTER + x for x in PILOT_OFFSETS])
    dc_indices = list(range(125, 132))
    guard_left = list(range(0, 7))
    guard_right = list(range(250, 256))
    all_excluded = set(pilots_visual + dc_indices + guard_left + guard_right)
    data_indices = [i for i in range(N_FFT) if i not in all_excluded]
    return pilots_visual, data_indices

def load_bin_data(path, shape, dtype=np.int8):
    if not os.path.exists(path): return np.zeros(shape, dtype=dtype)
    raw = np.fromfile(path, dtype=dtype)
    expected = np.prod(shape)
    if raw.size < expected:
        raw = np.tile(raw, int(np.ceil(expected / raw.size)))[:expected]
    return raw[:expected].reshape(shape)

# ==================== 接收机核心流程 ====================
def run_rx_pipeline(rx_in_npu_host, fft_op, ls_est, m_npu, h_matrix_npu, demodulator, PILOT_INDICES, DATA_INDICES):
    """
    接收机单次全流程流水线（不含初始文件读取耗时）
    """
    # 1. FFT 处理
    x_rx_freq_raw = fft_op.forward(rx_in_npu_host)
    x_rx_freq = x_rx_freq_raw[:, 0, :] + 1j * x_rx_freq_raw[:, 1, :]

    # 2. LS Channel Estimation
    y_rx = x_rx_freq 
    p_rx = y_rx[:, PILOT_INDICES]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    p_npu = torch.from_numpy(p_comb).npu().half()
    
    h_combined = ls_est.run(p_npu, m_npu)
    h_cpu = h_combined.cpu().float()
    h_r_est, h_i_est = h_cpu[:, :256].numpy(), h_cpu[:, 256:].numpy()

    # 3. ZF Equalization
    h_r_npu = torch.from_numpy(np.ascontiguousarray(h_r_est)).npu().half()
    h_i_npu = torch.from_numpy(np.ascontiguousarray(h_i_est)).npu().half()
    y_r_npu = torch.from_numpy(np.ascontiguousarray(y_rx.real)).npu().half()
    y_i_npu = torch.from_numpy(np.ascontiguousarray(y_rx.imag)).npu().half()
    
    xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
    
    # 4. QAM Demodulation (CPU)
    xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
    xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]
    rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
    rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
    
    # 5. LDPC Decoding (NPU)
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_N)).to("npu:0").to(torch.uint8)
    ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu)
    
    # 同步 NPU，确保计时包含以上所有步骤
    torch.npu.synchronize()
    
    return rx_tensor

# ==================== 测试主程序 ====================
def main_benchmark():
    acl.init()
    torch.npu.set_device(0)

    # 1. 预加载资源 (不计入耗时)
    print("[Init] Loading resources...")
    fft_op = FFTProcessor("model/dft256_mat_1192.om")
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    demodulator = CPUQAM64Demodulator()
    
    tx_time_path = "./output/tx_out_time_usrp.bin"
    if not os.path.exists(tx_time_path):
        print(f"❌ Error: {tx_time_path} not found!")
        return
        
    x_rx_time = np.fromfile(tx_time_path, dtype=np.complex64).reshape(BATCH_SIZE, N_FFT)
    rx_in_npu_host = np.stack([x_rx_time.real, x_rx_time.imag], axis=1).astype(np.float32)
    
    m_real_np = load_bin_data("./input/LS_x2.bin", (32, 512), dtype=np.float16)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    h_matrix = load_bin_data("./input/matrix_H.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
    
    PILOT_INDICES, DATA_INDICES = get_subcarrier_indices()

    # 2. 性能测试参数
    WARMUP_COUNT = 20
    TEST_COUNT = 30

    # --- 预热 ---
    print(f"🚀 Warm-up: Running {WARMUP_COUNT} iterations...")
    for _ in range(WARMUP_COUNT):
        _ = run_rx_pipeline(rx_in_npu_host, fft_op, ls_est, m_npu, h_matrix_npu, demodulator, PILOT_INDICES, DATA_INDICES)

    # --- 正式测试 ---
    print(f"🔥 Benchmark: Running {TEST_COUNT} iterations...")
    latencies = []
    
    for i in range(TEST_COUNT):
        torch.npu.synchronize()
        t_start = time.perf_counter()
        
        _ = run_rx_pipeline(rx_in_npu_host, fft_op, ls_est, m_npu, h_matrix_npu, demodulator, PILOT_INDICES, DATA_INDICES)
        
        t_end = time.perf_counter()
        latencies.append((t_end - t_start) * 1000)
        
        if (i+1) % 5 == 0:
            print(f"   Completed {i+1}/{TEST_COUNT} iterations...")

    # 3. 统计结果
    avg_latency = np.mean(latencies)
    print("\n" + "="*60)
    print(f"📊 OFDM Receiver Performance (Full RX Flow)")
    print("-" * 60)
    print(f"Average Latency : {avg_latency:.4f} ms")
    print(f"Max Latency     : {np.max(latencies):.4f} ms")
    print(f"Min Latency     : {np.min(latencies):.4f} ms")
    print(f"Std Deviation   : {np.std(latencies):.4f} ms")
    print("-" * 60)
    print(f"Estimated Throughput: {LDPC_TOTAL_BITS / (avg_latency/1000) / 1e6:.2f} Mbps")
    print("="*60)

    # 资源释放
    fft_op.release()

if __name__ == "__main__":
    main_benchmark()