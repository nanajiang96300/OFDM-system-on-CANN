import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import ctypes

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization
    from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 全局调试开关 ====================
DEBUG_MODE = True

def debug_log(stage, data=None, msg=""):
    if not DEBUG_MODE: return
    log_str = f"[DEBUG] {stage:<20}"
    if msg: log_str += f" | {msg}"
    if data is not None:
        if isinstance(data, torch.Tensor):
            val = data.detach().cpu().float().numpy()
        else:
            val = data
        amp = np.abs(val)
        mean_val = np.mean(amp)
        max_val = np.max(amp)
        status = "✅"
        if np.isnan(amp).any(): status = "❌ NaN Detected"
        elif max_val < 1e-9: status = "⚠️ Zero Signal"
        elif max_val > 1000: status = "⚠️ High Amplitude"
        log_str += f" | Mean: {mean_val:.4f} | Max: {max_val:.4f} | {status}"
    print(log_str)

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

# ==================== 配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
NUM_CHUNKS = 12
LDPC_TOTAL_BITS = 1572864 
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072

PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128

# ==================== 数据加载 ====================
def load_bin_data(path, shape, dtype=np.int8):
    if not os.path.exists(path):
        print(f"❌ Error: File {path} not found!")
        return None
    raw = np.fromfile(path, dtype=dtype)
    expected = np.prod(shape)
    if raw.size < expected:
        repeats = int(np.ceil(expected / raw.size))
        raw = np.tile(raw, repeats)[:expected]
    elif raw.size > expected:
        raw = raw[:expected]
    return raw.reshape(shape)

# ==================== QAM 相关 ====================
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

# ==================== 主验证流程 ====================
def run_scan():
    acl.init()
    torch.npu.set_device(0)
    
    # 辅助函数：计算平均能量 E[|x|^2]
    def get_power(data):
        return np.mean(np.abs(data)**2)
    
    print(f"\n{'='*90}")
    print(f"[System] RX Verification: Energy Analysis Mode")
    print(f"{'='*90}")
    
    # ==================== 初始化算子 ====================
    try:
        print("[Init] Loading FFT Model...")
        fft_op = FFTProcessor("model/dft256_mat_1192.om")
    except Exception as e:
        print(f"❌ Failed to load FFT model: {e}")
        return

    # ==================== Step 0: 准备数据 ====================
    tx_time_path = "./output/tx_out_time.bin"
    if not os.path.exists(tx_time_path):
        print(f"❌ Error: {tx_time_path} not found!")
        return
    
    x_rx_time = np.fromfile(tx_time_path, dtype=np.complex64).reshape(BATCH_SIZE, N_FFT)
    
    # 【能量监控 0】：输入时域信号
    print(f"[*] Step 0 RX Input Time Power: {get_power(x_rx_time):.6f} (Target RMS 0.18 -> Power 0.0324)")

    ldpc_in_path = "./input/x1_gm.bin"
    raw_input = np.fromfile(ldpc_in_path, dtype=np.int8)
    golden_bits = np.tile(raw_input, NUM_CHUNKS)
    
    h_matrix = load_bin_data("./input/matrix_H.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")

    # ==================== Step 1: FFT 处理 (NPU) ====================
    print(f"\n[Step 1] Running FFT on NPU...")
    rx_in_npu = np.stack([x_rx_time.real, x_rx_time.imag], axis=1).astype(np.float32)
    x_rx_freq_raw = fft_op.forward(rx_in_npu)
    x_rx_freq = x_rx_freq_raw[:, 0, :] + 1j * x_rx_freq_raw[:, 1, :]
    
    # 【能量监控 1】：FFT 后的原始频域信号
    p_fft_raw = get_power(x_rx_freq)
    print(f"[*] Step 1 Post-FFT Raw Power: {p_fft_raw:.6f}")
    
    # 【关键分析点】：如果此处功率远大于 1.0 (例如在 8.0 附近)，说明需要补偿 1/16 的幅度
    # 理论上：时域 Power 0.0324 * 256 = 8.29
    # 如果要让星座图归一化到 1.0，需要系数 = 1.0 / sqrt(p_fft_raw / 频域有效子载波占比)
    
    # ==================== Step 2: 信道传输 (理想) ====================
    y_rx = x_rx_freq 

    # ==================== Step 3-5: 接收机前端 ====================
    print(f"\n[Step 3-5] RX Front-end (LS -> ZF)...")
    
    p_rx = y_rx[:, PILOT_INDICES]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    p_npu = torch.from_numpy(p_comb).npu().half()
    
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    h_combined = ls_est.run(p_npu, m_npu)
    h_cpu = h_combined.cpu().float()
    h_r_est, h_i_est = h_cpu[:, :256].numpy(), h_cpu[:, 256:].numpy()
    
    # 【能量监控 2】：信道估计 H 的幅度 (理想信道下应反映 FFT 的缩放)
    print(f"[*] Step 3 Channel Est (H) Mean Mag: {np.mean(np.abs(h_r_est + 1j*h_i_est)):.6f}")
    
    # ZF Equalization
    h_r_npu = torch.from_numpy(np.ascontiguousarray(h_r_est)).npu().half()
    h_i_npu = torch.from_numpy(np.ascontiguousarray(h_i_est)).npu().half()
    y_r_npu = torch.from_numpy(np.ascontiguousarray(y_rx.real)).npu().half()
    y_i_npu = torch.from_numpy(np.ascontiguousarray(y_rx.imag)).npu().half()
    
    xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
    torch.npu.synchronize()
    
    xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
    xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]
    zf_out = xr_data + 1j * xi_data
    
    # 【能量监控 3】：均衡后数据 (这是解调前的最后一步，必须接近 1.0)
    print(f"[*] Step 5 ZF Output Power: {get_power(zf_out):.6f} (Target: 1.0)")

    # ==================== [绘图部分保持不变] ====================
    try:
        import matplotlib.pyplot as plt
        print("\n[Plotting] Generating Constellation Diagram...")
        flat_r = xr_data.flatten()
        flat_i = xi_data.flatten()
        plt.figure(figsize=(10, 10))
        plt.scatter(flat_r, flat_i, s=5, c='royalblue', alpha=0.6, label='ZF Output', zorder=2)
        norm_factor = np.sqrt(42.0)
        levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / norm_factor
        grid_x, grid_y = np.meshgrid(levels, levels)
        plt.scatter(grid_x.flatten(), grid_y.flatten(), s=80, c='red', marker='x', label='Ideal', zorder=1)
        plt.title('RX Constellation')
        plt.xlim(-1.5, 1.5); plt.ylim(-1.5, 1.5)
        plt.grid(True, alpha=0.3)
        plt.savefig("./output/rx_constellation.png", dpi=150)
        plt.close()
        print("✅ Plot saved.")
    except Exception:
        pass

    # ==================== Step 6: 解调与去补零 ====================
    print(f"\n[Step 6] QAM Demod & De-padding...")
    demodulator = CPUQAM64Demodulator()
    rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
    rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
    
    # ==================== Step 7: LDPC 解码与验证 ====================
    print(f"\n[Step 7] LDPC Decoding & Verification...")
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_N)).to("npu:0").to(torch.uint8)
    ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu)
    decoded_bits_all = rx_tensor.cpu().numpy()
    decoded_info_bits = decoded_bits_all[:, :LDPC_K].flatten()
    
    # 验证
    if golden_bits is not None:
        errors = np.sum(decoded_info_bits != golden_bits)
        total_verify = golden_bits.size
        print(f"\n{'='*60}")
        print(f"FINAL RESULT VERIFICATION")
        print(f"{'='*60}")
        print(f"BER:                 {errors/total_verify:.8f} ({errors}/{total_verify})")
        
        if errors == 0:
             print(f"\n✅ SUCCESS: Full Pipeline (TX_Time -> RX) Matches!")
        else:
             print(f"\n❌ FAILED: Errors detected.")

    fft_op.release()

if __name__ == "__main__":
    run_scan()