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
DEBUG_MODE = True  # <--- 设置为 True 开启详细日志输出

def debug_log(stage, data=None, msg=""):
    """
    无副作用的调试日志打印函数
    只读取数据进行统计，不修改数据本身
    """
    if not DEBUG_MODE:
        return

    log_str = f"[DEBUG] {stage:<20}"
    if msg:
        log_str += f" | {msg}"

    if data is not None:
        # 统一转为 numpy 计算统计量，处理 Tensor 和 ndarray
        if isinstance(data, torch.Tensor):
            val = data.detach().cpu().float().numpy()
        else:
            val = data
            
        # 计算幅度 (如果是复数)
        if np.iscomplexobj(val):
            amp = np.abs(val)
        else:
            amp = np.abs(val)
            
        mean_val = np.mean(amp)
        max_val = np.max(amp)
        has_nan = np.isnan(amp).any()
        
        status = "✅"
        if has_nan: status = "❌ NaN Detected"
        elif max_val < 1e-9: status = "⚠️ Zero Signal"
        elif max_val > 1000: status = "⚠️ High Amplitude"
        
        log_str += f" | Mean: {mean_val:.4f} | Max: {max_val:.4f} | {status}"
    
    print(log_str)

# ==================== FFT 处理器 (来自 dft256_om.py) ====================
class FFTProcessor:
    def __init__(self, model_path, batch_size=1192):
        self.model_path = model_path
        self.batch_size = batch_size
        self.model_id = None
        self.io_res = None
        # ACL 常量
        self.ACL_MEM_MALLOC_NORMAL_ONLY = 0
        self.ACL_MEMCPY_HOST_TO_DEVICE = 0
        self.ACL_MEMCPY_DEVICE_TO_HOST = 1
        
        self._init_resource()

    def _check_ret(self, msg, ret):
        if ret != 0:
            raise RuntimeError(f"{msg} failed ret={ret}")

    def _init_resource(self):
        # 1. 加载模型
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        self._check_ret("load_model", ret)
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        self._check_ret("get_desc", ret)

        # 2. 创建 IO 资源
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
        # host_x: [1192, 2, 256]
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
CORE_NUM = 8
BATCH_PER_CORE = 149

OFDM_CAPACITY_BITS = 1573440 
LDPC_TOTAL_BITS    = 1572864 
PADDING_BITS_LEN   = OFDM_CAPACITY_BITS - LDPC_TOTAL_BITS

LDPC_K = 512
LDPC_N = 256 
LDPC_ROWS = 3072
LDPC_ITER = 20

PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128
QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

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

def qam64_modulate_bits(bits_in):
    num_symbols = bits_in.size // 6
    bits_reshaped = bits_in.reshape(num_symbols, 6)
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / np.sqrt(42.0)
    gray_decode_map = {0:0, 1:1, 3:2, 2:3, 6:4, 7:5, 5:6, 4:7}
    
    bits_i = bits_reshaped[:, :3]
    bits_q = bits_reshaped[:, 3:]
    val_i = bits_i[:,0]*4 + bits_i[:,1]*2 + bits_i[:,2]
    val_q = bits_q[:,0]*4 + bits_q[:,1]*2 + bits_q[:,2]
    
    idx_i = np.array([gray_decode_map[v] for v in val_i])
    idx_q = np.array([gray_decode_map[v] for v in val_q])
    return (levels[idx_i] + 1j * levels[idx_q]).astype(np.complex64)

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

# ==================== 主验证流程 ====================
def run_scan():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n{'='*90}")
    print(f"[System] Full Pipeline with Hardware IFFT/FFT Loopback (Debug: {DEBUG_MODE})")
    print(f"[System] Pipeline: LDPC_input -> Mod -> IFFT(NPU) -> FFT(NPU) -> Channel -> Demod -> LDPC -> Verify")
    
    # ==================== 初始化算子 ====================
    try:
        print("[Init] Loading FFT/IFFT Models...")
        ifft_op = FFTProcessor("model/idft256_mat_1192.om")
        fft_op = FFTProcessor("model/dft256_mat_1192.om")
    except Exception as e:
        print(f"❌ Failed to load FFT models: {e}")
        return

    # ==================== Step 0: 准备数据 ====================
    h_matrix = load_bin_data("./input/LDPC_H_Matrix.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
    
    golden_bits = load_bin_data("./output/LDPC_golden.bin", (LDPC_ROWS, LDPC_K), dtype=np.int8)
    tx_valid_bits = load_bin_data("./input/LDPC_input.bin", (LDPC_TOTAL_BITS,), dtype=np.int8)
    
    if tx_valid_bits is None or h_matrix is None:
        return

    # ==================== Step 1: 发送端处理 (TX) ====================
    print(f"\n[Step 1] Transmitter Processing...")
    
    # 1.1 补零 (Padding)
    padding = np.zeros(PADDING_BITS_LEN, dtype=np.int8)
    tx_bits_padded = np.concatenate([tx_valid_bits, padding])
    
    print(f"    Raw LDPC Bits: {tx_valid_bits.size}")
    print(f"    Padded Bits:   {tx_bits_padded.size}")
    
    # 1.2 QAM 调制
    x_data_symbols = qam64_modulate_bits(tx_bits_padded)
    x_data_symbols = x_data_symbols.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
    
    # 1.3 组帧
    x_tx = np.zeros((BATCH_SIZE, N_FFT), dtype=np.complex64)
    x_tx[:, DATA_INDICES] = x_data_symbols
    for i, pilot_idx in enumerate(PILOT_INDICES):
        x_tx[:, pilot_idx] = QPSK_PILOT_VALUES[i]

    debug_log("TX_Freq_Generated", x_tx)

    # ========== [NEW] IFFT/FFT 硬件回环 ==========
    print(f"    >> Applying NPU IFFT -> FFT Loopback...")
    
    # IFFT Input
    tx_in_npu = np.stack([x_tx.real, x_tx.imag], axis=1).astype(np.float32)
    
    # IFFT
    x_time_domain = ifft_op.forward(tx_in_npu)
    debug_log("TX_Time_IFFT", x_time_domain, "After IFFT")
    
    # FFT
    x_rx_freq_raw = fft_op.forward(x_time_domain)
    # 重建复数
    x_rx_freq = x_rx_freq_raw[:, 0, :] + 1j * x_rx_freq_raw[:, 1, :]
    debug_log("RX_Freq_FFT", x_rx_freq, "After FFT")
    
    print(f"    ✓ Hardware Loopback Completed.")
    # =======================================================

    # ==================== Step 2: 信道传输 ====================
    print(f"\n[Step 2] Simulating channel (Strong LOS)...")
    
    N_TAPS = 2
    h_time = (np.random.randn(BATCH_SIZE, N_TAPS) + 
              1j * np.random.randn(BATCH_SIZE, N_TAPS)).astype(np.complex64)
    h_time[:, 0] += 100.0 + 0j
    h_time = h_time / np.sqrt(np.sum(np.abs(h_time)**2, axis=1, keepdims=True))
    h_true = np.fft.fft(h_time, n=N_FFT, axis=1).astype(np.complex64)
    
    y_rx = h_true * x_rx_freq
    debug_log("Channel_Output", y_rx, "After Channel")
    
    # ==================== Step 3-5: 接收机前端 ====================
    print(f"\n[Step 3-5] RX Front-end (LS -> ZF)...")
    
    # LS 估计
    p_rx = y_rx[:, PILOT_INDICES]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    debug_log("LS_Input_Pilots", p_comb)
    
    p_npu = torch.from_numpy(p_comb).npu().half()
    
    # 加载 LS 矩阵 (严守正确逻辑：读取 bin 文件)
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    h_combined = ls_est.run(p_npu, m_npu)
    
    # [严守正确逻辑]：使用 CPU 中转以确保 ZF 输入数据完全连续
    # 这里不要做任何优化，保留您之前验证过的逻辑
    h_cpu = h_combined.cpu().float()
    h_r_est, h_i_est = h_cpu[:, :256].numpy(), h_cpu[:, 256:].numpy()
    
    debug_log("LS_Est_Result", h_r_est + 1j*h_i_est, "H Estimate (CPU copy)")
    
    # ZF Equalization
    h_r_npu = torch.from_numpy(np.ascontiguousarray(h_r_est)).npu().half()
    h_i_npu = torch.from_numpy(np.ascontiguousarray(h_i_est)).npu().half()
    y_r_npu = torch.from_numpy(np.ascontiguousarray(y_rx.real)).npu().half()
    y_i_npu = torch.from_numpy(np.ascontiguousarray(y_rx.imag)).npu().half()
    
    xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
    torch.npu.synchronize()
    
    xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
    xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]
    
    debug_log("ZF_Output_Data", xr_data + 1j*xi_data, "Before Demod")

    # ==================== Step 6: 解调与去补零 ====================
    print(f"\n[Step 6] QAM Demod & De-padding...")
    demodulator = CPUQAM64Demodulator()
    rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
    
    print(f"    Demodulated Bits: {rx_bits_raw.size}")
    
    # 去补零
    rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
    print(f"    De-padded Bits:   {rx_bits_valid.size} (Ready for LDPC)")
    
    # ==================== Step 7: LDPC 解码与验证 ====================
    print(f"\n[Step 7] LDPC Decoding & Verification...")
    
    # Reshape (3072, 512)
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_K)).to("npu:0").to(torch.uint8)
    
    # 运行 LDPC
    ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu)
    
    # 结果转回 CPU
    decoded_bits = rx_tensor.cpu().numpy() 
    
    # 验证
    if golden_bits is not None:
        errors = np.sum(decoded_bits != golden_bits)
        total_verify = decoded_bits.size
        
        print(f"\n{'='*60}")
        print(f"FINAL RESULT VERIFICATION")
        print(f"{'='*60}")
        print(f"Total Bits Verified: {total_verify}")
        print(f"Bit Errors:          {errors}")
        print(f"BER:                 {errors/total_verify:.8f}")
        
        if errors == 0:
             print(f"\n✅ SUCCESS: Full Pipeline Matches Golden Data!")
        else:
             print(f"\n❌ FAILED: Pipeline Output does not match Golden.")
             if DEBUG_MODE:
                 print("-> Tip: Check logs. If 'LS_Est' or 'ZF_Output' looks wrong, check data alignment.")

    # 释放资源
    ifft_op.release()
    fft_op.release()

if __name__ == "__main__":
    run_scan()