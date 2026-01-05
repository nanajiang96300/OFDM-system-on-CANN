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
    """
    无副作用的调试日志打印函数
    """
    if not DEBUG_MODE:
        return

    log_str = f"[DEBUG] {stage:<20}"
    if msg:
        log_str += f" | {msg}"

    if data is not None:
        # 统一转为 numpy 计算统计量
        if isinstance(data, torch.Tensor):
            val = data.detach().cpu().float().numpy()
        else:
            val = data
            
        # 计算幅度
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

# ==================== FFT 处理器 ====================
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
NUM_CHUNKS = 12  # 新增定义

OFDM_CAPACITY_BITS = 1573440 
LDPC_TOTAL_BITS    = 1572864 
PADDING_BITS_LEN   = OFDM_CAPACITY_BITS - LDPC_TOTAL_BITS

# 根据发射端数据修正参数 (K=256, N=512)
LDPC_K = 256
LDPC_N = 512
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
        # 使用标准 Gray 码映射表 (适配发射端算子)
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
NUM_DATA_CARRIERS = len(DATA_INDICES)

# ==================== 主验证流程 ====================
def run_scan():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n{'='*90}")
    print(f"[System] Full Pipeline Verification: tx_out_freq -> RX -> LDPC_input Check")
    print(f"{'='*90}")
    
    # ==================== 初始化算子 ====================
    try:
        print("[Init] Loading FFT/IFFT Models...")
        ifft_op = FFTProcessor("model/idft256_mat_1192.om")
        fft_op = FFTProcessor("model/dft256_mat_1192.om")
    except Exception as e:
        print(f"❌ Failed to load FFT models: {e}")
        return

    # ==================== Step 0: 准备数据 ====================
    # 1. 读入发射端导出的频域数据 (替代之前的生成逻辑)
    tx_out_path = "./input/tx_out_freq.bin"
    if not os.path.exists(tx_out_path):
        print(f"❌ Error: {tx_out_path} not found!")
        return
    x_tx = np.fromfile(tx_out_path, dtype=np.complex64).reshape(BATCH_SIZE, N_FFT)
    debug_log("TX_Freq_Loaded", x_tx, f"Loaded from {tx_out_path}")

    # 2. 读入原始输入比特作为验证基准
    ldpc_in_path = "./output/x1_gm.bin"
    if not os.path.exists(ldpc_in_path):
        print(f"❌ Error: {ldpc_in_path} not found!")
        return
    raw_input = np.fromfile(ldpc_in_path, dtype=np.int8)
    # 平铺 12 次以匹配 (12 * 256 * 256)
    golden_bits = np.tile(raw_input, NUM_CHUNKS)
    
    # 3. 加载 H 矩阵
    h_matrix = load_bin_data("./input/matrix_H.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")

    # ==================== Step 1: IFFT/FFT 硬件回环 ====================
    # 直接使用加载的 x_tx 进行变换
    print(f"\n[Step 1] Applying NPU IFFT -> FFT Loopback...")
    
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

    # ==================== Step 2: 信道传输 ====================
    print(f"\n[Step 2] Simulating channel (Ideal)...")
    # 理想信道：直接透传
    y_rx = x_rx_freq 
    debug_log("Channel_Output", y_rx, "Ideal Channel (H=1)")
    
    # ==================== Step 3-5: 接收机前端 ====================
    print(f"\n[Step 3-5] RX Front-end (LS -> ZF)...")
    
    # LS 估计
    p_rx = y_rx[:, PILOT_INDICES]
    p_comb = np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))
    debug_log("LS_Input_Pilots", p_comb)
    
    p_npu = torch.from_numpy(p_comb).npu().half()
    
    # 加载 LS 矩阵
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    h_combined = ls_est.run(p_npu, m_npu)
    
    h_cpu = h_combined.cpu().float()
    h_r_est, h_i_est = h_cpu[:, :256].numpy(), h_cpu[:, 256:].numpy()
    
    debug_log("LS_Est_Result", h_r_est + 1j*h_i_est, "H Estimate")
    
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





    # ==================== [新增] 星座图绘制测试代码 ====================
    # ==================== [修改版] 星座图绘制测试代码 ====================
    try:
        import matplotlib.pyplot as plt
        print("\n[Plotting] Generating Constellation Diagram...")
        
        # 1. 数据范围检查 (防止数据跑飞)
        flat_r = xr_data.flatten()
        flat_i = xi_data.flatten()
        print(f"    Plot Data Range -> Real: [{np.min(flat_r):.4f}, {np.max(flat_r):.4f}]")
        print(f"    Plot Data Range -> Imag: [{np.min(flat_i):.4f}, {np.max(flat_i):.4f}]")

        plt.figure(figsize=(12, 12)) # 稍微加大画布
        
        # 2. 修改绘图参数：s=5 (变大), alpha=0.6 (变深), c='royalblue' (鲜艳蓝)
        # zorder=1 确保数据点在红叉下面，或者 zorder=2 盖在上面，这里我们把数据放在上面看清楚
        plt.scatter(flat_r, flat_i, s=5, c='royalblue', alpha=0.6, label='ZF Output', zorder=2)
        
        # 绘制标准 64-QAM 星座点
        norm_factor = np.sqrt(42.0)
        levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / norm_factor
        grid_x, grid_y = np.meshgrid(levels, levels)
        
        # 红叉稍微改大一点，zorder=1 放在底层做背景
        plt.scatter(grid_x.flatten(), grid_y.flatten(), s=80, c='red', marker='x', label='Ideal Points', zorder=1, linewidths=2)
        
        plt.title(f'ZF Equalization Constellation (Batch={BATCH_SIZE})\nData Range: Real[{np.min(flat_r):.2f}, {np.max(flat_r):.2f}]')
        plt.xlabel('In-Phase (I)')
        plt.ylabel('Quadrature (Q)')
        plt.grid(True, linestyle='--', alpha=0.4)
        
        # 3. 强制设置坐标轴范围，确保视野包含所有点
        # 64QAM 归一化后的最大值约为 1.08，我们留出余量
        limit = 1.5 
        plt.xlim(-limit, limit)
        plt.ylim(-limit, limit)
        
        plt.legend(loc='upper right')
        
        save_path = "./output/zf_constellation.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"✅ Constellation diagram saved to: {save_path}")
        plt.close()
        
    except ImportError:
        print("⚠️ Matplotlib not found. Skipping constellation plot.")
    except Exception as e:
        print(f"⚠️ Failed to plot constellation: {e}")
    # ===================================================================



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
    
    # Reshape: 这里使用 LDPC_N (512) 作为列数，因为输入是编码后的码字
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_N)).to("npu:0").to(torch.uint8)
    
    # 运行 LDPC
    ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu)
    
    # 结果转回 CPU
    # 假设解码器输出在 tensor 的前 K 位 (系统码) 或者就是输出 K 位
    # 根据之前的测试，我们需要提取信息位
    decoded_bits_all = rx_tensor.cpu().numpy()
    
    # 假设是系统码，信息位在前 K 位
    decoded_info_bits = decoded_bits_all[:, :LDPC_K].flatten()
    
    # 验证
    if golden_bits is not None:
        errors = np.sum(decoded_info_bits != golden_bits)
        total_verify = golden_bits.size
        
        print(f"\n{'='*60}")
        print(f"FINAL RESULT VERIFICATION")
        print(f"{'='*60}")
        print(f"Total Bits Verified: {total_verify}")
        print(f"Bit Errors:          {errors}")
        print(f"BER:                 {errors/total_verify:.8f}")
        
        if errors == 0:
             print(f"\n✅ SUCCESS: Full Pipeline Matches LDPC_input!")
        else:
             print(f"\n❌ FAILED: Pipeline Output does not match LDPC_input.")
             if DEBUG_MODE:
                 print(f"   First 10 Expected: {golden_bits[:10]}")
                 print(f"   First 10 Actual:   {decoded_info_bits[:10]}")

    # 释放资源
    ifft_op.release()
    fft_op.release()

if __name__ == "__main__":
    run_scan()