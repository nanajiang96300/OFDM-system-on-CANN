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
    from pybind import ldpc_encode_custom
    from pybind import qam64_mod_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
BATCH_SIZE = 1192
N_FFT = 256

LDPC_INPUT_TOTAL   = NUM_CHUNKS * M * K 
LDPC_OUTPUT_TOTAL  = NUM_CHUNKS * M * N 
OFDM_CAPACITY_BITS = 1573440 
NUM_DATA_CARRIERS  = 220
PADDING_LEN        = OFDM_CAPACITY_BITS - LDPC_OUTPUT_TOTAL

FILE_INPUT  = "./input/x1_gm.bin"
FILE_MATRIX = "./input/matrix_G.bin"
# FILE_GOLDEN = "./output/golden.bin"
# 修改：输出文件名改为时域数据
FILE_TX_OUT_TIME = "./output/tx_out_time.bin" 

# ==================== ACL 处理器 (从接收端移植) ====================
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
        # host_x 必须是 (Batch, 2, 256) float32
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

# ==================== 映射处理类 ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        
        # --- 1. 对齐索引 (已修改为与 MATLAB 一致) ---
        # MATLAB: pilot_sub_index = [-120,-104,...,120] + 129
        # Python Index = MATLAB Index - 1 = (Offset + 129) - 1 = Offset + 128
        pilot_offsets = [-120, -104, -88, -72, -56, -40, -24, -8, 8, 24, 40, 56, 72, 88, 104, 120]
        self.pilot_indices = np.array([128 + x for x in pilot_offsets])
        
        # MATLAB: protect_sub_index = [-128:-121,-2:2,121:127] + 129
        # Python Range (左闭右开):
        # [-128:-121] + 129 -> 1:8 (MATLAB) -> 0:8 (Python, 8 points)
        # [-2:2] + 129 -> 127:131 (MATLAB) -> 126:131 (Python, 5 points)
        # [121:127] + 129 -> 250:256 (MATLAB) -> 249:256 (Python, 7 points)
        guard_indices = set(range(0, 8)) | set(range(126, 131)) | set(range(249, 256))
        
        # 排除导频和保护间隔，剩下的就是数据
        excluded = set(self.pilot_indices) | guard_indices
        self.data_indices_single = np.array([i for i in range(N_FFT) if i not in excluded], dtype=np.int32)
        
        self.frame_buffer = np.zeros((batch_size, N_FFT), dtype=np.complex64)
        
        # --- 2. 修正导频：样式与 MATLAB 一致 ---
        # MATLAB: pilot_seq = [-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1];
        pilot_values = np.tile([-1, 1], 8).astype(np.complex64)
        
        # 填入 Buffer (导频位置固定)
        self.frame_buffer[:, self.pilot_indices] = pilot_values
        
        # 数据索引预计算
        row_offsets = np.arange(batch_size)[:, None] * N_FFT
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_to_frame(self, real, imag):
        # 保持不变
        data_syms = (real + 1j * imag).astype(np.complex64)
        self.frame_buffer.ravel()[self.flat_data_indices] = data_syms.ravel()
        return self.frame_buffer

# ==================== 辅助函数 ====================
def load_and_tile_data(path, single_size, target_size, dtype_hint=np.int8):
    if not os.path.exists(path): return None
    data = np.fromfile(path, dtype=dtype_hint)
    if data.size == single_size: data = np.tile(data, NUM_CHUNKS)
    return data[:target_size]



import matplotlib.pyplot as plt

def analyze_ifft_distribution(data, tag="Post-IFFT"):
    """
    分析并绘制 IFFT 后的数据分布
    """
    # 转换为一维绝对值（幅度）
    abs_data = np.abs(data).flatten()
    
    # 基础统计量
    max_amp = np.max(abs_data)
    mean_amp = np.mean(abs_data)
    rms_amp = np.sqrt(np.mean(abs_data**2))
    papr_db = 10 * np.log10(max_amp**2 / (rms_amp**2 + 1e-12))
    
    print(f"\n{'#'*20} {tag} Distribution Analysis {'#'*20}")
    print(f"1. Peak Amplitude (Max):   {max_amp:.4f}")
    print(f"2. RMS Amplitude:          {rms_amp:.4f}")
    print(f"3. Mean Amplitude:         {mean_amp:.4f}")
    print(f"4. PAPR (Peak-to-Average): {papr_db:.2f} dB")
    
    # 裁剪分析：统计如果以不同阈值裁剪，受影响的采样点比例
    for threshold in [0.7, 0.8, 0.9, 1.0]:
        clipped_ratio = np.sum(abs_data > threshold) / abs_data.size * 100
        print(f"-> Clipping at {threshold:.1f}: {clipped_ratio:.4f}% samples will be affected")
    
    # 绘图保存
    plt.figure(figsize=(10, 6))
    plt.hist(abs_data, bins=100, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(rms_amp, color='red', linestyle='--', label=f'RMS: {rms_amp:.2f}')
    plt.axvline(1.0, color='green', linestyle='-', label='Hardware Limit (1.0)')
    plt.title(f"Amplitude Distribution ({tag})\nPAPR: {papr_db:.2f} dB")
    plt.xlabel("Amplitude")
    plt.ylabel("Sample Count")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_fig = f"./output/ifft_dist.png"
    plt.savefig(save_fig)
    plt.close()
    print(f"[*] Distribution plot saved to: {save_fig}")
    print(f"{'#'*60}\n")

def normalize_and_clip(data):
    """
    修改为匹配 MATLAB 归一化逻辑：
    MATLAB 依靠 sqrt(N) * ifft(X, N) 产生的自然缩放，不强制固定 RMS。
    """
    # 计算并打印当前状态，不进行强制缩放
    current_rms = np.sqrt(np.mean(np.abs(data)**2))
    current_max = np.max(np.abs(data))
    print(f"[*] Scaling Analysis (Matching MATLAB): RMS={current_rms:.4f}, Max Amp={current_max:.4f}")
    
    # 直接返回数据，保持与 MATLAB 一致的数学增益
    return data


def cpu_qam_modulation(bits_in):
    """
    CPU 版 QAM64 调制 - 已修正 Reshape 顺序以匹配 MATLAB
    """
    # 1. 维度重塑: 
    # MATLAB: reshape(bits, N_sym, 6) -> 也就是先填充列。
    # Python 默认是填充行，所以必须加 order='F' 来模拟 MATLAB 的行为
    try:
        # [关键修改] 添加 order='F'
        # 这会将 bits_in 按列填充到 (N_symbols, 6) 的矩阵中
        # 结果: 第0行包含 indices [0, N, 2N, 3N, 4N, 5N] 的比特，与 MATLAB 一致
        bits_reshaped = bits_in.astype(np.int32).reshape(-1, 6, order='F')
    except ValueError:
        print(f"❌ Error: Bit count {bits_in.size} is not divisible by 6!")
        return None, None

    # 2. 提取实部和虚部索引 (保持不变)
    # column 0 is MSB (matches MATLAB 'left-msb')
    idx_i = (bits_reshaped[:, 0] << 2) | (bits_reshaped[:, 1] << 1) | bits_reshaped[:, 2]
    idx_q = (bits_reshaped[:, 3] << 2) | (bits_reshaped[:, 4] << 1) | bits_reshaped[:, 5]

    # 3. 定义查找表 (保持不变)
    norm_factor = 0.15430335
    lut = np.array([-7, -5, -1, -3, 7, 5, 1, 3], dtype=np.float32) * norm_factor

    # 4. 查表映射 (保持不变)
    real_parts = lut[idx_i]
    imag_parts = -1.0 * lut[idx_q]

    return real_parts, imag_parts


FILE_LDPC_OUT = "./output/ldpc_encoded_bits.bin"

# ==================== 主验证流程 ====================
def run_tx_full_verification():
    acl.init()
    torch.npu.set_device(0)
    
    # 设置打印精度，方便与 MATLAB 直接肉眼对比
    np.set_printoptions(precision=4, suppress=True, linewidth=150)

    # 0. 初始化 IFFT 处理器
    try:
        print("[Init] Loading IFFT Model...")
        ifft_op = FFTProcessor("model/idft256_mat_1192.om") 
    except Exception as e:
        print(f"❌ Failed to load IFFT model: {e}")
        return

    # 1. 资源加载
    x1_bits = load_and_tile_data(FILE_INPUT, M*K, LDPC_INPUT_TOTAL)
    h_matrix = np.fromfile(FILE_MATRIX, dtype=np.int8)
    
    mapper = OFDMFrameMapper()

    print(f"\n{'='*85}\n🚀 TX Step: LDPC -> QAM -> Map -> IFFT(NPU) -> Time Domain\n{'='*85}")

    # --- Step 1: LDPC (NPU) ---
    t_ldpc_s = time.perf_counter()
    in_tensor = torch.from_numpy(x1_bits.reshape(NUM_CHUNKS*M, K)).to("npu:0").contiguous()
    h_tensor = torch.from_numpy(h_matrix.reshape(K, N)).to("npu:0").contiguous()
    enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
    torch.npu.synchronize()
    t_ldpc = (time.perf_counter() - t_ldpc_s) * 1000

    enc_bits_cpu = enc_tensor.cpu().numpy().flatten().astype(np.int8)

    # --- Step 2: Padding & QAM (CPU Replacement) ---
    t_qam_s = time.perf_counter()
    padding_np = np.zeros(PADDING_LEN, dtype=np.int8)
    qam_in_bits_np = np.concatenate([enc_bits_cpu, padding_np]).astype(np.uint8)

    # 导出 LDPC 编码后的数据
    ldpc_export_path = "./output/ldpc_encoded_bits.bin"
    qam_in_bits_np.tofile(ldpc_export_path)
    print(f"[Export] LDPC bits saved to {ldpc_export_path}")

    # CPU QAM 调制
    qam_real_cpu, qam_imag_cpu = cpu_qam_modulation(qam_in_bits_np)
    qam_complex = qam_real_cpu + 1j * qam_imag_cpu
    
    t_qam = (time.perf_counter() - t_qam_s) * 1000
    print(f"[Timing] CPU QAM Modulation: {t_qam:.4f} ms")

    # ================= [DEBUG 1] QAM 符号检查 =================
    # 检查调制后的前 10 个数据符号是否与 MATLAB 一致
    print(f"\n{'#'*20} [DEBUG 1] QAM Symbols (First 10) {'#'*20}")
    print(f"Python QAM Output (Pre-Mapping):")
    print(qam_complex[:10])
    print(f"{'#'*60}")
    # ==========================================================

    # --- Step 3: OFDM Mapping (Hybrid) ---
    t_map_s = time.perf_counter()
    tx_freq_frame = mapper.map_to_frame(qam_real_cpu.astype(np.float32), 
                                        qam_imag_cpu.astype(np.float32))
    
    # 导出频域数据
    tx_freq_frame.tofile("./output/tx_freq_domain.bin")
    
    t_map = (time.perf_counter() - t_map_s) * 1000
    print(f"[Timing] Optimized OFDM Mapping: {t_map:.4f} ms")

    # ================= [DEBUG 2] 频域资源网格检查 =================
    # 这是最关键的一步，检查空子载波位置和数据是否对其
    # 提取第一个符号 (Symbol 0)
    sym0 = tx_freq_frame[0, :]
    
    print(f"\n{'#'*20} [DEBUG 2] Frequency Grid (Symbol 0) {'#'*20}")
    print("说明：请重点对比 MATLAB 中 x_OFDM_symbol(:,1) 的对应位置")
    
    # 1. 检查头部空子载波 (Guard Band / DC depending on shift)
    # 通常索引 0-6 是左侧保护间隔
    print(f"Indices [0:10] (Expecting Nulls/Zeros?):")
    print(sym0[0:10])
    
    # 2. 检查中间部分 (DC Carrier)
    # 通常索引 128 附近
    print(f"\nIndices [125:135] (Center/DC check):")
    print(sym0[125:135])
    
    # 3. 检查第一个有效数据块 (Skip Nulls)
    # 假设前 6-7 个是 0，我们找第 10 个附近的非零值
    # 打印前 5 个非零数据值，用于确认数据是否仅仅是移位了
    nonzero_indices = np.nonzero(np.abs(sym0) > 1e-5)[0]
    if len(nonzero_indices) > 0:
        first_idx = nonzero_indices[0]
        print(f"\nFirst Non-Zero Data starts at Index [{first_idx}]:")
        print(sym0[first_idx : first_idx+10])
    else:
        print("\n❌ WARNING: Symbol 0 appears to be all zeros!")
    print(f"{'#'*60}")
    # ============================================================

    # --- Step 4: IFFT (NPU) ---
    print("\n[Step 4] Running IFFT on NPU...")
    ifft_in_np = np.stack([tx_freq_frame.real, tx_freq_frame.imag], axis=1).astype(np.float32)
    
    # ================= [DEBUG 3] IFFT 输入检查 =================
    # 确保送入 NPU 的内存布局正确
    print(f"\n[DEBUG 3] NPU Input Tensor Check (First Symbol, Real Part)")
    print(ifft_in_np[0, 0, 0:10]) # Batch 0, Real Channel, First 10 points
    # ===========================================================
    
    time_domain_raw = ifft_op.forward(ifft_in_np) 
    tx_time_frame_raw = time_domain_raw[:, 0, :] + 1j * time_domain_raw[:, 1, :]

    # 【关键修改】：应用 16 倍补偿
    tx_time_frame = tx_time_frame_raw * 16.0
    
    # 归一化
    tx_time_frame = normalize_and_clip(tx_time_frame) 

    # 分析数据分布
    analyze_ifft_distribution(tx_time_frame, tag="Post-16x-Compensation")

    # --- Step 5: 导出时域信号 ---
    tx_time_frame.astype(np.complex64).tofile(FILE_TX_OUT_TIME)
    print(f"\n[Step 5] Data Export: Time domain signal saved to {FILE_TX_OUT_TIME}")
    
    ifft_op.release()

    return tx_time_frame

if __name__ == "__main__":
    run_tx_full_verification()