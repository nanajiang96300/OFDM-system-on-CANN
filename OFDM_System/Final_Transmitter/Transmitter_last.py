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

# ==================== ACL 处理器 (保持不变) ====================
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

# ==================== 映射处理类 (关键修改: 同步到验证版逻辑) ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        
        # --- 1. 对齐索引 (与验证版/MATLAB 一致) ---
        # MATLAB: pilot_sub_index = [-120,-104,...,120] + 129
        # Python Index = MATLAB Index - 1 = (Offset + 129) - 1 = Offset + 128
        pilot_offsets = [-120, -104, -88, -72, -56, -40, -24, -8, 8, 24, 40, 56, 72, 88, 104, 120]
        self.pilot_indices = np.array([128 + x for x in pilot_offsets], dtype=np.int32)
        
        # --- 2. 修正保护间隔 (与验证版/MATLAB 一致) ---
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
        
        # --- 3. 修正导频值 (与验证版/MATLAB 一致) ---
        # MATLAB: pilot_seq = [-1,1,-1,1...];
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

# ==================== 主验证流程 ====================
def run_tx_full_verification():
    acl.init()
    torch.npu.set_device(0)
    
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

    # --- Step 2: Padding & QAM (NPU) ---
    t_qam_s = time.perf_counter()
    padding_np = np.zeros(PADDING_LEN, dtype=np.int8)
    qam_in_bits_np = np.concatenate([enc_bits_cpu, padding_np]).astype(np.uint8)
    
    # 转为 NPU Tensor
    qam_in_npu = torch.from_numpy(qam_in_bits_np).to("npu:0").contiguous()
    
    # 执行 NPU QAM 调制
    # 注意：这里的 qam64_mod_custom 应该已经包含了幅度补偿 (1/sqrt(42))
    # 你提到 "我的QAM调制算子是有幅度补偿的"，所以这里直接使用即可
    qam_real_npu, qam_imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
    
    torch.npu.synchronize()
    t_qam = (time.perf_counter() - t_qam_s) * 1000
    print(f"[Timing] NPU QAM Modulation: {t_qam:.4f} ms")

    # --- Step 3: OFDM Mapping (Hybrid) ---
    qam_real_cpu = qam_real_npu.cpu().float().numpy()
    qam_imag_cpu = qam_imag_npu.cpu().float().numpy()

    t_map_s = time.perf_counter()
    tx_freq_frame = mapper.map_to_frame(qam_real_cpu, qam_imag_cpu)
    
    # 导出频域数据 (用于 debug)
    tx_freq_frame.tofile("./output/tx_freq_domain.bin")
    
    t_map = (time.perf_counter() - t_map_s) * 1000
    print(f"[Timing] Optimized OFDM Mapping: {t_map:.4f} ms")

    # --- Step 4: IFFT (NPU) ---
    print("\n[Step 4] Running IFFT on NPU...")
    ifft_in_np = np.stack([tx_freq_frame.real, tx_freq_frame.imag], axis=1).astype(np.float32)
    
    time_domain_raw = ifft_op.forward(ifft_in_np) 
    tx_time_frame_raw = time_domain_raw[:, 0, :] + 1j * time_domain_raw[:, 1, :]

    # 【关键修改】：应用 16 倍补偿 (sqrt(256))
    # 这是 IFFT 的标准数学增益补偿，必须加
    tx_time_frame = tx_time_frame_raw * 16.0
    
    # 简单的幅度检查
    max_val = np.max(np.abs(tx_time_frame))
    print(f"[Check] Time Domain Max Amplitude: {max_val:.4f}")

    # --- Step 5: 导出时域信号 ---
    tx_time_frame.astype(np.complex64).tofile(FILE_TX_OUT_TIME)
    print(f"\n[Step 5] Data Export: Time domain signal saved to {FILE_TX_OUT_TIME}")
    
    ifft_op.release()

    return tx_time_frame

if __name__ == "__main__":
    run_tx_full_verification()