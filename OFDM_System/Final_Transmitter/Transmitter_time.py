import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import ctypes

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
FILE_TX_OUT_TIME = "./output/tx_out_time.bin" 

# 引用自定义算子
sys.path.append(os.getcwd())
try:
    from pybind import ldpc_encode_custom
    from pybind import qam64_mod_custom
except ImportError:
    print("⚠️ 无法导入自定义算子，请确保 pybind 目录及编译好的 so 文件在当前路径下。")

# ==================== ACL 处理器 ====================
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
        if self.io_res:
            acl.rt.free(self.io_res["input_dev"])
            for dev in self.io_res["out_dev"]: acl.rt.free(dev)
        if self.model_id:
            acl.mdl.unload(self.model_id)

# ==================== 映射处理类 ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        pilot_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
        self.pilot_indices = sorted([128 - x for x in pilot_offsets] + [128 + x for x in pilot_offsets])
        excluded = set(self.pilot_indices) | set(range(0, 7)) | set(range(250, 256)) | set(range(125, 132))
        self.data_indices_single = np.array([i for i in range(N_FFT) if i not in excluded], dtype=np.int32)
        
        self.frame_buffer = np.zeros((batch_size, N_FFT), dtype=np.complex64)
        pilot_values = np.array([
            0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
            0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
            -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
            0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
        ], dtype=np.complex64)
        self.frame_buffer[:, self.pilot_indices] = pilot_values
        row_offsets = np.arange(batch_size)[:, None] * N_FFT
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_to_frame(self, real, imag):
        data_syms = (real + 1j * imag).astype(np.complex64)
        self.frame_buffer.ravel()[self.flat_data_indices] = data_syms.ravel()
        return self.frame_buffer

# ==================== 辅助函数 ====================
def load_and_tile_data(path, single_size, target_size, dtype_hint=np.int8):
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {path}")
        return np.zeros(target_size, dtype=dtype_hint)
    data = np.fromfile(path, dtype=dtype_hint)
    if data.size == single_size: data = np.tile(data, NUM_CHUNKS)
    return data[:target_size]

# ==================== 核心单次流水执行 ====================
def run_tx_pipeline(x1_bits, h_tensor, mapper, ifft_op, padding_np):
    """包含从 LDPC 到 IFFT 的全流程，不包含文件 IO"""
    # 1. LDPC Encoding
    in_tensor = torch.from_numpy(x1_bits.reshape(NUM_CHUNKS*M, K)).to("npu:0").contiguous()
    enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
    
    # 2. QAM Modulation
    enc_bits_cpu = enc_tensor.cpu().numpy().flatten().astype(np.int8)
    qam_in_bits_np = np.concatenate([enc_bits_cpu, padding_np]).astype(np.uint8)
    qam_in_npu = torch.from_numpy(qam_in_bits_np).to("npu:0").contiguous()
    qam_real_npu, qam_imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
    
    # 3. OFDM Mapping
    qam_real_cpu = qam_real_npu.cpu().float().numpy()
    qam_imag_cpu = qam_imag_npu.cpu().float().numpy()
    tx_freq_frame = mapper.map_to_frame(qam_real_cpu, qam_imag_cpu)
    
    # 4. IFFT (ACL Model)
    ifft_in_np = np.stack([tx_freq_frame.real, tx_freq_frame.imag], axis=1).astype(np.float32)
    time_domain_raw = ifft_op.forward(ifft_in_np) 
    
    # 必须同步，确保 NPU 任务完成，计时才准确
    torch.npu.synchronize()
    return time_domain_raw

# ==================== 测试主程序 ====================
def main_benchmark():
    # 环境初始化
    acl.init()
    torch.npu.set_device(0)
    
    # 资源预加载 (不计入耗时)
    print("[Init] Loading IFFT Model and Data...")
    ifft_op = FFTProcessor("model/idft256_mat_1192.om")
    x1_bits = load_and_tile_data(FILE_INPUT, M*K, LDPC_INPUT_TOTAL)
    h_matrix = np.fromfile(FILE_MATRIX, dtype=np.int8)
    h_tensor = torch.from_numpy(h_matrix.reshape(K, N)).to("npu:0").contiguous()
    mapper = OFDMFrameMapper()
    padding_np = np.zeros(PADDING_LEN, dtype=np.int8)

    WARMUP_COUNT = 20
    TEST_COUNT = 30

    # --- 1. 预热 ---
    print(f"🚀 Warm-up: Running {WARMUP_COUNT} iterations...")
    for _ in range(WARMUP_COUNT):
        _ = run_tx_pipeline(x1_bits, h_tensor, mapper, ifft_op, padding_np)
    
    # --- 2. 正式测试 ---
    print(f"🔥 Benchmark: Running {TEST_COUNT} iterations...")
    latencies = []
    
    for i in range(TEST_COUNT):
        # 清理异步流并计时
        torch.npu.synchronize()
        t_start = time.perf_counter()
        
        _ = run_tx_pipeline(x1_bits, h_tensor, mapper, ifft_op, padding_np)
        
        t_end = time.perf_counter()
        latencies.append((t_end - t_start) * 1000) # ms
        
        if (i+1) % 5 == 0:
            print(f"   Completed {i+1}/{TEST_COUNT} iterations...")

    # --- 3. 统计结果 ---
    avg_latency = np.mean(latencies)
    print("\n" + "="*60)
    print(f"📊 OFDM Transmitter Performance (Full Frame)")
    print("-" * 60)
    print(f"Average Latency : {avg_latency:.4f} ms")
    print(f"Max Latency     : {np.max(latencies):.4f} ms")
    print(f"Min Latency     : {np.min(latencies):.4f} ms")
    print(f"Std Deviation   : {np.std(latencies):.4f} ms")
    print("-" * 60)
    print(f"Estimated Throughput: {LDPC_INPUT_TOTAL / (avg_latency/1000) / 1e6:.2f} Mbps")
    print("="*60)

    # 导出最后一帧数据确认正确性
    last_frame = _
    tx_time_frame = last_frame[:, 0, :] + 1j * last_frame[:, 1, :]
    tx_time_frame.astype(np.complex64).tofile(FILE_TX_OUT_TIME)
    print(f"\n[Done] Last frame saved to {FILE_TX_OUT_TIME}")

    # 资源释放
    ifft_op.release()
    # acl.finalize()

if __name__ == "__main__":
    main_benchmark()