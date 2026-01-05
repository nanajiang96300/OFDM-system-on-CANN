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
    from pybind import ldpc_encode_custom
except ImportError:
    pass

# ==================== 配置参数 ====================
# 单帧维度与聚合配置
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
OFDM_CAPACITY_BITS = 1573440 
LDPC_OUTPUT_TOTAL  = NUM_CHUNKS * M * N  # 1,572,864 bits
PADDING_LEN        = OFDM_CAPACITY_BITS - LDPC_OUTPUT_TOTAL # 576 bits

# 测试配置
WARMUP_ITERS = 5
TEST_ITERS = 10

# 文件路径
FILE_INPUT  = "./input/LDPC_input.bin"
FILE_MATRIX = "./input/LDPC_H_Matrix.bin"
FILE_GOLDEN = "./output/LDPC_golden.bin"

# 预计算 64-QAM 查表 (Gray 映射电平)
_QAM64_LUT = np.array([-7, -5, -1, -3, 7, 5, 1, 3], dtype=np.float32) / np.sqrt(42.0)

# ==================== 核心处理类 ====================

class CPUQAM64Modulator:
    def modulate(self, bits_in):
        """极致优化版 QAM64 调制 (位移+查表法)"""
        n_syms = bits_in.size // 6
        bits = bits_in.reshape(n_syms, 6).astype(np.int8)
        
        # 整数位移计算索引 (b0*4 + b1*2 + b2)
        val_i = (bits[:, 0] << 2) + (bits[:, 1] << 1) + bits[:, 2]
        val_q = (bits[:, 3] << 2) + (bits[:, 4] << 1) + bits[:, 5]
        
        # Fancy Indexing 查表
        real = _QAM64_LUT[val_i]
        imag = _QAM64_LUT[val_q]
        return (real + 1j * imag).astype(np.complex64)

class CPUQAM64Demodulator:
    def __init__(self):
        """向量化查表解调器 (用于验证)"""
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.gray_map = np.array([
            [0,0,0], [0,0,1], [0,1,1], [0,1,0], 
            [1,1,0], [1,1,1], [1,0,1], [1,0,0]
        ], dtype=np.uint8)
        self.norm_factor = np.sqrt(42.0)

    def demodulate(self, syms):
        r = syms.real * self.norm_factor
        i = syms.imag * self.norm_factor
        idx_r = np.digitize(r, self.thresholds)
        idx_i = np.digitize(i, self.thresholds)
        return np.concatenate([self.gray_map[idx_r], self.gray_map[idx_i]], axis=-1).flatten()

# ==================== 辅助加载函数 ====================
def load_and_tile_data(path, single_size, target_size, dtype_hint=np.int8):
    if not os.path.exists(path): return None
    file_bytes = os.path.getsize(path)
    dtype = np.int16 if file_bytes in [single_size*2, target_size*2] else dtype_hint
    data = np.fromfile(path, dtype=dtype)
    if dtype == np.int16: data = data.astype(np.int8)
    if data.size == single_size: data = np.tile(data, NUM_CHUNKS)
    return data

# ==================== 主测试程序 ====================
def run_tx_performance_test():
    acl.init()
    torch.npu.set_device(0)
    
    # --- Step 0: 资源准备 ---
    x1_bits = load_and_tile_data(FILE_INPUT, M*K, NUM_CHUNKS*M*K)
    h_matrix = np.fromfile(FILE_MATRIX, dtype=np.int8)
    golden = load_and_tile_data(FILE_GOLDEN, M*N, LDPC_OUTPUT_TOTAL, np.int16)
    
    if x1_bits is None or h_matrix is None or golden is None: return

    modulator = CPUQAM64Modulator()
    demodulator = CPUQAM64Demodulator()

    # 转为 NPU Tensor
    in_tensor = torch.from_numpy(x1_bits.reshape(NUM_CHUNKS*M, K)).to("npu:0").contiguous()
    h_tensor = torch.from_numpy(h_matrix.reshape(K, N)).to("npu:0").contiguous()

    # --- Step 1: 预热 (Warm-up) ---
    print(f"🔥 正在进行 NPU 预热 ({WARMUP_ITERS} 次)...")
    for _ in range(WARMUP_ITERS):
        enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
        enc_bits = enc_tensor.cpu().numpy().flatten().astype(np.int8)
        padded_bits = np.concatenate([enc_bits, np.zeros(PADDING_LEN, dtype=np.int8)])
        _ = modulator.modulate(padded_bits)
    torch.npu.synchronize()
    print("✅ 预热完成。")

    # --- Step 2: 循环测试 (Timing) ---
    print(f"⏱️ 正在测试性能 (循环 {TEST_ITERS} 次)...")
    
    ldpc_times, padding_times, qam_times = [], [], []

    for i in range(TEST_ITERS):
        # A. LDPC 编码
        torch.npu.synchronize()
        t0 = time.perf_counter()
        enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
        torch.npu.synchronize()
        t1 = time.perf_counter()
        ldpc_times.append(t1 - t0)

        # B. 数据回传与补零
        # 注意：回传也是链路开销的一部分
        enc_bits = enc_tensor.cpu().numpy().flatten().astype(np.int8)
        t2 = time.perf_counter()
        padded_bits = np.concatenate([enc_bits, np.zeros(PADDING_LEN, dtype=np.int8)])
        t3 = time.perf_counter()
        padding_times.append(t3 - t2)

        # C. QAM 调制
        t4 = time.perf_counter()
        qam_syms = modulator.modulate(padded_bits)
        t5 = time.perf_counter()
        qam_times.append(t5 - t4)

    # --- Step 3: 性能分析报告 ---
    avg_ldpc = np.mean(ldpc_times) * 1000
    avg_pad  = np.mean(padding_times) * 1000
    avg_qam  = np.mean(qam_times) * 1000
    total_ms = avg_ldpc + avg_pad + avg_qam

    print(f"\n{'='*80}")
    print(f"🚀 发射端链路性能报告 (12组聚合, {OFDM_CAPACITY_BITS} 比特)")
    print(f"{'='*80}")
    print(f"1. LDPC Encoding (NPU):   {avg_ldpc:10.4f} ms")
    print(f"2. Bit Padding (CPU):     {avg_pad:10.4f} ms")
    print(f"3. QAM Modulation (CPU):  {avg_qam:10.4f} ms")
    print(f"{'-'*80}")
    print(f"   总计耗时 (Total):      {total_ms:10.4f} ms")
    print(f"   链路吞吐量:             {LDPC_OUTPUT_TOTAL / (total_ms/1000) / 1e6:10.2f} Mbps")
    print(f"{'='*80}")

    # --- Step 4: 结果终验 ---
    print("\n[Final Verification]")
    err_ldpc = np.sum(enc_bits != golden)
    demod_check = demodulator.demodulate(qam_syms)
    err_mod = np.sum(demod_check != padded_bits)
    
    if err_ldpc == 0 and err_mod == 0:
        print("✅ 全链路数据验证通过 (LDPC 与 QAM 映射均无误码)！")
    else:
        print(f"❌ 验证失败！LDPC错误: {err_ldpc}, QAM错误: {err_mod}")

if __name__ == "__main__":
    run_tx_performance_test()