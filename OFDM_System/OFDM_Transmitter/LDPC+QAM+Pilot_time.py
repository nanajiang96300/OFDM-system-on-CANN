import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time

# 引用自定义算子模块
sys.path.append(os.getcwd())
try:
    from pybind import ldpc_encode_custom
    from pybind import qam64_mod_custom 
except ImportError:
    pass

# ==================== 配置与维度 ====================
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
BATCH_SIZE = 1192
N_FFT = 256
LDPC_OUTPUT_TOTAL = NUM_CHUNKS * M * N
PADDING_LEN = 576  # 1573440 - 1572864

WARMUP_ITERS = 20   # 预热次数
TEST_ITERS = 100    # 测试循环次数

# ==================== 极速映射器 ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        """预分配缓存 + 扁平化索引映射"""
        pilot_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
        self.pilot_indices = sorted([128 - x for x in pilot_offsets] + [128 + x for x in pilot_offsets])
        excluded = set(self.pilot_indices) | set(range(0, 7)) | set(range(250, 256)) | set(range(125, 132))
        self.data_indices_single = np.array([i for i in range(N_FFT) if i not in excluded], dtype=np.int32)
        
        self.frame_buffer = np.zeros((batch_size, N_FFT), dtype=np.complex64)
        # 初始化导频
        pilot_values = np.array([0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j] * 4, dtype=np.complex64)
        self.frame_buffer[:, self.pilot_indices] = pilot_values
        
        row_offsets = np.arange(batch_size)[:, None] * N_FFT
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_to_frame(self, data_symbols):
        self.frame_buffer.ravel()[self.flat_data_indices] = data_symbols.ravel()
        return self.frame_buffer

# ==================== 性能测试程序 ====================
def run_tx_performance_benchmark():
    acl.init()
    torch.npu.set_device(0)
    device = "npu:0"
    
    # --- 资源加载 ---
    x1_bits = np.random.randint(0, 2, (NUM_CHUNKS * M * K), dtype=np.int8)
    h_matrix = np.random.randint(0, 2, (K, N), dtype=np.int8)
    mapper = OFDMFrameMapper()

    # 准备初始 Tensor
    in_tensor = torch.from_numpy(x1_bits.reshape(NUM_CHUNKS*M, K)).to(device).contiguous()
    h_tensor = torch.from_numpy(h_matrix).to(device).contiguous()

    # --- 1. 预热阶段 ---
    print(f"🔥 正在预热 NPU ({WARMUP_ITERS} 次)...")
    for _ in range(WARMUP_ITERS):
        enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
        enc_bits_cpu = enc_tensor.cpu().numpy().flatten().astype(np.uint8)
        padded_bits = np.concatenate([enc_bits_cpu, np.zeros(PADDING_LEN, dtype=np.uint8)])
        qam_in_npu = torch.from_numpy(padded_bits).to(device).contiguous()
        real_npu, imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
        _ = mapper.map_to_frame((real_npu.cpu().float().numpy() + 1j).astype(np.complex64))
    torch.npu.synchronize()
    print("✅ 预热完成。")

    # --- 2. 正式循环测试 ---
    print(f"⏱️  开始全链路性能测试 ({TEST_ITERS} 次循环)...")
    t_ldpc, t_d2h_pad, t_h2d_qam, t_d2h_merge, t_mapping = [], [], [], [], []

    for i in range(TEST_ITERS):
        # M1: LDPC Encoding (NPU)
        torch.npu.synchronize()
        start = time.perf_counter()
        enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
        torch.npu.synchronize()
        t_ldpc.append(time.perf_counter() - start)

        # M2: D2H + CPU Padding
        start = time.perf_counter()
        enc_bits_cpu = enc_tensor.cpu().numpy().flatten().astype(np.uint8) # 包含 D2H 搬运
        padded_bits = np.concatenate([enc_bits_cpu, np.zeros(PADDING_LEN, dtype=np.uint8)])
        t_d2h_pad.append(time.perf_counter() - start)

        # M3: H2D + QAM Modulation (NPU)
        start = time.perf_counter()
        qam_in_npu = torch.from_numpy(padded_bits).to(device).contiguous() # 包含 H2D 搬运
        real_npu, imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
        torch.npu.synchronize()
        t_h2d_qam.append(time.perf_counter() - start)

        # M4: D2H + Complex Merge
        start = time.perf_counter()
        real_cpu = real_npu.cpu().float().numpy().flatten()
        imag_cpu = imag_npu.cpu().float().numpy().flatten()
        qam_syms = (real_cpu + 1j * imag_cpu).astype(np.complex64)
        t_d2h_merge.append(time.perf_counter() - start)

        # M5: OFDM Mapping (CPU)
        start = time.perf_counter()
        tx_freq_frame = mapper.map_to_frame(qam_syms)
        t_mapping.append(time.perf_counter() - start)

    # --- 3. 数据分析与报告 ---
    def get_ms(ts): return np.mean(ts) * 1000

    ms_ldpc = get_ms(t_ldpc)
    ms_pad  = get_ms(t_d2h_pad)
    ms_qam  = get_ms(t_h2d_qam)
    ms_merge = get_ms(t_d2h_merge)
    ms_map  = get_ms(t_mapping)
    total_ms = ms_ldpc + ms_pad + ms_qam + ms_merge + ms_map

    print(f"\n{'模块名称':<35} | {'平均耗时 (ms)':<15} | {'耗时占比':<10}")
    print("-" * 70)
    print(f"{'1. LDPC Encoding (NPU算子)':<35} | {ms_ldpc:12.4f} ms | {ms_ldpc/total_ms*100:8.2f}%")
    print(f"{'2. D2H搬运 + CPU补零':<35} | {ms_pad:12.4f} ms | {ms_pad/total_ms*100:8.2f}%")
    print(f"{'3. H2D搬运 + QAM调制 (NPU算子)':<35} | {ms_qam:12.4f} ms | {ms_qam/total_ms*100:8.2f}%")
    print(f"{'4. D2H搬运 + 复数合并':<35} | {ms_merge:12.4f} ms | {ms_merge/total_ms*100:8.2f}%")
    print(f"{'5. OFDM频域映射 (CPU优化版)':<35} | {ms_map:12.4f} ms | {ms_map/total_ms*100:8.2f}%")
    print("-" * 70)
    print(f"{'全链路总计 (Total)':<35} | {total_ms:12.4f} ms | 100.00%")
    print(f"{'系统实时吞吐量':<35} | {LDPC_OUTPUT_TOTAL/(total_ms/1000)/1e6:12.2f} Mbps")
    print(f"{'='*90}\n")

if __name__ == "__main__":
    run_tx_performance_benchmark()