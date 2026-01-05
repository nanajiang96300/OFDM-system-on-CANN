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

# ==================== 全局配置 ====================
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
BATCH_SIZE = 1192
N_FFT = 256

LDPC_INPUT_TOTAL   = NUM_CHUNKS * M * K     # 786,432
LDPC_OUTPUT_TOTAL  = NUM_CHUNKS * M * N     # 1,572,864
OFDM_CAPACITY_BITS = 1573440 
NUM_DATA_CARRIERS  = 220
PADDING_LEN        = OFDM_CAPACITY_BITS - LDPC_OUTPUT_TOTAL

FILE_INPUT  = "./input/x1_gm.bin"
FILE_MATRIX = "./input/matrix_G.bin"
FILE_GOLDEN = "./output/golden.bin"
# 新增：导出给接收端使用的频域数据路径
FILE_TX_OUT = "./output/tx_out_freq.bin"

_QAM64_LUT = np.array([-7, -5, -1, -3, 7, 5, 1, 3], dtype=np.float32) / np.sqrt(42.0)

# ==================== 极致优化处理类 ====================

class CPUQAM64Modulator:
    def modulate(self, bits_in):
        """位移查表法调制"""
        n_syms = bits_in.size // 6
        bits = bits_in.reshape(n_syms, 6).astype(np.int8)
        val_i = (bits[:, 0] << 2) + (bits[:, 1] << 1) + bits[:, 2]
        val_q = (bits[:, 3] << 2) + (bits[:, 4] << 1) + bits[:, 5]
        return (_QAM64_LUT[val_i] + 1j * _QAM64_LUT[val_q]).astype(np.complex64)

class CPUQAM64Demodulator:
    def __init__(self):
        """用于验证的硬解调器"""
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

class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        """预分配缓存 + 扁平化索引映射"""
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

    def map_to_frame(self, data_symbols):
        self.frame_buffer.ravel()[self.flat_data_indices] = data_symbols.ravel()
        return self.frame_buffer

# ==================== 辅助加载函数 ====================
def load_and_tile_data(path, single_size, target_size, dtype_hint=np.int8):
    if not os.path.exists(path): return None
    file_bytes = os.path.getsize(path)
    dtype = np.int16 if file_bytes in [single_size*2, target_size*2] else dtype_hint
    data = np.fromfile(path, dtype=dtype)
    if dtype == np.int16: data = data.astype(np.int8)
    if data.size == single_size: data = np.tile(data, NUM_CHUNKS)
    return data

# ==================== 主验证流程 ====================
def run_tx_full_verification():
    acl.init()
    torch.npu.set_device(0)
    
    # 1. 资源加载
    x1_bits = load_and_tile_data(FILE_INPUT, M*K, LDPC_INPUT_TOTAL)
    h_matrix = np.fromfile(FILE_MATRIX, dtype=np.int8)
    golden = load_and_tile_data(FILE_GOLDEN, M*N, LDPC_OUTPUT_TOTAL, np.int16)
    
    modulator = CPUQAM64Modulator()
    demodulator = CPUQAM64Demodulator()
    mapper = OFDMFrameMapper()

    print(f"\n{'='*85}\n🚀 TX Step: LDPC -> Padding -> QAM -> Optimized OFDM Mapping (Full Verification)\n{'='*85}")

    # --- Step 1: LDPC (NPU) ---
    in_tensor = torch.from_numpy(x1_bits.reshape(NUM_CHUNKS*M, K)).to("npu:0").contiguous()
    h_tensor = torch.from_numpy(h_matrix.reshape(K, N)).to("npu:0").contiguous()
    enc_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, h_tensor)
    torch.npu.synchronize()
    enc_bits = enc_tensor.cpu().numpy().flatten().astype(np.int8)
    
    # 验证 LDPC
    err_ldpc = np.sum(enc_bits != golden)
    print(f"[Verify 1] LDPC Encoding: {'✅ PASSED' if err_ldpc == 0 else f'❌ FAILED (Errors: {err_ldpc})'}")

    # --- Step 2: Padding & QAM ---
    padded_bits = np.concatenate([enc_bits, np.zeros(PADDING_LEN, dtype=np.int8)])
    qam_syms = modulator.modulate(padded_bits)
    
    # 验证 QAM 映射
    demod_check = demodulator.demodulate(qam_syms)
    err_qam = np.sum(demod_check != padded_bits)
    print(f"[Verify 2] QAM Modulation: {'✅ PASSED' if err_qam == 0 else f'❌ FAILED (Errors: {err_qam})'}")

    # --- Step 3: OFDM Mapping ---
    t0 = time.perf_counter()
    tx_freq_frame = mapper.map_to_frame(qam_syms)
    t_map = (time.perf_counter() - t0) * 1000
    
    print(f"[Timing] Optimized OFDM Mapping Time: {t_map:.4f} ms")

    # --- Step 4: OFDM 结构验证 ---
    data_energy = np.mean(np.abs(tx_freq_frame[:, mapper.data_indices_single])**2)
    pilot_energy = np.mean(np.abs(tx_freq_frame[:, mapper.pilot_indices])**2)
    guard_energy = np.sum(np.abs(tx_freq_frame[:, :7])) + np.sum(np.abs(tx_freq_frame[:, 250:]))
    dc_energy = np.sum(np.abs(tx_freq_frame[:, 125:132]))
    
    print(f"[Verify 3] Frame Structure:")
    print(f"    - Data Energy:  {data_energy:.4f} (Expected ~1.0)")
    print(f"    - Pilot Energy: {pilot_energy:.4f} (Expected 1.0)")
    print(f"    - Guard Energy: {guard_energy:.4f} (Expected 0.0)")
    print(f"    - DC Energy:    {dc_energy:.4f} (Expected 0.0)")

    # --- Step 5: 最终全链路一致性校验 ---
    extracted_syms = tx_freq_frame[:, mapper.data_indices_single].flatten()
    final_bits = demodulator.demodulate(extracted_syms)
    
    err_final = np.sum(final_bits != padded_bits)
    print(f"[Verify 4] End-to-End Integrity: {'✅ PASSED' if err_final == 0 else f'❌ FAILED (Errors: {err_final})'}")

    # --- [Step 6]：导出频域数据给接收端 ---
    # tx_freq_frame 形状为 (1192, 256)，类型为 complex64
    # 使用 np.tofile 保存为二进制，接收端读取时需按 complex64 (即 interleaved float32) 解析
    tx_freq_frame.tofile(FILE_TX_OUT)
    print(f"\n[Step 6] Data Export: Frequency domain frame saved to {FILE_TX_OUT}")
    print(f"    - Export Shape: {tx_freq_frame.shape}")
    print(f"    - Export Dtype: {tx_freq_frame.dtype}")

    if err_ldpc == 0 and err_qam == 0 and err_final == 0:
        print(f"\n{'='*85}\n🎉 SUCCESS: All TX stages verified. File is ready for RX.\n{'='*85}")
    else:
        print(f"\n{'='*85}\n⚠️ ERROR: Pipeline validation failed. Do not use exported file.\n{'='*85}")

    return tx_freq_frame

if __name__ == "__main__":
    run_tx_full_verification()