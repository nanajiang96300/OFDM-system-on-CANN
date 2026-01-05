import numpy as np
import torch
import torch_npu
import acl
import os
import sys

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from ls_estimator_op import LSEstimator
    from pybind import zf_equalization
    from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 配置 ====================
BATCH_SIZE = 1192
N_FFT = 256
CORE_NUM = 8
BATCH_PER_CORE = 149

# 维度定义 (严格按照图片)
OFDM_CAPACITY_BITS = 1573440  # 1192 * 220 * 6
LDPC_TOTAL_BITS    = 1572864  # 12 * 256 * 512 (3072行)
PADDING_BITS_LEN   = OFDM_CAPACITY_BITS - LDPC_TOTAL_BITS # 576 bits

LDPC_K = 512
LDPC_N = 256 
LDPC_ROWS = 3072 # 12 * 256
LDPC_ITER = 20

# 导频配置
PILOT_OFFSETS = [117, 103, 89, 75, 57, 39, 25, 11]
VISUAL_CENTER = 128
QPSK_PILOT_VALUES = np.array([
    0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
    -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
    0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
], dtype=np.complex64)

# ==================== 数据加载辅助函数 ====================
def load_bin_data(path, shape, dtype=np.int8):
    """读取二进制文件并调整形状"""
    if not os.path.exists(path):
        print(f"❌ Error: File {path} not found!")
        return None
    raw = np.fromfile(path, dtype=dtype)
    expected = np.prod(shape)
    
    # 循环填充或截断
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
        bits_r = self.gray_map[idx_r]
        bits_i = self.gray_map[idx_i]
        bits = np.concatenate([bits_r, bits_i], axis=-1)
        return bits

def qam64_modulate_bits(bits_in):
    """将比特流 (0/1) 调制为 64QAM 符号"""
    # bits_in shape: (N, ) -> (N/6, 6)
    num_symbols = bits_in.size // 6
    bits_reshaped = bits_in.reshape(num_symbols, 6)
    
    # 灰度映射表 (反向)
    # 简单实现：将比特转为整数索引，然后查表
    # 这里为了简单，假设输入比特已经能够对应 Gray 码
    # 实际工程通常预存 lookup table。这里简化处理：
    # 假设输入 bits 已经是 Gray 映射后的逻辑
    
    # 构造标准映射表
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7]) / np.sqrt(42.0)
    # 000->-7, 001->-5, 011->-3, 010->-1, 110->1, 111->3, 101->5, 100->7
    # 对应的十进制索引: 0->0, 1->1, 3->2, 2->3, 6->4, 7->5, 5->6, 4->7
    gray_decode_map = {0:0, 1:1, 3:2, 2:3, 6:4, 7:5, 5:6, 4:7}
    
    # 分割 I/Q
    bits_i = bits_reshaped[:, :3]
    bits_q = bits_reshaped[:, 3:]
    
    # 二进制转十进制
    val_i = bits_i[:,0]*4 + bits_i[:,1]*2 + bits_i[:,2]
    val_q = bits_q[:,0]*4 + bits_q[:,1]*2 + bits_q[:,2]
    
    # 映射到电平索引
    idx_i = np.array([gray_decode_map[v] for v in val_i])
    idx_q = np.array([gray_decode_map[v] for v in val_q])
    
    symbols = levels[idx_i] + 1j * levels[idx_q]
    return symbols.astype(np.complex64)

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
    print(f"[System] System Validation Loopback (With Valid LDPC Codewords)")
    print(f"[System] Pipeline: LDPC_input -> Padding -> Mod -> Channel -> Demod -> Depad -> LDPC -> Verify")
    
    # ==================== Step 0: 准备数据 ====================
    # 1. 加载 H 矩阵
    h_matrix = load_bin_data("./input/LDPC_H_Matrix.bin", (LDPC_K, LDPC_N), dtype=np.int8)
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")
    
    # 2. 加载 Golden (期望的解码结果/信息位)
    golden_bits = load_bin_data("./output/LDPC_golden.bin", (LDPC_ROWS, LDPC_K), dtype=np.int8)
    
    # 3. 加载 LDPC 编码后的码字 (发射机输入)
    # LDPC_input.bin 大小应该是 3072 * 512 = 1,572,864
    tx_valid_bits = load_bin_data("./input/LDPC_input.bin", (LDPC_TOTAL_BITS,), dtype=np.int8)
    
    # 确保 tx_valid_bits 是 0/1 (如果文件里是 LLR 或 0/255，需要处理)
    # 假设文件已经是 0/1 格式。如果是 LLR (>0 为 0, <0 为 1)，请取消下面注释
    # tx_valid_bits = (tx_valid_bits < 0).astype(np.int8) 
    
    if tx_valid_bits is None or h_matrix is None:
        return

    # ==================== Step 1: 发送端处理 (TX) ====================
    print(f"\n[Step 1] Transmitter Processing...")
    
    # 1.1 补零 (Padding)
    # 将 1,572,864 -> 1,573,440 (补 576 个 0)
    padding = np.zeros(PADDING_BITS_LEN, dtype=np.int8)
    tx_bits_padded = np.concatenate([tx_valid_bits, padding])
    
    print(f"    Raw LDPC Bits: {tx_valid_bits.size}")
    print(f"    Padded Bits:   {tx_bits_padded.size} (Filled with {PADDING_BITS_LEN} zeros)")
    
    # 1.2 QAM 调制
    x_data_symbols = qam64_modulate_bits(tx_bits_padded)
    # Reshape to (BATCH, DATA_CARRIERS) -> (1192, 220)
    x_data_symbols = x_data_symbols.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
    
    # 1.3 组帧
    x_tx = np.zeros((BATCH_SIZE, N_FFT), dtype=np.complex64)
    x_tx[:, DATA_INDICES] = x_data_symbols
    for i, pilot_idx in enumerate(PILOT_INDICES):
        x_tx[:, pilot_idx] = QPSK_PILOT_VALUES[i]

    # ==================== Step 2: 信道传输 ====================
    print(f"\n[Step 2] Simulating channel (Strong LOS for Logic Check)...")
    # 使用强 LOS 信道确保无误码，以验证流程正确性
    N_TAPS = 2
    h_time = (np.random.randn(BATCH_SIZE, N_TAPS) + 
              1j * np.random.randn(BATCH_SIZE, N_TAPS)).astype(np.complex64)
    h_time[:, 0] += 100.0 + 0j  # 极强主径
    h_time = h_time / np.sqrt(np.sum(np.abs(h_time)**2, axis=1, keepdims=True))
    h_true = np.fft.fft(h_time, n=N_FFT, axis=1).astype(np.complex64)
    y_rx = h_true * x_tx
    
    # ==================== Step 3-5: 接收机前端 ====================
    print(f"\n[Step 3-5] RX Front-end (LS -> ZF)...")
    p_rx = y_rx[:, PILOT_INDICES]
    p_npu = torch.from_numpy(np.ascontiguousarray(np.concatenate([p_rx.real, p_rx.imag], axis=1))).npu().half()
    
    m_real_np = np.fromfile("./input/LS_x2.bin", dtype=np.float16).reshape(32, 512)
    m_npu = torch.from_numpy(m_real_np).npu().contiguous()
    
    ls_est = LSEstimator(batch_size=BATCH_SIZE)
    h_combined = ls_est.run(p_npu, m_npu)
    h_cpu = h_combined.cpu().float()
    h_r_est, h_i_est = h_cpu[:, :256].numpy(), h_cpu[:, 256:].numpy()
    
    # ZF Equalization
    h_r_npu = torch.from_numpy(np.ascontiguousarray(h_r_est)).npu().half()
    h_i_npu = torch.from_numpy(np.ascontiguousarray(h_i_est)).npu().half()
    y_r_npu = torch.from_numpy(np.ascontiguousarray(y_rx.real)).npu().half()
    y_i_npu = torch.from_numpy(np.ascontiguousarray(y_rx.imag)).npu().half()
    
    xr_npu, xi_npu = zf_equalization.run_zf_equalization(h_r_npu, h_i_npu, y_r_npu, y_i_npu)
    torch.npu.synchronize()
    
    xr_data = xr_npu.float().cpu().numpy()[:, DATA_INDICES]
    xi_data = xi_npu.float().cpu().numpy()[:, DATA_INDICES]

    # ==================== Step 6: 解调与去补零 ====================
    print(f"\n[Step 6] QAM Demod & De-padding...")
    demodulator = CPUQAM64Demodulator()
    rx_bits_raw = demodulator.demodulate(xr_data, xi_data).flatten()
    
    print(f"    Demodulated Bits: {rx_bits_raw.size}")
    
    # [关键] 去补零 (De-padding)
    # 截取前 1,572,864 个比特，丢弃最后 576 个
    rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
    print(f"    De-padded Bits:   {rx_bits_valid.size} (Ready for LDPC)")
    
    # ==================== Step 7: LDPC 解码与验证 ====================
    print(f"\n[Step 7] LDPC Decoding & Verification...")
    
    # Reshape (3072, 512)
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_K)).to("npu:0").to(torch.uint8)
    
    # 运行 LDPC
    ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu, LDPC_ITER)
    
    # 结果转回 CPU
    decoded_bits = rx_tensor.cpu().numpy() # shape (3072, 512)
    
    # 验证 (与 Golden 对比)
    # 注意：Golden 通常是解码后的结果。如果 Golden 大小也是 (3072, 512) 则直接比对
    if golden_bits is not None:
        # Golden 有可能包含了 padding 或 format 不同，这里假设 golden 就是 decode 后的期望输出
        # 通常 LDPC 迭代解码是原位修改，输出 shape 与输入一致
        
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
             # 打印前几个错误
             err_indices = np.where(decoded_bits.flatten() != golden_bits.flatten())[0][:5]
             print(f"First 5 Error Indices: {err_indices}")

if __name__ == "__main__":
    run_scan()