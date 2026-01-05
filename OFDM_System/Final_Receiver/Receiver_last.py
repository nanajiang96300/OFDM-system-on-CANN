import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import matplotlib.pyplot as plt
import scipy.io as sio 

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from pybind import ldpc_custom
except ImportError:
    pass

# ==================== 配置 ====================
BATCH_SIZE = 1192
NUM_DATA_CARRIERS = 220 
LDPC_TOTAL_BITS = 1572864 
LDPC_K = 256
LDPC_N = 512
LDPC_ROWS = 3072

# 输入文件
FILE_RX_FREQ_INPUT = "./usrp/output.mat" 
FILE_GOLDEN_BITS = "./input/x1_gm.bin"
FILE_H_MATRIX = "./input/matrix_H.bin"

# ==================== QAM 解调器 ====================
class CPUQAM64Demodulator:
    def __init__(self):
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        self.norm_factor = np.sqrt(42.0)
        self.lut_inverse_map = np.array([
            [0,0,0], [0,0,1], [0,1,1], [0,1,0], 
            [1,1,0], [1,1,1], [1,0,1], [1,0,0]
        ], dtype=np.uint8)

    def demodulate(self, xr_np, xi_np):
        r = xr_np * self.norm_factor
        i = xi_np * self.norm_factor 
        
        idx_r = np.digitize(r, self.thresholds)
        idx_i = np.digitize(i, self.thresholds)
        
        # 返回形状: (Batch, Carriers, 6)
        return np.concatenate([self.lut_inverse_map[idx_r], self.lut_inverse_map[idx_i]], axis=-1)

# ==================== 辅助函数 ====================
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

# ==================== 主流程 ====================
def run_rx_verification():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n{'='*90}")
    print(f"[System] RX Verification: Debug Mode (Intermediate Value Check)")
    print(f"{'='*90}")

    # ==================== Step 1: 加载数据 ====================
    if not os.path.exists(FILE_RX_FREQ_INPUT):
        print(f"❌ Error: {FILE_RX_FREQ_INPUT} not found!")
        return

    try:
        mat_contents = sio.loadmat(FILE_RX_FREQ_INPUT)
        target_key = None
        for key in ['output', 'rx_data', 'rx_signal', 'data']:
            if key in mat_contents:
                target_key = key
                break
        if target_key is None:
            keys = [k for k in mat_contents.keys() if not k.startswith('__')]
            if keys: target_key = keys[0]
            
        print(f"[*] Found variable '{target_key}'")
        raw_data = mat_contents[target_key]
        
    except Exception as e:
        print(f"❌ Error loading mat: {e}")
        return

    expected_size = BATCH_SIZE * NUM_DATA_CARRIERS
    if raw_data.size != expected_size:
        raw_data = raw_data.flatten()[:expected_size]

    zf_out_data = raw_data.reshape(BATCH_SIZE, NUM_DATA_CARRIERS)
    
    # 定点数格式修正
    print(f"[*] Pre-Scaling Power: {np.mean(np.abs(zf_out_data)**2):.6f}")
    zf_out_data = zf_out_data * 2.0
    print(f"[*] Applied Fixed Scaling (* 2.0)")
    
    # [DEBUG 1] 打印缩放后的复数数据前几个值
    print(f"\n{'='*20} [DEBUG 1] Input Data (Scaled) {'='*20}")
    print(f"Shape: {zf_out_data.shape}")
    print(f"First 5 Symbols (Complex):\n{zf_out_data.flatten()[:5]}")

    xr_data = zf_out_data.real
    xi_data = zf_out_data.imag

    # ==================== Step 3: 解调 ====================
    print(f"\n[Step 3] QAM Demodulation...")
    demodulator = CPUQAM64Demodulator()
    
    # 为了 Debug，我们将解调和展平分开执行
    rx_bits_matrix = demodulator.demodulate(xr_data, xi_data)
    
    # [DEBUG 2] 打印解调后的比特矩阵信息
    print(f"\n{'='*20} [DEBUG 2] Demodulated Matrix {'='*20}")
    print(f"Shape: {rx_bits_matrix.shape} (Batch, Carriers, BitsPerSym)")
    print(f"First Symbol Bits (Index 0,0,:): {rx_bits_matrix[0,0,:]}")
    print(f"Second Symbol Bits (Index 0,1,:): {rx_bits_matrix[0,1,:]}")

    # -------------------------------------------------------------
    # 【重点检查】 Flatten 的顺序
    # -------------------------------------------------------------
    # 你的发射机使用了 order='F' (列优先)
    # 你的接收机代码如下 (默认 order='C'):
    rx_bits_raw_C = rx_bits_matrix.flatten() # Default 'C' (Row-major)
    
    # 为了对比，我们也生成一个 'F' 的版本
    rx_bits_raw_F = rx_bits_matrix.flatten(order='F') # 'F' (Column-major)
    
    print(f"\n{'='*20} [DEBUG 3] Flatten Order Check {'='*20}")
    print(f"Current Code (Order='C') First 20 bits: {rx_bits_raw_C[:20]}")
    print(f"Correct Ver? (Order='F') First 20 bits: {rx_bits_raw_F[:20]}")
    
    # 使用当前逻辑继续后续流程 (即 Order='C')
    rx_bits_raw = rx_bits_raw_C
    # -------------------------------------------------------------

    rx_bits_valid = rx_bits_raw[:LDPC_TOTAL_BITS]
    print(f"\n[*] Demodulated Bits: {rx_bits_valid.size}")

    # ==================== Step 4: LDPC 解码 ====================
    h_matrix = load_bin_data(FILE_H_MATRIX, (LDPC_K, LDPC_N), dtype=np.int8)
    if h_matrix is None: return
    h_matrix_npu = torch.from_numpy(h_matrix.copy()).to("npu:0")

    print(f"\n[Step 4] LDPC Decoding (NPU)...")
    rx_tensor = torch.from_numpy(rx_bits_valid.reshape(LDPC_ROWS, LDPC_N)).to("npu:0").to(torch.uint8)
    ldpc_custom.run_ldpc_decode(rx_tensor, h_matrix_npu)
    
    decoded_bits_all = rx_tensor.cpu().numpy()
    decoded_info_bits = decoded_bits_all[:, :LDPC_K].flatten()

    # ==================== Step 5: BER 验证 ====================
    if os.path.exists(FILE_GOLDEN_BITS):
        raw_input = np.fromfile(FILE_GOLDEN_BITS, dtype=np.int8)
        repeats = int(np.ceil(decoded_info_bits.size / raw_input.size))
        golden_bits = np.tile(raw_input, repeats)[:decoded_info_bits.size]
        
        errors = np.sum(decoded_info_bits != golden_bits)
        total = golden_bits.size
        print(f"\n{'='*60}")
        print(f"BER: {errors/total:.8f} ({errors}/{total})")
        if errors == 0: 
            print("✅ PERFECT MATCH!")
        else: 
            print("❌ ERRORS DETECTED")
            print("提示：如果 BER 约为 0.5 且星座图正常，请对比 [DEBUG 3] 中 F 顺序的比特是否更像正确答案。")
    else:
        print("⚠️ No golden bits found.")

if __name__ == "__main__":
    run_rx_verification()