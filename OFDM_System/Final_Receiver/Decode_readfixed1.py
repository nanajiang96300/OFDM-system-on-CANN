import numpy as np
import torch
import torch_npu
import os
import sys
import time

# ==================== 路径配置 ====================
sys.path.append(os.getcwd())

try:
    from pybind import ldpc_custom  # 解码算子
    print("[Init] Pybind modules loaded successfully.")
except ImportError as e:
    print(f"❌ Error loading pybind modules: {e}")
    sys.exit(1)

# ==================== 维度配置 ====================
LDPC_ROWS   = 3072   # Batch Size
LDPC_N      = 512    # 码长
LDPC_K      = 256    # 输入长度 (含Padding)
LDPC_K_INFO = 252    # 有效信息位

# ==================== 文件路径 ====================
# 1. 发射端：LDPC编码后的干净数据 (Ground Truth for Channel)
FILE_TX_ENCODED = "./output/tx_ldpc_encoded_bits_wireless.bin"

# 2. 接收端：解调后的含噪数据 (Input for Decoder)
FILE_RX_DEMOD   = "./output/rx_demod_bits_frame1_wireless.bin"

# 3. 原始信源：未编码的原始信息 (Ground Truth for Decoder)
FILE_SOURCE     = "./input/x1_gm.bin"

# 4. 矩阵
FILE_MATRIX_H   = "./input/matrix_H_1227.bin"

def load_matrix(filepath, shape, dtype=np.int8):
    if not os.path.exists(filepath):
        print(f"❌ Matrix file not found: {filepath}")
        sys.exit(1)
    return np.fromfile(filepath, dtype=dtype).reshape(shape)

def main():
    # 1. 初始化
    torch.npu.set_device(0)
    device = "npu:0"
    print(f"[Init] Device: {device} | Batch: {LDPC_ROWS}")

    # =================================================================
    # Step 1: 加载并对比 TX(编码后) 与 RX(解调后) -> 计算 Pre-FEC BER
    # =================================================================
    print("\n" + "="*50)
    print("   PART 1: Channel Analysis (Pre-FEC BER)")
    print("="*50)
    
    if not os.path.exists(FILE_TX_ENCODED) or not os.path.exists(FILE_RX_DEMOD):
        print("❌ Missing .bin files. Please run Transmitter and Receiver first.")
        return

    # 加载 TX 编码数据 (标准答案)
    tx_encoded = np.fromfile(FILE_TX_ENCODED, dtype=np.int8).reshape(LDPC_ROWS, LDPC_N)
    
    # 加载 RX 解调数据 (考生试卷)
    rx_demod = np.fromfile(FILE_RX_DEMOD, dtype=np.uint8).reshape(LDPC_ROWS, LDPC_N)
    
    # 计算差异 (全帧 512 bit 对比)
    # 注意：这里直接对比原始解调数据，不进行任何清零，反映真实信道状况
    diff_bits = np.sum(tx_encoded != rx_demod)
    pre_fec_ber = diff_bits / tx_encoded.size
    
    print(f"Total Bits Compared: {tx_encoded.size}")
    print(f"Mismatched Bits:     {diff_bits}")
    print(f"👉 Pre-FEC BER:      {pre_fec_ber:.8f} (Raw Channel Error)")

    # 简单诊断
    if pre_fec_ber > 0.4:
        print("⚠️ 警告: Pre-FEC BER 接近 0.5，说明 QAM 映射反了或者完全未同步！")
    elif pre_fec_ber > 0.15:
        print("⚠️ 警告: 信道噪声很大，已超过一般 LDPC 的纠错门限。")

    # =================================================================
    # Step 2: 准备数据送入 NPU 译码
    # =================================================================
    print("\n" + "="*50)
    print("   PART 2: LDPC Decoding (Post-FEC BER)")
    print("="*50)
    
    # 加载 H 矩阵
    matrix_h_np = load_matrix(FILE_MATRIX_H, (LDPC_K, LDPC_N), dtype=np.int8)
    h_tensor = torch.from_numpy(matrix_h_np).to(device).contiguous()

    # 准备译码输入 (Copy 一份以免修改原始数据影响对比)
    rx_for_decode = rx_demod.copy()
    
    # 【关键修正】: 缩短码处理 (Shortened Code Fix)
    # 强制将第 252~255 列置零。这是译码成功的先决条件。
    print("[Info] Applying 'Zero-Padding' fix for shortened bits (252-256)...")
    rx_for_decode[:, 252:256] = 0
    
    # 转 Tensor
    rx_tensor = torch.from_numpy(rx_for_decode).to(device).to(torch.uint8).contiguous()
    
    # 执行译码
    print("[Info] Running NPU Decode...")
    t0 = time.time()
    ldpc_custom.run_ldpc_decode(rx_tensor, h_tensor)
    torch.npu.synchronize()
    print(f"   -> Decode finished in {(time.time()-t0)*1000:.2f} ms")
    
    # 提取结果
    decoded_out = rx_tensor.cpu().numpy()
    
    # 【应用补丁】
    # decoded_out[:, 1] = decoded_out[:, 502]
    
    # 提取有效信息位 (前 252 位)
    decoded_info = decoded_out[:, :LDPC_K_INFO].astype(np.int8)

    # =================================================================
    # Step 3: 对比 译码结果 与 原始信源 -> 计算 Post-FEC BER
    # =================================================================
    if not os.path.exists(FILE_SOURCE):
        print(f"⚠️ Source file {FILE_SOURCE} not found, skipping Post-FEC check.")
        return

    # 加载原始信源 (x1_gm.bin)
    raw_source = np.fromfile(FILE_SOURCE, dtype=np.int8)
    
    # 对齐数据 (Tile to match batch size)
    total_bits_needed = LDPC_ROWS * LDPC_K
    repeats = int(np.ceil(total_bits_needed / raw_source.size))
    source_full = np.tile(raw_source, repeats)[:total_bits_needed]
    
    # Reshape 并只取前 252 位 (Source Truth)
    # 注意：因为发射机把 252-255 强制清零了，所以我们只关心前 252 位是否正确
    source_reshaped = source_full.reshape(LDPC_ROWS, LDPC_K)
    source_truth = source_reshaped[:, :LDPC_K_INFO]

    # 计算误码
    post_fec_errors = np.sum(decoded_info != source_truth)
    post_fec_ber = post_fec_errors / source_truth.size
    
    print(f"Total Info Bits:     {source_truth.size}")
    print(f"Residual Errors:     {post_fec_errors}")
    print(f"👉 Post-FEC BER:     {post_fec_ber:.8f} (After Decoding)")

    # =================================================================
    # Step 4: 最终结论
    # =================================================================
    print("\n" + "="*50)
    print("   CONCLUSION")
    print("="*50)
    
    gain = 0.0
    if pre_fec_ber > 0:
        gain = pre_fec_ber / (post_fec_ber + 1e-9)
    
    print(f"Channel BER (Pre-FEC):  {pre_fec_ber:.5f}")
    print(f"Final BER (Post-FEC):   {post_fec_ber:.8f}")
    
    if post_fec_ber == 0:
        print("✅ SYSTEM WORKS PERFECTLY! (All errors corrected)")
    elif post_fec_ber < pre_fec_ber:
        print(f"✅ LDPC works but failed to correct all errors. (Gain: {gain:.1f}x)")
        print("   -> Consider improving SNR or checking synchronization.")
    else:
        print("❌ LDPC Failed. Output BER is equal or worse than input.")
        print("   -> Check matrix, patch logic, or frame alignment.")

if __name__ == "__main__":
    main()