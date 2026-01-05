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
LDPC_K      = 256    # 输入长度
LDPC_K_INFO = 252    # 有效信息位

# ==================== 文件路径 ====================
# 1. 发射端：LDPC编码后的数据 (作为“标准答案”)
FILE_TX_ENCODED = "./output/tx_ldpc_encoded_bits.bin"

# 2. 接收端：解调后、译码前的数据 (作为“待测输入”)
FILE_RX_DEMOD   = "./output/rx_demod_bits_frame1.bin"

# 3. H 矩阵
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
    # Step 1: 加载文件并计算 Pre-FEC BER (译码前误码率)
    # =================================================================
    print("\n" + "="*50)
    print("   PART 1: Channel Analysis (Pre-FEC BER)")
    print("="*50)
    
    if not os.path.exists(FILE_TX_ENCODED) or not os.path.exists(FILE_RX_DEMOD):
        print("❌ 缺少 .bin 文件，请先运行 Transmitter 和 Receiver 生成数据。")
        return

    # 加载 TX 数据 (int8) -> 转为 0/1 
    tx_encoded = np.fromfile(FILE_TX_ENCODED, dtype=np.int8).reshape(LDPC_ROWS, LDPC_N)
    
    # 加载 RX 数据 (uint8)
    rx_demod = np.fromfile(FILE_RX_DEMOD, dtype=np.uint8).reshape(LDPC_ROWS, LDPC_N)
    
    # 对比计算差异 (Raw Channel Errors)
    diff_bits = np.sum(tx_encoded != rx_demod)
    pre_fec_ber = diff_bits / tx_encoded.size
    
    print(f"Total Bits:          {tx_encoded.size}")
    print(f"Mismatched Bits:     {diff_bits}")
    print(f"👉 Pre-FEC BER:      {pre_fec_ber:.8f} (解调后，译码前)")

    # =================================================================
    # Step 2: 准备数据送入 NPU 译码
    # =================================================================
    print("\n" + "="*50)
    print("   PART 2: LDPC Decoding (Post-FEC BER)")
    print("="*50)
    
    # 加载 H 矩阵
    matrix_h_np = load_matrix(FILE_MATRIX_H, (LDPC_K, LDPC_N), dtype=np.int8)
    h_tensor = torch.from_numpy(matrix_h_np).to(device).contiguous()

    # 准备译码输入 (Copy 一份以免修改原始 rx_demod 用于对比)
    rx_for_decode = rx_demod.copy()
    
    # 【核心操作 1】：模拟“干净的0”
    # 在模拟代码中，这里天然是0。在真实数据中，这里可能是噪声带来的1。
    # 必须强制置零，否则非系统码译码器会崩溃。
    print("[Info] Applying 'Zero-Padding' fix (Cols 252-256 set to 0)...")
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
    
    # 【核心操作 2】：应用你的必选补丁
    # decoded_out[:, 1] = decoded_out[:, 502]
    print("[Info] Applying special patch: decoded[:, 1] = decoded[:, 502]")
    decoded_out[:, 1] = decoded_out[:, 502]
    
    # 提取有效信息位 (前 252 位)
    decoded_info = decoded_out[:, :LDPC_K_INFO].astype(np.int8)

    # =================================================================
    # Step 3: 对比 译码结果 与 发射端原始信息 -> 计算 Post-FEC BER
    # =================================================================
    # 发射端的有效信息就是 tx_encoded 的前 252 位
    # (因为我们在发射端已经把 252-255 置 0 了，前 252 位是纯净的 info bits)
    tx_info_truth = tx_encoded[:, :LDPC_K_INFO]

    # 计算误码
    post_fec_errors = np.sum(decoded_info != tx_info_truth)
    post_fec_ber = post_fec_errors / tx_info_truth.size
    
    print(f"Total Info Bits:     {tx_info_truth.size}")
    print(f"Residual Errors:     {post_fec_errors}")
    print(f"👉 Post-FEC BER:     {post_fec_ber:.8f} (译码后)")

    # =================================================================
    # Step 4: 最终结论
    # =================================================================
    print("\n" + "="*50)
    print("   CONCLUSION")
    print("="*50)
    
    print(f"Channel BER (Pre-FEC):  {pre_fec_ber:.8f}")
    print(f"Final BER (Post-FEC):   {post_fec_ber:.8f}")
    
    if post_fec_ber == 0:
        print("\n✅ 成功！LDPC 完美纠正了所有错误。")
        print("   (这证明了只要加上 补零操作 和 补丁，真实数据也能达到模拟代码的效果)")
    elif post_fec_ber < pre_fec_ber:
        print("\n✅ 有效。LDPC 降低了误码率，但未完全消除。")
    else:
        print("\n❌ 失败。译码后误码率反而上升。")
        print("   检查重点: 补丁逻辑是否真的适用于当前 H 矩阵？")

if __name__ == "__main__":
    main()