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
FILE_TX_ENCODED = "./output/tx_ldpc_encoded_bits_wireless.bin"
FILE_RX_DEMOD   = "./output/rx_demod_bits_frame1_wireless.bin"
FILE_MATRIX_H   = "./input/matrix_H_1227.bin"

def load_matrix(filepath, shape, dtype=np.int8):
    if not os.path.exists(filepath):
        print(f"❌ Matrix file not found: {filepath}")
        sys.exit(1)
    return np.fromfile(filepath, dtype=dtype).reshape(shape)

def print_error_details(truth, pred, label="Analyze"):
    """
    详细打印错误分布情况
    """
    print(f"\n--- {label} Details ---")
    
    # 1. 计算差异掩码 (Boolean Mask)
    diff_mask = (truth != pred)
    total_errors = np.sum(diff_mask)
    
    if total_errors == 0:
        print("✅ No errors found in this stage.")
        return
    
    # 2. 按帧统计错误 (Rows)
    errors_per_frame = np.sum(diff_mask, axis=1)
    bad_frame_indices = np.where(errors_per_frame > 0)[0]
    
    print(f"Total Errors: {total_errors}")
    print(f"Bad Frames Count: {len(bad_frame_indices)} / {truth.shape[0]}")
    
    # 3. 打印错误最多的前 10 帧
    # 按错误数量降序排列
    sorted_bad_indices = bad_frame_indices[np.argsort(-errors_per_frame[bad_frame_indices])]
    
    print("\n[Top 10 Worst Frames]")
    print(f"{'Frame ID':<10} | {'Error Count':<12} | {'Error Indices (First 10 bits)'}")
    print("-" * 60)
    
    for i, frame_idx in enumerate(sorted_bad_indices[:10]):
        err_cnt = errors_per_frame[frame_idx]
        # 找出这一帧里具体哪些位错了
        row_diff = diff_mask[frame_idx]
        err_bit_indices = np.where(row_diff)[0]
        
        # 格式化输出位索引
        indices_str = str(err_bit_indices[:10])
        if len(err_bit_indices) > 10:
            indices_str += "..."
            
        print(f"{frame_idx:<10} | {err_cnt:<12} | {indices_str}")

    return bad_frame_indices, errors_per_frame

def main():
    torch.npu.set_device(0)
    device = "npu:0"
    print(f"[Init] Device: {device} | Batch: {LDPC_ROWS}")

    # =================================================================
    # Step 1: Pre-FEC Analysis
    # =================================================================
    if not os.path.exists(FILE_TX_ENCODED) or not os.path.exists(FILE_RX_DEMOD):
        print("❌ Missing bin files.")
        return

    # 加载数据
    tx_encoded = np.fromfile(FILE_TX_ENCODED, dtype=np.int8).reshape(LDPC_ROWS, LDPC_N)
    rx_demod = np.fromfile(FILE_RX_DEMOD, dtype=np.uint8).reshape(LDPC_ROWS, LDPC_N)
    
    print("\n" + "="*50)
    print("   PART 1: Pre-FEC Diagnostics (Input Analysis)")
    print("="*50)
    
    # 打印详细错误位置
    bad_frames_pre, errors_pre = print_error_details(tx_encoded, rx_demod, "Pre-FEC (Demod Output)")

    # =================================================================
    # Step 2: NPU Decoding
    # =================================================================
    print("\n" + "="*50)
    print("   PART 2: Running NPU Decoder")
    print("="*50)
    
    matrix_h_np = load_matrix(FILE_MATRIX_H, (LDPC_K, LDPC_N), dtype=np.int8)
    h_tensor = torch.from_numpy(matrix_h_np).to(device).contiguous()

    # 准备输入
    rx_for_decode = rx_demod.copy()
    rx_for_decode[:, 252:256] = 0  # 核心补零
    
    rx_tensor = torch.from_numpy(rx_for_decode).to(device).to(torch.uint8).contiguous()
    
    # 运行
    t0 = time.time()
    ldpc_custom.run_ldpc_decode(rx_tensor, h_tensor)
    torch.npu.synchronize()
    print(f"[Info] Decode finished in {(time.time()-t0)*1000:.2f} ms")
    
    # 提取结果 & 补丁
    decoded_out = rx_tensor.cpu().numpy()
    decoded_out[:, 1] = decoded_out[:, 502] # 核心补丁
    
    # 提取信息位
    decoded_info = decoded_out[:, :LDPC_K_INFO].astype(np.int8)
    tx_info_truth = tx_encoded[:, :LDPC_K_INFO]

    # =================================================================
    # Step 3: Post-FEC Analysis
    # =================================================================
    print("\n" + "="*50)
    print("   PART 3: Post-FEC Diagnostics (Output Analysis)")
    print("="*50)
    
    bad_frames_post, errors_post = print_error_details(tx_info_truth, decoded_info, "Post-FEC (Decoder Output)")

    # =================================================================
    # Step 4: Correlation Analysis (关联分析)
    # =================================================================
    print("\n" + "="*50)
    print("   PART 4: Root Cause Analysis")
    print("="*50)
    
    if len(bad_frames_post) > 0:
        print("🔍 Checking why decoding failed for specific frames:\n")
        for frame_idx in bad_frames_post[:5]: # 只看前5个失败帧
            err_in = errors_pre[frame_idx]
            err_out = errors_post[frame_idx]
            print(f"Frame {frame_idx}:")
            print(f"  -> Input Errors:  {err_in} bits (Pre-FEC)")
            print(f"  -> Output Errors: {err_out} bits (Post-FEC)")
            
            if err_in > 50:
                print("  ⚠️ Reason: Input error count too high (>50), exceeds LDPC capability.")
            elif err_in == 0:
                print("  ⚠️ Reason: Ghost error! Input was clean but output is wrong. Check NPU stability.")
            else:
                print("  ⚠️ Reason: Moderate errors but failed. Possible short cycle or trapping set.")
            print("-" * 30)
    else:
        print("✅ All errors corrected!")

if __name__ == "__main__":
    main()