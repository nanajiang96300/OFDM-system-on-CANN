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

def main():
    torch.npu.set_device(0)
    device = "npu:0"
    print(f"[Init] Device: {device} | Batch: {LDPC_ROWS}")

    # =================================================================
    # Step 1: 加载数据
    # =================================================================
    if not os.path.exists(FILE_TX_ENCODED) or not os.path.exists(FILE_RX_DEMOD):
        print("❌ Missing bin files.")
        return

    # 加载 TX 编码数据 (标准答案 - 512 bits)
    tx_encoded = np.fromfile(FILE_TX_ENCODED, dtype=np.int8).reshape(LDPC_ROWS, LDPC_N)
    
    # 加载 RX 解调数据 (待测输入 - 512 bits)
    rx_demod = np.fromfile(FILE_RX_DEMOD, dtype=np.uint8).reshape(LDPC_ROWS, LDPC_N)
    
    # 计算 Pre-FEC Errors (每帧的错误数)
    # 只要对应位置不一样，就算错
    pre_fec_diff = (tx_encoded != rx_demod)
    pre_fec_errors_per_frame = np.sum(pre_fec_diff, axis=1) # (3072,)

    # =================================================================
    # Step 2: NPU 译码
    # =================================================================
    print("\n[Step 2] Running NPU Decoder...")
    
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
    print(f"   -> Decode finished in {(time.time()-t0)*1000:.2f} ms")
    
    # 提取结果 & 补丁
    decoded_out = rx_tensor.cpu().numpy()
    decoded_out[:, 1] = decoded_out[:, 502] # 核心补丁
    
    # 提取信息位 (252 bits)
    decoded_info = decoded_out[:, :LDPC_K_INFO].astype(np.int8)
    tx_info_truth = tx_encoded[:, :LDPC_K_INFO]

    # 计算 Post-FEC Errors (每帧的错误数)
    post_fec_diff = (decoded_info != tx_info_truth)
    post_fec_errors_per_frame = np.sum(post_fec_diff, axis=1) # (3072,)

    # =================================================================
    # Step 3: 顺序打印前 20 帧对比详情
    # =================================================================
    print("\n" + "="*80)
    print(f"   SEQUENCE ANALYSIS (First 20 Frames)")
    print("="*80)
    print(f"{'Frame ID':<10} | {'Pre-FEC Err':<12} | {'Post-FEC Err':<12} | {'Status'}")
    print("-" * 80)
    
    # 遍历前 20 帧 (如果总数少于20，则遍历全部)
    limit = min(1000, LDPC_ROWS)
    
    for i in range(limit):
        err_in = pre_fec_errors_per_frame[i]
        err_out = post_fec_errors_per_frame[i]
        
        status = ""
        if err_in == 0 and err_out == 0:
            status = "✅ Perfect"
        elif err_out == 0:
            status = "✅ Fixed"
        elif err_out < err_in:
            status = "⚠️ Improved"
        elif err_out >= err_in and err_in > 0:
            status = "❌ Failed"
        elif err_in == 0 and err_out > 0:
            status = "👻 Ghost Error"
            
        print(f"{i:<10} | {err_in:<12} | {err_out:<12} | {status}")
        
    print("-" * 80)
    
    # 打印总体统计
    total_pre_errs = np.sum(pre_fec_errors_per_frame)
    total_post_errs = np.sum(post_fec_errors_per_frame)
    print(f"\n[Summary]")
    print(f"Total Pre-FEC Errors:  {total_pre_errs}")
    print(f"Total Post-FEC Errors: {total_post_errs}")
    
    if total_post_errs == 0:
        print("🎉 Congratulations! Clean transmission.")
    else:
        print("💡 Check the sequence above. If Frame 0-10 are bad, it's a warmup/sync issue.")

if __name__ == "__main__":
    main()