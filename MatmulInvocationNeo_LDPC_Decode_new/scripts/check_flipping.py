#!/usr/bin/python3
# coding=utf-8
import sys
import numpy as np

# 维度定义
M = 256  # 行数
N = 512  # 码字总长
K = 256  # 信息位长度 (你需要对比的长度)

def verify_systematic_decoding(original_msg_file, decoded_codeword_file):
    # 1. 读取原始发送的信息 (Message)
    # 预期大小: 256 * 256 = 65536 bytes
    try:
        original_msg = np.fromfile(original_msg_file, dtype=np.int8).reshape(M, K)
    except ValueError:
        # 兼容处理：如果第一段代码是用 int16 存的 (看你第一段代码里确实转了 int16)
        # 必须确保读取类型与写入类型一致！你第一段代码最后转了 int8 存，所以这里用 int8
        print(f"[ERROR] shape mismatch for {original_msg_file}. Check generation script.")
        return False

    # 2. 读取解码后的完整码字 (Codeword)
    # 预期大小: 256 * 512 = 131072 bytes
    try:
        decoded_codeword = np.fromfile(decoded_codeword_file, dtype=np.int8).reshape(M, N)
    except ValueError:
        print(f"[ERROR] shape mismatch for {decoded_codeword_file}. Expected {M}x{N}.")
        return False

    # 3. 关键步骤：截位 (提取解码后的信息位)
    # 假设是系统码，信息位在最前面
    decoded_msg = decoded_codeword[:, :K]

    # 4. 对比
    print(f"Comparing Original Message ({M}x{K}) vs Decoded Info Bits ({M}x{K})...")
    
    # 计算差异
    diff_mask = (original_msg != decoded_msg)
    diff_count = np.sum(diff_mask)
    
    if diff_count == 0:
        print("\n" + "="*60)
        print(">> [SUCCESS] 完美匹配！解码后的信息位与原始输入完全一致。")
        print("="*60 + "\n")
        return True
    else:
        print("\n" + "="*60)
        print(f">> [FAILED] 发现 {diff_count} 个比特错误。")
        print("这说明 NPU 解码失败，或者生成矩阵 G 不是标准的系统码形式。")
        
        # 打印前几个错误方便调试
        err_indices = np.where(diff_mask)
        for i in range(min(5, len(err_indices[0]))):
            r, c = err_indices[0][i], err_indices[1][i]
            print(f"   Error at Row {r}, Col {c}: Sent {original_msg[r,c]}, Decoded {decoded_msg[r,c]}")
        print("="*60 + "\n")
        return False

if __name__ == '__main__':
    # 使用方法: python3 verify.py ./input/x1_gm.bin ./output/output.bin
    if len(sys.argv) < 3:
        print("Usage: python3 verify_final.py <original_message_file> <npu_output_file>")
        # 默认路径测试
        verify_systematic_decoding("./input/x1_gm.bin", "./output/golden.bin")
    else:
        verify_systematic_decoding(sys.argv[1], sys.argv[2])