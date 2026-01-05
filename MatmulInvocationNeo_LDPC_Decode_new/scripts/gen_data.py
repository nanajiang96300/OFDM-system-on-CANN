#!/usr/bin/python3
# coding=utf-8
import numpy as np
import os

# 定义有效数据长度常量
VALID_CODE_LEN = 504
VALID_INFO_LEN = 252

def python_simulate_ldpc(received_bits, H_transposed, perfect_codewords=None, max_iter=1):
    print(f"Starting Python Simulation for {max_iter} iterations...")
    
    current_bits = received_bits.astype(np.int32).copy()
    H_forward = H_transposed.T 
    
    M, N = current_bits.shape
    
    # --- 打印初始误码数 (如果有标准答案) ---
    if perfect_codewords is not None:
        initial_errors = np.sum(current_bits[:, :VALID_CODE_LEN] != perfect_codewords[:, :VALID_CODE_LEN])
        print(f"Initial Valid Errors (Before Decoding): {initial_errors}")
    else:
        print("No perfect_codewords provided. Skipping error rate calculation.")

    for i in range(max_iter):
        # 1. 校验子计算
        syndromes_raw = np.matmul(current_bits, H_transposed.astype(np.int32))
        syndromes = syndromes_raw % 2
        
        # 2. 检查收敛
        row_check_sum = np.sum(syndromes, axis=1)
        converged_count = np.sum(row_check_sum == 0)
        
        if converged_count == M:
            print(f"  >> Simulation converged at iteration {i} (All Parity Checks Passed)")
            break

        # 3. 投票
        votes = np.matmul(syndromes, H_forward.astype(np.int32))
        
        # 4. 翻转
        for r in range(M):
            if row_check_sum[r] == 0:
                continue
            
            row_votes = votes[r] 
            max_val = np.max(row_votes)
            
            # Padding 区域票数为0，不会翻转，保留原样
            if max_val > 0:
                flip_mask = (row_votes == max_val)
                current_bits[r] = np.bitwise_xor(current_bits[r], flip_mask.astype(np.int32))
        
        # =================================================================
        # 【打印进度】
        # =================================================================
        if perfect_codewords is not None:
            current_errors = np.sum(current_bits[:, :VALID_CODE_LEN] != perfect_codewords[:, :VALID_CODE_LEN])
            print(f"  [Iteration {i}] Post-Flip Valid Errors: {current_errors}")
        else:
            # 如果没有标准答案，只打印翻转后的校验和非0行数作为参考
            remaining_bad_rows = np.sum(row_check_sum > 0)
            print(f"  [Iteration {i}] Rows with parity check errors: {remaining_bad_rows}/{M}")
        
    return current_bits.astype(np.int8)

def gen_golden_data():
    # 昇腾对齐后的维度
    M = 256  # Batch Size
    N = 512  # Padded Code Length
    K = 256  # Padded Check Nodes

    print(f"Loading data from existing files...")

    # =========================================================================
    # 1. 读取矩阵 (H 矩阵用于译码仿真)
    # =========================================================================
    try:
        # 请确保路径正确
        x2_gm = np.fromfile("./matrix_H_transposed_padded_512x256.bin", dtype=np.uint8).reshape([N, K])
    except FileNotFoundError:
        print("Error: matrix_H_transposed_padded_512x256.bin not found.")
        return

    # =========================================================================
    # 2. 读取输入数据 (x1_gm)
    # =========================================================================
    input_file_path = "./input/golden_enc_output.bin"
    if not os.path.exists(input_file_path):
        print(f"Error: Input file {input_file_path} not found.")
        print("Please ensure the C++ output or previous step has generated this file.")
        return
    
    # 读取 x1_gm，直接作为待译码数据
    # 注意：确保读取的数据类型(dtype)与当初保存时一致，通常是 int8 或 uint8
    try:
        x1_gm = np.fromfile(input_file_path, dtype=np.int8).reshape([M, N])
        print(f"Loaded x1_gm from {input_file_path}, Shape: {x1_gm.shape}")
    except Exception as e:
        print(f"Error loading x1_gm: {e}")
        return

    # =========================================================================
    # 3. 仿真验证 (生成 Golden)
    # =========================================================================
    
    print("\n" + "="*40)
    print("Running Python simulation to generate Golden Output...")
    print("="*40)
    
    # 因为直接读取输入，我们没有 perfect_codewords (正确答案)，所以传 None
    # 仿真器将只执行译码逻辑，不打印误码比对
    simulated_output = python_simulate_ldpc(x1_gm, x2_gm, perfect_codewords=None, max_iter=20)
    
    golden = simulated_output

    # =========================================================================
    # 4. 保存文件
    # =========================================================================
    # 只保存 output/golden.bin，不覆盖 input/x1_gm.bin
    os.system("mkdir -p output")
    
    # 如果你也想保存 x2_gm 到 input 文件夹以备算子使用（虽然它是固定的）
    os.system("mkdir -p input")
    if not os.path.exists("./input/matrix_H.bin"):
        x2_gm.tofile("./input/matrix_H.bin")
        print("Saved matrix_H.bin to ./input/")

    golden.tofile("./output/golden.bin")
    print("\nProcessing complete.")
    print("Golden output saved to ./output/golden.bin")
    print(f"Input file {input_file_path} was READ-ONLY.")

if __name__ == "__main__":
    gen_golden_data()