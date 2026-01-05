#!/usr/bin/python3
# coding=utf-8
#
# Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
# ===============================================================================

import sys
import numpy as np

# 定义维度参数
M = 256  # Batch Size (行数)
N = 512  # Codeword Length (总列数)
K = 256  # Information Length (信息位长度，截取目标)

# 误差容忍度
relative_tol = 1e-6
absolute_tol = 1e-9
error_tol = 1e-4

def verify_result(output_file, golden_file):
    # 1. 读取并 Reshape 为矩阵 [M, N]
    # output_raw 来自 NPU 输出，通常是完整码字
    output_raw = np.fromfile(output_file, dtype=np.int8)
    
    # 检查文件大小是否符合预期 (防止读取空文件或错误文件)
    expected_size = M * N
    if output_raw.size != expected_size:
        print(f"[WARN] Output file size ({output_raw.size}) does not match M*N ({expected_size}). Check output logic.")
        # 如果文件大小不对，尝试强制 reshape 或者报错，这里视情况处理
        # return False 

    output_matrix = output_raw.reshape(M, N)
    
    # 2. 截取信息位 (Systematic Code: 取前 K 位)
    # output_info shape: [256, 256]
    output_info = output_matrix[:, :K]
    
    # 3. 处理 Golden 数据
    # Golden 此时也应该是 [M, N] 的完整码字或者是 [M, K] 的信息位
    # 假设你的 golden.bin 也是 python 仿真生成的完整码字 [M, N]
    golden_raw = np.fromfile(golden_file, dtype=np.int8)
    
    if golden_raw.size == M * N:
        # 如果 Golden 是完整码字，同样截取前 K 位
        golden_matrix = golden_raw.reshape(M, N)
        golden_info = golden_matrix[:, :K]
    elif golden_raw.size == M * K:
        # 如果 Golden 本身就只存了信息位，直接 Reshape
        golden_info = golden_raw.reshape(M, K)
    else:
        print(f"[ERROR] Golden file size ({golden_raw.size}) matches neither [M, N] nor [M, K].")
        return False

    # 4. 展平为 1D 进行逐个元素比对
    output_flat = output_info.reshape(-1)
    golden_flat = golden_info.reshape(-1)

    print(f"Verifying Information Bits only (First {K} columns)...")
    print(f"Comparison Shape: {output_info.shape}")

    different_element_results = np.isclose(output_flat,
                                           golden_flat,
                                           rtol=relative_tol,
                                           atol=absolute_tol,
                                           equal_nan=True)
    
    different_element_indexes = np.where(different_element_results == False)[0]
    
    # 打印错误详情
    for index in range(len(different_element_indexes)):
        real_index = different_element_indexes[index]
        golden_val = golden_flat[real_index]
        output_val = output_flat[real_index]
        
        # 计算该错误在矩阵中的位置 (行, 列)
        row = real_index // K
        col = real_index % K
        
        print(
            "Error at FlatIndex: %06d (Row: %d, Col: %d), expected: %d, actual: %d" %
            (real_index, row, col, golden_val, output_val))
            
        if index == 20: # 限制打印数量，防止刷屏
            print("... (more errors omitted) ...")
            break
            
    error_ratio = float(different_element_indexes.size) / golden_flat.size
    print("Error ratio: %.4f (Errors: %d / Total: %d), Tolerance: %.4f" % 
          (error_ratio, different_element_indexes.size, golden_flat.size, error_tol))
    
    return error_ratio <= error_tol


if __name__ == '__main__':
    try:
        if len(sys.argv) < 3:
            print("Usage: python3 verify_script.py <output_file> <golden_file>")
            sys.exit(1)
            
        res = verify_result(sys.argv[1], sys.argv[2])
        if not res:
            raise ValueError("[ERROR] Result verification failed!")
        else:
            print("[SUCCESS] Test pass (Information bits match).")
    except Exception as e:
        print(e)
        sys.exit(1)