import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time

# 引用自定义算子模块
sys.path.append(os.getcwd())
try:
    from pybind import ldpc_encode_custom
except ImportError:
    print("❌ Warning: ldpc_encode_custom not found. Ensure .so is compiled.")

# ==================== 配置参数 ====================
# 根据您的测试代码设定
M = 256   # 行数 (per block)
K = 256   # 信息位长度
N = 512   # 编码后长度 (码字长度)
NUM_CHUNKS = 12 # 聚合组数

# 路径配置
INPUT_PATH = "./input/"
OUTPUT_PATH = "./output/"

# ==================== 1. 数据加载模块 ====================
def load_tx_resources():
    """
    加载发射端所需的静态资源：
    1. 原始信息位 (LDPC_input)
    2. 生成矩阵/校验矩阵 (LDPC_H_Matrix)
    3. Golden 数据 (用于验证)
    """
    print(f"[Init] Loading TX Resources...")
    
    # 1. 加载 H/G 矩阵 (K x N) -> (256, 512)
    mat_path = os.path.join(INPUT_PATH, "LDPC_H_Matrix.bin")
    if not os.path.exists(mat_path):
        print(f"❌ Missing matrix file: {mat_path}")
        return None, None, None
        
    # 注意：编码算子通常需要 int8 或 int16，根据您的测试代码是 int8
    matrix_np = np.fromfile(mat_path, dtype=np.int8).reshape(K, N)
    
    # 2. 加载原始信息位 (x1) -> 扩展为 12 组
    # 原始文件可能只有一组，我们需要 Tile 到 12 组
    x1_path = os.path.join(INPUT_PATH, "LDPC_input.bin")
    if not os.path.exists(x1_path):
        print(f"❌ Missing input file: {x1_path}")
        return None, None, None
        
    x1_single = np.fromfile(x1_path, dtype=np.int8) # 预期大小 M*K
    # 扩展为 [12 * 256, 256] -> [3072, 256]
    x1_all = np.tile(x1_single, NUM_CHUNKS).reshape(NUM_CHUNKS * M, K)
    
    # 3. 加载 Golden (用于验证编码正确性)
    golden_path = os.path.join(OUTPUT_PATH, "LDPC_golden.bin")
    if os.path.exists(golden_path):
        golden_single = np.fromfile(golden_path, dtype=np.int16).reshape(M, N)
        golden_all = np.tile(golden_single, (NUM_CHUNKS, 1))
    else:
        print("⚠️ Warning: Golden file not found, skipping verification.")
        golden_all = None
        
    return x1_all, matrix_np, golden_all

# ==================== 2. LDPC 编码模块 (NPU) ====================
def run_ldpc_encoding(bits_in_np, matrix_np):
    """
    执行 LDPC 编码
    Input: numpy [3072, 256]
    Output: numpy [3072, 512]
    """
    # 转为 NPU Tensor
    # 注意：必须使用 contiguous() 确保内存连续，否则自定义算子可能读错
    bits_tensor = torch.from_numpy(bits_in_np).to("npu:0").contiguous()
    mat_tensor = torch.from_numpy(matrix_np).to("npu:0").contiguous()
    
    print(f"[TX Step 1] Running LDPC Encode on NPU...")
    print(f"    Input Shape: {bits_tensor.shape}")
    
    # 执行算子
    # 预热一次
    _ = ldpc_encode_custom.run_ldpc_encode(bits_tensor, mat_tensor)
    torch.npu.synchronize()
    
    # 正式执行与计时
    start_t = time.perf_counter()
    encoded_tensor = ldpc_encode_custom.run_ldpc_encode(bits_tensor, mat_tensor)
    torch.npu.synchronize()
    end_t = time.perf_counter()
    
    print(f"    ✓ Encoding Completed in {(end_t - start_t)*1000:.3f} ms")
    
    return encoded_tensor.cpu().numpy()

# ==================== 主流程 ====================
def run_tx_step1():
    acl.init()
    torch.npu.set_device(0)
    
    print(f"\n{'='*80}")
    print(f"🚀 TX Step 1: Data Gen & LDPC Encoding")
    print(f"{'='*80}")
    
    # 1. 加载数据
    x1_data, h_matrix, golden = load_tx_resources()
    if x1_data is None: return
    
    print(f"    Raw Bits Shape: {x1_data.shape} (Total {x1_data.size} bits)")
    
    # 2. 执行编码
    encoded_bits = run_ldpc_encoding(x1_data, h_matrix)
    
    print(f"    Encoded Shape:  {encoded_bits.shape} (Total {encoded_bits.size} bits)")
    
    # 3. 验证结果
    if golden is not None:
        print(f"\n[Verification]")
        # 你的测试代码里 LDPC_golden.bin 是 int16，这里做一下类型对齐比较
        # 通常 LDPC 编码输出是 0/1，但也可能是 LLR 或者是 int16 格式
        # 我们假设算子输出和 Golden 类型一致
        
        errors = np.sum(encoded_bits != golden)
        total = encoded_bits.size
        
        if errors == 0:
            print(f"    ✅ LDPC Encoding Verified! Matches Golden Data.")
        else:
            print(f"    ❌ Verification Failed. Errors: {errors}/{total}")
            # 打印前几个错误方便调试
            diff_idx = np.where(encoded_bits != golden)
            print(f"    First error at: Row {diff_idx[0][0]}, Col {diff_idx[1][0]}")
            print(f"    Mine: {encoded_bits[diff_idx[0][0], diff_idx[1][0]]}, Golden: {golden[diff_idx[0][0], diff_idx[1][0]]}")

    # 4. 保存中间结果供下一步使用 (可选)
    # 下一步是 Padding，我们需要把这 1,572,864 bits (3072*512) 传给 Step 2
    return encoded_bits

if __name__ == "__main__":
    run_tx_step1()