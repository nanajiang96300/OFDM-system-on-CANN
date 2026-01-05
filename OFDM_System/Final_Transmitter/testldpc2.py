import numpy as np
import torch
import torch_npu
import os
import sys
import time

# ==================== 路径配置 ====================
sys.path.append(os.getcwd())

try:
    from pybind import ldpc_encode_custom
    from pybind import ldpc_custom  # 解码算子
    print("[Init] Pybind modules loaded successfully.")
except ImportError as e:
    print(f"❌ Error loading pybind modules: {e}")
    sys.exit(1)

# ==================== 严格对齐的维度配置 ====================
# 根据你的 Transmitter/Receiver 代码推导出的固定维度
LDPC_ROWS = 3072   # 必须是 3072 (12 chunks * 256)
K_VALID   = 252    # 有效信息位
K_PAD     = 256    # 补零后输入长度 (算子输入列数)
N_PAD     = 512    # 编码后输出长度 (算子输出列数)

# 矩阵路径
FILE_MATRIX_G = "./input/matrix_G_1227.bin"
FILE_MATRIX_H = "./input/matrix_H_1227.bin"

def load_matrix(filepath, shape, dtype=np.int8):
    if not os.path.exists(filepath):
        print(f"❌ Matrix file not found: {filepath}")
        # 仅用于调试逻辑，实际必须要有矩阵文件
        return np.random.randint(0, 2, size=shape).astype(dtype)
    return np.fromfile(filepath, dtype=dtype).reshape(shape)

def main():
    # 1. 初始化 NPU
    torch.npu.set_device(0)
    device = "npu:0"
    print(f"[Init] Device: {device} | Fixed Batch Size: {LDPC_ROWS}")

    # 2. 准备矩阵
    # G: (256, 512), H: (256, 512) - 维度取自你的代码逻辑
    print("[Step 1] Loading Matrices...")
    matrix_g_np = load_matrix(FILE_MATRIX_G, (K_PAD, N_PAD), dtype=np.int8)
    matrix_h_np = load_matrix(FILE_MATRIX_H, (K_PAD, N_PAD), dtype=np.int8)

    g_tensor = torch.from_numpy(matrix_g_np).to(device).contiguous()
    h_tensor = torch.from_numpy(matrix_h_np).to(device).contiguous()

    # 3. 生成数据 (按照固定 Batch 3072)
    print(f"[Step 2] Generating {LDPC_ROWS} frames of random data...")
    # 生成有效信息位 (3072, 252)
    # info_bits = np.random.randint(0, 2, size=(LDPC_ROWS, K_VALID)).astype(np.int8)
    
    # # 补零到 (3072, 256)
    # zeros = np.zeros((LDPC_ROWS, K_PAD - K_VALID), dtype=np.int8)
    # input_padded = np.hstack([info_bits, zeros]) 
    
    info_bits = np.random.randint(0, 2, size=(LDPC_ROWS, K_PAD)).astype(np.int8)
    
    # 补零到 (3072, 256)
  
    input_padded = info_bits
    
    
    # 编码器输入 Tensor
    in_tensor = torch.from_numpy(input_padded).to(device).contiguous()

    # 4. LDPC 编码
    print("[Step 3] Running LDPC Encode on NPU...")
    t0 = time.time()
    # 算子内部应该也是按照 3072 处理
    encoded_tensor = ldpc_encode_custom.run_ldpc_encode(in_tensor, g_tensor)
    torch.npu.synchronize()
    print(f"   -> Encode finished in {(time.time() - t0)*1000:.2f} ms")
    
    encoded_bits = encoded_tensor.cpu().numpy().astype(np.int8) # 预期 Shape: (3072, 512)

    # 验证一下编码输出形状是否符合预期
    if encoded_bits.shape[0] != LDPC_ROWS:
        print(f"⚠️ Warning: Encoder output rows {encoded_bits.shape[0]} != {LDPC_ROWS}")

    # 5. 注入错误 (模拟信道)
    # 每帧注入 5 个错误比特
    ERROR_COUNT = 5
    print(f"[Step 4] Injecting {ERROR_COUNT} bit errors per codeword...")
    noisy_bits = encoded_bits.copy()
    
    total_injected = 0
    for i in range(LDPC_ROWS):
        idx = np.random.choice(N_PAD, ERROR_COUNT, replace=False)
        noisy_bits[i, idx] ^= 1
        total_injected += len(idx)

    # 6. LDPC 译码
    print("[Step 5] Running LDPC Decode on NPU...")
    # 必须转为 uint8 (Receiver 代码中的做法)
    rx_tensor = torch.from_numpy(noisy_bits).to(device).to(torch.uint8).contiguous()
    
    t0 = time.time()
    # 算子原地修改 rx_tensor 或返回新 tensor，且维度固定为 3072 行
    ldpc_custom.run_ldpc_decode(rx_tensor, h_tensor)
    torch.npu.synchronize()
    print(f"   -> Decode finished in {(time.time() - t0)*1000:.2f} ms")

    # 7. 结果校验
    decoded_output = rx_tensor.cpu().numpy() # (3072, 512)
    
    # [可选] 如果你需要像 Receiver 那样做特殊位修复，请取消注释：
    decoded_output[:, 1] = decoded_output[:, 502]

    # 提取前 252 位有效信息
    decoded_info = decoded_output[:, :K_VALID].astype(np.int8)
    
    # 计算误码
    # 现在维度都是 (3072, 252)，不会再报错了
    bit_errors = np.sum(decoded_info != info_bits)
    ber = bit_errors / info_bits.size

    print("\n" + "="*40)
    print(f"           TEST RESULTS (Batch={LDPC_ROWS})")
    print("="*40)
    print(f"Total Bits:      {info_bits.size}")
    print(f"Injected Errors: {total_injected}")
    print(f"Residual Errors: {bit_errors}")
    print(f"BER:             {ber:.8f}")
    
    if bit_errors == 0:
        print("\n✅ LDPC Loopback Test PASSED.")
    else:
        print(f"\n❌ LDPC Loopback Test FAILED with {bit_errors} errors.")

if __name__ == "__main__":
    main()