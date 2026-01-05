import numpy as np

# ==================== 1. 定义标准协议 ====================
# 格雷码表：索引 0-7 对应电平 -7, -5, -3, -1, 1, 3, 5, 7
# 这里的顺序必须保证相邻两个符号只有 1 bit 不同
GRAY_TABLE = np.array([
    [0,0,0], [0,0,1], [0,1,1], [0,1,0], 
    [1,1,0], [1,1,1], [1,0,1], [1,0,0]
], dtype=np.uint8)

LEVELS = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
NORM = np.sqrt(42.0)

# ==================== 2. 编写映射/解调函数 ====================

def standalone_mapper(bits):
    """
    bits: (N, 6) -> 每行 6 个 bit [b0,b1,b2, b3,b4,b5]
    """
    # 提取 I 路 (b0,b1,b2) 和 Q 路 (b3,b4,b5)
    b_i = bits[:, 0:3]
    b_q = bits[:, 3:6]
    
    # 将比特转为二进制索引 (用于定位 GRAY_TABLE)
    # 计算公式: b0*4 + b1*2 + b2*1
    idx_bin_i = (b_i[:,0].astype(int) << 2) | (b_i[:,1].astype(int) << 1) | b_i[:,2].astype(int)
    idx_bin_q = (b_q[:,0].astype(int) << 2) | (b_q[:,1].astype(int) << 1) | b_q[:,2].astype(int)
    
    # 映射表：二进制值 (0-7) -> 在 LEVELS 中对应的位置
    # 比如二进制 011(3) 对应格雷码表中的索引 2，即电平 -3
    bin_to_gray_idx = np.array([0, 1, 3, 2, 7, 6, 4, 5])
    
    real_idx = bin_to_gray_idx[idx_bin_i]
    imag_idx = bin_to_gray_idx[idx_bin_q]
    
    return (LEVELS[real_idx] + 1j * LEVELS[imag_idx]) / NORM

def standalone_demapper(complex_syms):
    """
    complex_syms: (N,) 复数信号
    """
    xr = complex_syms.real * NORM
    xi = complex_syms.imag * NORM
    
    thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
    
    # 判定格雷码表索引 (0-7)
    idx_r = np.clip(np.digitize(xr, thresholds), 0, 7)
    idx_i = np.clip(np.digitize(xi, thresholds), 0, 7)
    
    # 直接查表还原比特
    bits_i = GRAY_TABLE[idx_r]
    bits_q = GRAY_TABLE[idx_i]
    
    return np.concatenate([bits_i, bits_q], axis=1)

# ==================== 3. 运行验证 ====================

def run_test():
    print("=== 64-QAM Logic Standalone Test ===")
    
    # 测试 1: 遍历所有可能的 64 种组合
    # 生成从 000000 到 111111 的所有比特组合
    all_combinations = np.array([list(format(i, '06b')) for i in range(64)], dtype=np.uint8)
    
    # 映射
    symbols = standalone_mapper(all_combinations)
    
    # 解调
    recovered_bits = standalone_demapper(symbols)
    
    # 比较
    errors = np.sum(all_combinations != recovered_bits)
    
    print(f"Total combinations tested: 64")
    print(f"Total bit errors: {errors}")
    
    if errors == 0:
        print("✅ [SUCCESS] 映射与解调逻辑完全闭环！")
        
        # 打印一张映射表供参考
        print("\nMapping Sample (First 8):")
        print("Bits [b0b1b2 b3b4b5] | Symbol (I + Qj)")
        print("-" * 40)
        for i in range(8):
            b_str = "".join(map(str, all_combinations[i]))
            print(f"{b_str[:3]} {b_str[3:]}          | {symbols[i].real:.3f} {symbols[i].imag:+.3f}j")
    else:
        print("❌ [FAIL] 逻辑仍有不匹配，请检查对应关系。")

if __name__ == "__main__":
    run_test()