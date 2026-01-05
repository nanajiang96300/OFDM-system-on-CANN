import numpy as np

class CPUQAM64Demodulator:
    def __init__(self):
        """
        64-QAM CPU解调器
        采用向量化查找表映射方式，绕过NPU对复数及分支判断的局限性
        """
        # 64-QAM 标准格点 (Gray 映射): -7, -5, -3, -1, 1, 3, 5, 7
        # 判决门限（用于分桶）
        self.thresholds = np.array([-6, -4, -2, 0, 2, 4, 6])
        
        # 预计算 0-7 索引对应的 3位比特 Gray 码表
        # 对应：-7(000), -5(001), -3(011), -1(010), 1(110), 3(111), 5(101), 7(100)
        self.gray_map = np.array([
            [0,0,0], [0,0,1], [0,1,1], [0,1,0], 
            [1,1,0], [1,1,1], [1,0,1], [1,0,0]
        ], dtype=np.uint8)

        # 归一化因子: sqrt(42)
        self.norm_factor = np.sqrt(42.0)

    def demodulate(self, xr_np, xi_np):
        """
        输入: 
            xr_np, xi_np: (Batch, N) 形状的 float32 数组，代表 ZF 均衡后的实部和虚部
        输出: 
            bits: (Batch, N, 6) 形状的 uint8 数组，代表解调后的比特流
        """
        # 1. 还原到标准格点量级 [-7, 7]
        r = xr_np * self.norm_factor
        i = xi_np * self.norm_factor

        # 2. 查找区间索引 (0 到 7)
        # np.digitize 会返回输入值属于 thresholds 定义的哪个桶
        idx_r = np.digitize(r, self.thresholds)
        idx_i = np.digitize(i, self.thresholds)

        # 3. 查表映射比特
        # 利用 NumPy 的高级索引一次性映射所有点
        bits_r = self.gray_map[idx_r] # 维度: (Batch, N, 3)
        bits_i = self.gray_map[idx_i] # 维度: (Batch, N, 3)

        # 4. 合并 I 和 Q 的比特流 -> (Batch, N, 6)
        # 排布方式: [I_b0, I_b1, I_b2, Q_b3, Q_b4, Q_b5]
        bits = np.concatenate([bits_r, bits_i], axis=-1)
        
        return bits

# ==================== 测试验证部分 ====================

def test_qam64_verification():
    print("=== [Test] 64-QAM CPU Demodulator Verification ===")
    
    # 1. 配置参数
    batch_size = 10
    num_subcarriers = 220
    demodulator = CPUQAM64Demodulator()
    
    # 2. 构造测试数据：模拟调制过程
    # 随机生成格点索引 (0-7)
    tx_idx_r = np.random.randint(0, 8, (batch_size, num_subcarriers))
    tx_idx_i = np.random.randint(0, 8, (batch_size, num_subcarriers))
    
    # 映射到标准电平
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
    xr_ideal = levels[tx_idx_r] / np.sqrt(42.0)
    xi_ideal = levels[tx_idx_i] / np.sqrt(42.0)
    
    # 获取原始比特（用于对比）
    expected_bits_r = demodulator.gray_map[tx_idx_r]
    expected_bits_i = demodulator.gray_map[tx_idx_i]
    expected_bits = np.concatenate([expected_bits_r, expected_bits_i], axis=-1)
    
    # 3. 模拟接收端（加入微量噪声，模拟均衡后的残留误差）
    noise_scale = 0.02
    xr_received = xr_ideal + np.random.normal(0, noise_scale, xr_ideal.shape)
    xi_received = xi_ideal + np.random.normal(0, noise_scale, xi_ideal.shape)
    
    # 4. 运行解调
    print(f"[Run] Demodulating {batch_size}x{num_subcarriers} symbols...")
    rx_bits = demodulator.demodulate(xr_received, xi_received)
    
    # 5. 结果分析
    error_mask = (rx_bits != expected_bits)
    total_errors = np.sum(error_mask)
    total_bits = expected_bits.size
    ber = total_errors / total_bits
    
    # 6. 打印报告
    print("-" * 50)
    print(f"Result Statistics:")
    print(f"  - Total Bits processed: {total_bits}")
    print(f"  - Bit Errors detected:  {total_errors}")
    print(f"  - Bit Error Rate (BER): {ber:.6e}")
    
    if total_errors == 0:
        print("\n✅ Verification SUCCESS: Demodulated bits match source bits perfectly.")
    else:
        print("\n❌ Verification FAILED: Errors found in demodulation.")

    # 打印前 2 个符号的对比细节
    print("\nDetail Check (First 2 Symbols of Batch 0):")
    for s in range(2):
        print(f"  Symbol {s}:")
        print(f"    Input (Normalized): ({xr_received[0,s]:.4f} + {xi_received[0,s]:.4f}j)")
        print(f"    Expected Bits:      {expected_bits[0,s]}")
        print(f"    Demodulated Bits:   {rx_bits[0,s]}")

if __name__ == "__main__":
    test_qam64_verification()