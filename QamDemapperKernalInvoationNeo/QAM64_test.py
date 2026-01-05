import numpy as np
import time

def test_cpu_qam64_demod_performance():
    # --- 1. 参数设置 ---
    num_symbols = 298          # 符号数
    num_data_subcarriers = 220 # 数据子载波
    bits_per_symbol = 6        # 64QAM
    
    # 理论总比特数: 298 * 220 * 6 = 393,360 bits
    expected_bits = num_symbols * num_data_subcarriers * bits_per_symbol

    print(f"📊 开始测试 CPU 64QAM 解调性能")
    print(f"输入规模: [{num_symbols}, {num_data_subcarriers}] 复数信号")
    print(f"预期输出: {expected_bits} bits")
    print("-" * 50)

    # --- 2. 模拟均衡后的输入信号 (ZF 均衡输出) ---
    # 生成 [-7, -5, -3, -1, 1, 3, 5, 7] 范围内的复数信号并加入随机噪声
    input_signal = (np.random.choice([-7, -5, -3, -1, 1, 3, 5, 7], (num_symbols, num_data_subcarriers)) + 
                    1j * np.random.choice([-7, -5, -3, -1, 1, 3, 5, 7], (num_symbols, num_data_subcarriers)))
    # 加入微小噪声模拟实际情况
    input_signal += (np.random.randn(num_symbols, num_data_subcarriers) + 1j * np.random.randn(num_symbols, num_data_subcarriers)) * 0.1

    # --- 3. 性能测试循环 ---
    num_iters = 1000  # 运行1000次取平均，消除系统随机波动
    latencies = []

    for i in range(num_iters):
        start_time = time.perf_counter()

        # --- A. 硬判决解调逻辑 (向量化实现) ---
        # 获取实部和虚部
        I = input_signal.real
        Q = input_signal.imag

        # 64QAM 解调映射逻辑 (简化格雷码映射示例)
        # 实际解调会根据标准星座图进行阈值判定
        # 这里模拟最耗时的判决与位拼接过程
        res_bits = np.zeros((num_symbols, num_data_subcarriers, bits_per_symbol), dtype=np.int8)
        
        # 模拟 3 bits I 和 3 bits Q 的判定过程
        # bit 0,1,2 来自 I; bit 3,4,5 来自 Q
        res_bits[:,:,0] = (I > 0).astype(np.int8)
        res_bits[:,:,1] = (np.abs(I) < 4).astype(np.int8)
        res_bits[:,:,2] = (np.abs(np.abs(I) - 4) < 2).astype(np.int8)
        
        res_bits[:,:,3] = (Q > 0).astype(np.int8)
        res_bits[:,:,4] = (np.abs(Q) < 4).astype(np.int8)
        res_bits[:,:,5] = (np.abs(np.abs(Q) - 4) < 2).astype(np.int8)

        # --- B. 展平为一维比特流 (对应 LDPC 输入准备) ---
        final_bits = res_bits.flatten()
        
        # --- C. 去掉补零 (De-padding) ---
        # 你的逻辑：393,360 -> 393,216 (3组LDPC)
        ldpc_input_bits = final_bits[:393216]

        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000) # 毫秒

    # --- 4. 统计结果 ---
    avg_latency = np.mean(latencies)
    throughput_mbps = (expected_bits / (avg_latency / 1000)) / 1e6

    print(f"平均解调耗时: {avg_latency:.4f} ms")
    print(f"最大解调耗时: {np.max(latencies):.4f} ms")
    print(f"CPU 解调吞吐量: {throughput_mbps:.2f} Mbps")
    print(f"精度验证: 得到 {len(ldpc_input_bits)} bits (符合3组LDPC需求)")
    print("-" * 50)

if __name__ == "__main__":
    test_cpu_qam64_demod_performance()