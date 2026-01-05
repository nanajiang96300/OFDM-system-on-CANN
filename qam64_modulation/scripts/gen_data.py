import numpy as np
import os

def generate_qam64_test_data():
    """生成QAM64调制测试数据"""
    
    os.makedirs('./input', exist_ok=True)
    os.makedirs('./output', exist_ok=True)
    
    # 配置参数
    batch_size = 1024
    symbols_per_batch = 240
    bits_per_symbol = 6
    total_symbols = batch_size * symbols_per_batch
    total_bits = total_symbols * bits_per_symbol
    
    np.random.seed(42)
    
    print("生成QAM64调制测试数据...")
    print(f"配置: {batch_size}批次 × {symbols_per_batch}符号 = {total_symbols}符号")
    
    # 生成随机比特流
    input_bits = np.random.randint(0, 2, (batch_size, symbols_per_batch, bits_per_symbol), dtype=np.uint8)
    
    # QAM64格雷编码映射
    gray_map = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
    norm_factor = 1.0 / np.sqrt(42.0)  # 1/√42
    
    # 生成期望输出
    output_real = np.zeros((batch_size, symbols_per_batch), dtype=np.float32)
    output_imag = np.zeros((batch_size, symbols_per_batch), dtype=np.float32)
    
    for b in range(batch_size):
        for s in range(symbols_per_batch):
            b5, b4, b3, b2, b1, b0 = input_bits[b, s]
            i_index = (b5 << 2) | (b4 << 1) | b3
            q_index = (b2 << 2) | (b1 << 1) | b0
            output_real[b, s] = norm_factor * gray_map[i_index]
            output_imag[b, s] = norm_factor * gray_map[q_index]
    
    # 保存文件
    input_bits.flatten().astype(np.uint8).tofile('./input/input_bits.bin')
    output_real.flatten().astype(np.float16).tofile('./output/golden_symbols_real.bin')
    output_imag.flatten().astype(np.float16).tofile('./output/golden_symbols_imag.bin')
    
    print("✓ 数据生成完成")
    print(f"输入: {total_bits}比特")
    print(f"输出: {total_symbols}个QAM64符号")
    print(f"文件已保存到input/和output/目录")

if __name__ == "__main__":
    generate_qam64_test_data()