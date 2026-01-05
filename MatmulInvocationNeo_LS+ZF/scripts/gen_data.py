#!/usr/bin/env python3
# coding=utf-8
#
# gen_64qam_ofdm_data.py - 64-QAM OFDM信道估计测试数据生成
# ===============================================================================
import numpy as np
import os

def generate_64qam_constellation():
    """
    生成标准64-QAM星座图
    Returns: 64个复数星座点
    """
    constellation = []
    # 64-QAM: 8x8网格，每维度8个电平 (-7, -5, -3, -1, 1, 3, 5, 7)
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
    
    for i in levels:
        for q in levels:
            constellation.append(complex(i, q))
    
    constellation = np.array(constellation)
    # 归一化到单位平均功率
    power = np.mean(np.abs(constellation) ** 2)
    constellation = constellation / np.sqrt(power)
    
    return constellation

def build_compact_channel_matrix():
    """
    构建紧凑的OFDM信道估计矩阵 [16, 256] 复数
    基于LS估计 + 线性插值
    """
    N_SUBCARRIERS = 256
    N_PILOTS = 16
    
    matrix = np.zeros((N_PILOTS, N_SUBCARRIERS), dtype=np.complex64)
    
    # BPSK导频符号：+1, -1交替
    known_pilots = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N_PILOTS)])
    
    for pilot_idx in range(N_PILOTS):
        inv_pilot = 1.0 / known_pilots[pilot_idx]  # LS估计系数
        pilot_pos = pilot_idx * 16  # 导频在子载波中的位置
        
        for k in range(N_SUBCARRIERS):
            if k % 16 == 0:  # 导频位置
                if k == pilot_pos:
                    matrix[pilot_idx, k] = inv_pilot  # 直接LS估计
            else:  # 数据子载波位置 - 线性插值
                left_pilot_idx = k // 16
                right_pilot_idx = left_pilot_idx + 1
                
                if pilot_idx == left_pilot_idx and right_pilot_idx < N_PILOTS:
                    # 左侧导频的插值权重
                    left_pos = left_pilot_idx * 16
                    right_pos = right_pilot_idx * 16
                    weight_left = (right_pos - k) / (right_pos - left_pos)
                    matrix[pilot_idx, k] = weight_left * inv_pilot
                elif pilot_idx == right_pilot_idx and right_pilot_idx < N_PILOTS:
                    # 右侧导频的插值权重
                    left_pos = left_pilot_idx * 16
                    right_pos = right_pilot_idx * 16
                    weight_right = (k - left_pos) / (right_pos - left_pos)
                    matrix[pilot_idx, k] = weight_right * inv_pilot
                elif pilot_idx == left_pilot_idx and right_pilot_idx >= N_PILOTS:
                    # 边界外推（最后一个导频后的子载波）
                    matrix[pilot_idx, k] = inv_pilot
    
    return matrix

def complex_matrix_to_real_block(matrix_complex):
    """
    将复数矩阵转换为实数块矩阵
    [M, N] 复数 → [2M, 2N] 实数
    [[R, -I], [I, R]] 格式，支持复数矩阵乘法
    """
    M, N = matrix_complex.shape
    matrix_real = np.zeros((2*M, 2*N), dtype=np.float32)
    
    # 分离实部虚部
    R = np.real(matrix_complex)
    I = np.imag(matrix_complex)
    
    # 构建块矩阵，实现 (a+bi) * (c+di) = (ac-bd) + (ad+bc)i
    matrix_real[0:M, 0:N] = R        # 左上角: R
    matrix_real[0:M, N:2*N] = -I     # 右上角: -I
    matrix_real[M:2*M, 0:N] = I      # 左下角: I  
    matrix_real[M:2*M, N:2*N] = R    # 右下角: R
    
    return matrix_real.astype(np.float16)

def simulate_multipath_channel(batch_size, n_subcarriers, seed=None):
    """
    模拟真实的多径衰落信道
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 典型的室内多径时延profile (样本)
    tap_delays = [0, 1, 2, 4, 7, 12]  # 样本延迟
    tap_powers_db = [0, -2, -4, -7, -10, -15]  # dB
    tap_powers = 10 ** (np.array(tap_powers_db) / 10)
    tap_powers = tap_powers / np.sum(tap_powers)  # 归一化
    
    # 生成复高斯抽头系数
    channel_taps = []
    for power in tap_powers:
        h_real = np.sqrt(power/2) * np.random.randn(batch_size, 1)
        h_imag = np.sqrt(power/2) * np.random.randn(batch_size, 1)
        channel_taps.append(h_real + 1j * h_imag)
    
    # 计算频域信道响应
    channel_response = np.zeros((batch_size, n_subcarriers), dtype=np.complex64)
    
    for batch in range(batch_size):
        for k in range(n_subcarriers):
            h_k = 0
            for l, (delay, h_tap) in enumerate(zip(tap_delays, channel_taps)):
                if delay < n_subcarriers:  # 避免超出DFT长度
                    phase = -2 * np.pi * k * delay / n_subcarriers
                    h_k += h_tap[batch, 0] * np.exp(1j * phase)
            channel_response[batch, k] = h_k
    
    return channel_response

def gen_64qam_ofdm_data():
    """
    生成64-QAM OFDM信道估计测试数据
    """
    print("=" * 70)
    print("64-QAM OFDM信道估计测试数据生成")
    print("=" * 70)
    
    # 参数配置
    BATCH_SIZE = 32
    N_SUBCARRIERS = 256
    N_PILOTS = 16
    SNR_DB = 25  # 信噪比
    
    np.random.seed(2024)
    
    # 1. 生成64-QAM星座图
    print("1. 生成64-QAM星座图...")
    qam64_constellation = generate_64qam_constellation()
    print(f"   64-QAM星座图生成完成")
    print(f"   平均功率: {np.mean(np.abs(qam64_constellation)**2):.4f}")
    print(f"   幅度范围: [{np.abs(qam64_constellation).min():.3f}, {np.abs(qam64_constellation).max():.3f}]")
    
    # 2. 生成发送数据
    print("\n2. 生成发送数据...")
    
    # 数据子载波位置（除导频外）
    data_positions = []
    for k in range(N_SUBCARRIERS):
        if k % 16 != 0:  # 非导频位置
            data_positions.append(k)
    
    # 导频位置和数据位置分别处理
    tx_signal = np.zeros((BATCH_SIZE, N_SUBCARRIERS), dtype=np.complex64)
    
    # 插入BPSK导频 (位置: 0, 16, 32, ..., 240)
    pilot_symbols = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N_PILOTS)])
    for batch in range(BATCH_SIZE):
        for i, pilot_pos in enumerate(range(0, N_SUBCARRIERS, 16)):
            tx_signal[batch, pilot_pos] = pilot_symbols[i]
    
    # 插入64-QAM数据符号
    n_data_subcarriers = len(data_positions)
    data_indices = np.random.randint(0, 64, (BATCH_SIZE, n_data_subcarriers))
    
    for batch in range(BATCH_SIZE):
        for i, data_pos in enumerate(data_positions):
            tx_signal[batch, data_pos] = qam64_constellation[data_indices[batch, i]]
    
    print(f"   发送信号: [32, 256] 复数")
    print(f"   导频数量: {N_PILOTS} (BPSK)")
    print(f"   数据子载波: {n_data_subcarriers} (64-QAM)")
    print(f"   信号功率: {np.mean(np.abs(tx_signal)**2):.4f}")
    
    # 3. 模拟信道
    print("\n3. 模拟多径衰落信道...")
    channel_response = simulate_multipath_channel(BATCH_SIZE, N_SUBCARRIERS, seed=2024)
    
    print(f"   多径抽头数: 6")
    print(f"   信道增益范围: [{np.abs(channel_response).min():.3f}, {np.abs(channel_response).max():.3f}]")
    print(f"   信道功率: {np.mean(np.abs(channel_response)**2):.4f}")
    
    # 4. 添加噪声
    print(f"\n4. 添加AWGN噪声 (SNR = {SNR_DB} dB)...")
    
    signal_power = np.mean(np.abs(tx_signal * channel_response) ** 2)
    noise_power = signal_power / (10 ** (SNR_DB / 10))
    
    noise = np.sqrt(noise_power/2) * (np.random.randn(BATCH_SIZE, N_SUBCARRIERS) + 
                                     1j * np.random.randn(BATCH_SIZE, N_SUBCARRIERS))
    
    # 接收信号
    rx_signal_complex = tx_signal * channel_response + noise
    
    # 计算实际SNR
    actual_signal_power = np.mean(np.abs(tx_signal * channel_response) ** 2)
    actual_noise_power = np.mean(np.abs(noise) ** 2)
    actual_snr_db = 10 * np.log10(actual_signal_power / actual_noise_power)
    
    print(f"   设计SNR: {SNR_DB} dB")
    print(f"   实际SNR: {actual_snr_db:.2f} dB")
    print(f"   噪声功率: {noise_power:.6f}")
    
    # 5. Host端导频提取
    print("\n5. Host端导频提取...")
    
    pilots_complex = rx_signal_complex[:, ::16]  # 提取16个导频
    print(f"   导频提取: [32, 256] → [32, 16]")
    print(f"   导频位置: {list(range(0, N_SUBCARRIERS, 16))}")
    print(f"   导频幅度范围: [{np.abs(pilots_complex).min():.4f}, {np.abs(pilots_complex).max():.4f}]")
    
    # 转换为实数格式 [32, 16] → [32, 32]
    pilots_real_data = np.concatenate([
        np.real(pilots_complex), 
        np.imag(pilots_complex)
    ], axis=1).astype(np.float16)
    
    print(f"   实数转换: [32, 16] → [32, 32]")
    print(f"   数据范围: [{pilots_real_data.min():.4f}, {pilots_real_data.max():.4f}]")
    
    # 6. 构建紧凑信道估计矩阵
    print("\n6. 构建紧凑信道估计矩阵...")
    
    compact_matrix_complex = build_compact_channel_matrix()
    compact_matrix_real = complex_matrix_to_real_block(compact_matrix_complex)
    
    print(f"   信道矩阵: [16, 256] 复数")
    print(f"   实数矩阵: [32, 512] 实数块矩阵")
    print(f"   矩阵范围: [{compact_matrix_real.min():.4f}, {compact_matrix_real.max():.4f}]")
    
    # 7. 计算参考结果
    print("\n7. 计算参考结果...")
    
    # 复数域计算
    channel_est_complex = pilots_complex @ compact_matrix_complex
    print(f"   复数域: [32, 16] @ [16, 256] = [32, 256]")
    
    # 实数域验证
    golden_real = (pilots_real_data.astype(np.float32) @ 
                   compact_matrix_real.astype(np.float32)).astype(np.float32)
    
    # 复数结果转实数进行一致性检验
    channel_est_real_expected = np.concatenate([
        np.real(channel_est_complex), 
        np.imag(channel_est_complex)
    ], axis=1).astype(np.float32)
    
    # 验证转换一致性
    mse = np.mean((golden_real - channel_est_real_expected) ** 2)
    relative_error = np.sqrt(mse) / (np.mean(np.abs(channel_est_real_expected)) + 1e-8)
    
    print(f"   复数↔实数转换验证:")
    print(f"     MSE: {mse:.2e}")
    print(f"     相对误差: {relative_error:.3%}")
    
    if relative_error < 0.01:
        print("     ✅ 转换一致性验证通过!")
    else:
        print("     ⚠️ 转换误差较大!")
    
    # 8. 保存数据文件
    print("\n8. 保存数据文件...")
    os.system("mkdir -p input output")
    
    pilots_real_data.tofile("./input/x1_gm.bin")
    compact_matrix_real.tofile("./input/x2_gm.bin")
    golden_real.tofile("./output/golden.bin")
    
    # 9. 输出文件信息
    print("\n" + "=" * 70)
    print("64-QAM OFDM数据生成完成!")
    print("=" * 70)
    
    print("📁 输入文件:")
    print(f"   ./input/x1_gm.bin   - 导频数据 [32, 32] {pilots_real_data.dtype} ({pilots_real_data.nbytes/1024:.1f}KB)")
    print(f"   ./input/x2_gm.bin   - 紧凑矩阵 [32, 512] {compact_matrix_real.dtype} ({compact_matrix_real.nbytes/1024:.1f}KB)")
    print("📁 输出文件:")
    print(f"   ./output/golden.bin - 参考结果 [32, 512] {golden_real.dtype} ({golden_real.nbytes/1024:.1f}KB)")
    
    print("\n🚀 系统特性:")
    print(f"   调制方式: 64-QAM (数据) + BPSK (导频)")
    print(f"   信道模型: 6径衰落 + AWGN ({SNR_DB}dB)")
    print(f"   导频间隔: 16个子载波")
    print(f"   估计方法: LS + 线性插值")
    
    print("\n⚡ 优化效果:")
    print(f"   原始矩阵: [512×512] = 512KB")
    print(f"   紧凑矩阵: [32×512] = 32KB (减少16倍)")
    print(f"   输入数据: [32×32] vs [32×512] (减少16倍)")
    print(f"   计算复杂度: 32×32×512 vs 32×512×512 (减少16倍)")
    
    print("\n🎯 NPU计算:")
    print(f"   kernel操作: [32,32] × [32,512] = [32,512]")
    print(f"   数据类型: half × half = float")
    print(f"   多核并行: 8核处理32个batch")
    
    # 10. 统计信息
    print(f"\n📊 数据统计:")
    print(f"   导频功率: {np.mean(np.abs(pilots_complex)**2):.6f}")
    print(f"   估计结果功率: {np.mean(np.abs(channel_est_complex)**2):.6f}")
    print(f"   动态范围: {20*np.log10(np.abs(channel_est_complex).max()/np.abs(channel_est_complex).min()):.1f} dB")
    
    return True

if __name__ == "__main__":
    print("🎯 开始生成64-QAM OFDM信道估计测试数据...\n")
    
    try:
        success = gen_64qam_ofdm_data()
        
        if success:
            print("\n🎉 64-QAM OFDM数据生成成功!")
            print("\n📋 接下来的步骤:")
            print("   1. bash build.sh          # 编译kernel")
            print("   2. bash run.sh             # 运行NPU计算")  
            print("   3. python verify_result.py output/output.bin output/golden.bin  # 验证结果")
            print("\n💡 这将测试紧凑矩阵在真实64-QAM OFDM场景下的性能!")
            exit(0)
        else:
            print("\n❌ 数据生成失败!")
            exit(1)
            
    except Exception as e:
        print(f"\n❌ 数据生成出错: {e}")
        import traceback
        traceback.print_exc()
        exit(1)