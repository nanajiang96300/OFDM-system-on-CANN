#!/usr/bin/env python3
# coding=utf-8
#
# gen_fusion_ofdm_data.py - LS估计+ZF均衡融合算子数据生成
# ===============================================================================
import numpy as np
import os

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

def zf_equalization_reference(rx_signal, channel_response, regularization=1e-6):
    """
    参考ZF均衡实现
    Args:
        rx_signal: 接收信号 [batch, subcarriers] 复数
        channel_response: 信道响应 [batch, subcarriers] 复数
        regularization: 正则化参数避免除零
    Returns:
        equalized_signal: 均衡后信号 [batch, subcarriers] 复数
    """
    # ZF均衡公式: X_hat = Y * conj(H) / |H|^2
    h_conj = np.conj(channel_response)
    h_power = np.abs(channel_response) ** 2 + regularization
    
    equalized = rx_signal * h_conj / h_power
    return equalized

def gen_fusion_ofdm_data():
    """
    生成LS估计+ZF均衡融合算子的完整测试数据
    """
    print("🔗 LS估计+ZF均衡融合算子数据生成")
    print("="*70)
    
    # 参数配置
    BATCH_SIZE = 32
    N_SUBCARRIERS = 256
    N_PILOTS = 16
    
    np.random.seed(2024)
    
    # 1. 生成发送信号（QPSK调制，简化处理）
    print("1. 生成发送信号...")
    
    qpsk_constellation = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)
    tx_signal = np.zeros((BATCH_SIZE, N_SUBCARRIERS), dtype=np.complex64)
    
    # 插入BPSK导频 (位置: 0, 16, 32, ..., 240)
    pilot_symbols = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N_PILOTS)])
    for batch in range(BATCH_SIZE):
        for i, pilot_pos in enumerate(range(0, N_SUBCARRIERS, 16)):
            tx_signal[batch, pilot_pos] = pilot_symbols[i]
    
    # 插入QPSK数据符号
    data_positions = [k for k in range(N_SUBCARRIERS) if k % 16 != 0]
    for batch in range(BATCH_SIZE):
        for pos in data_positions:
            tx_signal[batch, pos] = qpsk_constellation[np.random.randint(0, 4)]
    
    print(f"   发送信号: [32, 256] 复数")
    print(f"   导频: {N_PILOTS}个BPSK, 数据: {len(data_positions)}个QPSK")
    print(f"   信号功率: {np.mean(np.abs(tx_signal)**2):.4f}")
    
    # 2. 生成信道响应（简化但真实）
    print("2. 生成信道响应...")
    
    # 生成平坦衰落信道 + 小的频选成分
    base_channel = (0.8 + 0.1 * np.random.randn(BATCH_SIZE, 1) + 
                   1j * (0.1 + 0.05 * np.random.randn(BATCH_SIZE, 1)))
    
    # 添加频选特性
    freq_selective = np.zeros((BATCH_SIZE, N_SUBCARRIERS), dtype=np.complex64)
    for batch in range(BATCH_SIZE):
        for k in range(N_SUBCARRIERS):
            # 简单的频域衰落模型
            freq_factor = 1.0 + 0.1 * np.sin(2 * np.pi * k / N_SUBCARRIERS) + \
                         0.05 * np.cos(4 * np.pi * k / N_SUBCARRIERS)
            phase_shift = 0.1 * np.pi * k / N_SUBCARRIERS
            freq_selective[batch, k] = freq_factor * np.exp(1j * phase_shift)
    
    channel_response = base_channel * freq_selective
    
    print(f"   信道增益范围: [{np.abs(channel_response).min():.3f}, {np.abs(channel_response).max():.3f}]")
    print(f"   信道功率: {np.mean(np.abs(channel_response)**2):.4f}")
    
    # 3. 生成接收信号（无噪声，简化验证）
    print("3. 生成接收信号...")
    
    rx_signal_complex = tx_signal * channel_response
    
    print(f"   接收信号功率: {np.mean(np.abs(rx_signal_complex)**2):.4f}")
    print(f"   接收信号范围: [{np.abs(rx_signal_complex).min():.4f}, {np.abs(rx_signal_complex).max():.4f}]")
    
    # 4. 准备LS估计输入
    print("4. 准备LS估计输入...")
    
    # 提取导频
    pilots_complex = rx_signal_complex[:, ::16]  # [32, 16]
    print(f"   导频提取: [32, 256] → [32, 16]")
    
    # 转换为实数格式 [32, 16] → [32, 32]
    pilots_real_data = np.concatenate([
        np.real(pilots_complex), 
        np.imag(pilots_complex)
    ], axis=1).astype(np.float16)
    
    # 构建紧凑信道估计矩阵
    compact_matrix_complex = build_compact_channel_matrix()
    compact_matrix_real = complex_matrix_to_real_block(compact_matrix_complex)
    
    print(f"   导频实数化: [32, 32]")
    print(f"   紧凑矩阵: [32, 512]")
    
    # 5. 计算LS估计的理想结果（用于验证）
    print("5. 计算LS估计理想结果...")
    
    # 软件LS估计
    ls_channel_complex = pilots_complex @ compact_matrix_complex  # [32, 256]
    
    # 转换为实数块格式（模拟NPU LS估计输出）
    ls_channel_real_expected = np.concatenate([
        np.real(ls_channel_complex), 
        np.imag(ls_channel_complex)
    ], axis=1).astype(np.float32)  # [32, 512]
    
    print(f"   LS估计结果: [32, 256] → [32, 512] 实数格式")
    print(f"   LS估计精度检验...")
    
    # 验证LS估计质量
    ls_error = np.mean(np.abs(ls_channel_complex - channel_response))
    ls_relative_error = ls_error / (np.mean(np.abs(channel_response)) + 1e-8)
    print(f"     LS估计误差: {ls_error:.4f} (相对误差: {ls_relative_error:.2%})")
    
    # 6. 准备ZF均衡输入（接收信号）
    print("6. 准备ZF均衡输入...")
    
    # 接收信号转换为实虚部分离格式
    rx_real = np.real(rx_signal_complex).astype(np.float16)
    rx_imag = np.imag(rx_signal_complex).astype(np.float16)
    
    print(f"   接收信号实部: [32, 256] range [{rx_real.min():.4f}, {rx_real.max():.4f}]")
    print(f"   接收信号虚部: [32, 256] range [{rx_imag.min():.4f}, {rx_imag.max():.4f}]")
    
    # 7. 计算端到端理想结果（LS估计+ZF均衡）
    print("7. 计算端到端理想结果...")
    
    # 方法1：使用LS估计的信道响应做ZF均衡
    equalized_with_ls = zf_equalization_reference(rx_signal_complex, ls_channel_complex)
    
    # 方法2：使用真实信道响应做ZF均衡（理想上界）
    equalized_with_true = zf_equalization_reference(rx_signal_complex, channel_response)
    
    # 转换为half精度（模拟NPU输出格式）
    eq_real_golden = np.real(equalized_with_ls).astype(np.float32)
    eq_imag_golden = np.imag(equalized_with_ls).astype(np.float32)
    
    print(f"   ZF均衡(LS信道): 幅度[{np.abs(equalized_with_ls).min():.3f}, {np.abs(equalized_with_ls).max():.3f}]")
    print(f"   ZF均衡(真实信道): 幅度[{np.abs(equalized_with_true).min():.3f}, {np.abs(equalized_with_true).max():.3f}]")
    
    # 检验恢复质量
    tx_error_ls = np.mean(np.abs(equalized_with_ls - tx_signal))
    tx_error_true = np.mean(np.abs(equalized_with_true - tx_signal))
    print(f"   发送信号恢复误差: LS信道 {tx_error_ls:.4f}, 真实信道 {tx_error_true:.4f}")
    
    # 8. 保存所有数据文件
    print("8. 保存数据文件...")
    os.system("mkdir -p input output")
    
    # === 融合算子输入文件 ===
    pilots_real_data.tofile("./input/x1_gm.bin")              # LS估计：导频数据
    compact_matrix_real.tofile("./input/x2_gm.bin")           # LS估计：紧凑矩阵
    rx_real.tofile("./input/rx_signal_real.bin")              # ZF均衡：接收信号实部
    rx_imag.tofile("./input/rx_signal_imag.bin")              # ZF均衡：接收信号虚部
    
    # === 验证用的golden结果 ===
    eq_real_golden.tofile("./output/golden_eq_real.bin")      # 最终ZF均衡结果实部
    eq_imag_golden.tofile("./output/golden_eq_imag.bin")      # 最终ZF均衡结果虚部
    
    # === 分析用的中间结果和原始数据 ===
    ls_channel_real_expected.tofile("./output/golden_ls_channel.bin")  # LS估计中间结果
    np.real(tx_signal).astype(np.float32).tofile("./output/original_tx_real.bin")
    np.imag(tx_signal).astype(np.float32).tofile("./output/original_tx_imag.bin")
    np.real(channel_response).astype(np.float32).tofile("./output/true_channel_real.bin")
    np.imag(channel_response).astype(np.float32).tofile("./output/true_channel_imag.bin")
    np.real(rx_signal_complex).astype(np.float32).tofile("./output/rx_complex_real.bin")
    np.imag(rx_signal_complex).astype(np.float32).tofile("./output/rx_complex_imag.bin")
    
    # 9. 输出文件信息总结
    print("\n" + "="*70)
    print("融合算子数据生成完成!")
    print("="*70)
    
    print("📁 输入文件 (融合算子):")
    print(f"   ./input/x1_gm.bin - 导频数据 [32,32] {pilots_real_data.dtype} ({pilots_real_data.nbytes/1024:.1f}KB)")
    print(f"   ./input/x2_gm.bin - LS矩阵 [32,512] {compact_matrix_real.dtype} ({compact_matrix_real.nbytes/1024:.1f}KB)")
    print(f"   ./input/rx_signal_real.bin - 接收信号实部 [32,256] {rx_real.dtype} ({rx_real.nbytes/1024:.1f}KB)")
    print(f"   ./input/rx_signal_imag.bin - 接收信号虚部 [32,256] {rx_imag.dtype} ({rx_imag.nbytes/1024:.1f}KB)")
    
    print("📁 Golden结果 (验证用):")
    print(f"   ./output/golden_eq_real.bin - 均衡结果实部 [32,256] float32 ({eq_real_golden.nbytes/1024:.1f}KB)")
    print(f"   ./output/golden_eq_imag.bin - 均衡结果虚部 [32,256] float32 ({eq_imag_golden.nbytes/1024:.1f}KB)")
    print(f"   ./output/golden_ls_channel.bin - LS估计中间结果 [32,512] float32 ({ls_channel_real_expected.nbytes/1024:.1f}KB)")
    
    print("\n🔗 融合数据流:")
    print("   输入: 导频[32,32] + LS矩阵[32,512] + 接收信号[32,256]复数")
    print("   阶段1: 导频 × LS矩阵 → 信道估计[32,512]实数")
    print("   阶段2: 信道估计 → 格式转换 → 信道[32,256]复数")
    print("   阶段3: 接收信号 ÷ 信道 → 均衡信号[32,256]复数")
    print("   输出: 均衡信号[32,256] 实部+虚部")
    
    print("\n📊 关键参数:")
    print(f"   发送信号功率: {np.mean(np.abs(tx_signal)**2):.4f}")
    print(f"   信道增益范围: [{np.abs(channel_response).min():.3f}, {np.abs(channel_response).max():.3f}]")
    print(f"   LS估计相对误差: {ls_relative_error:.2%}")
    print(f"   ZF均衡恢复误差: {tx_error_ls:.4f}")
    print(f"   数据类型: 无噪声，简化验证")
    
    print("\n💡 验证目标:")
    print("   ✅ LS估计精度 (中间结果检查)")
    print("   ✅ ZF均衡精度 (最终结果)")
    print("   ✅ 端到端误差累积")
    print("   ✅ 发送信号恢复质量")
    print("   ✅ 融合算子数值稳定性")
    
    return True

if __name__ == "__main__":
    print("🎯 开始生成LS估计+ZF均衡融合算子测试数据...\n")
    
    try:
        success = gen_fusion_ofdm_data()
        
        if success:
            print("\n🎉 融合数据生成成功!")
            print("\n📋 下一步:")
            print("   1. bash build.sh          # 编译融合算子")
            print("   2. bash run.sh             # 运行融合NPU计算")
            print("   3. python verify_fusion_result.py  # 验证端到端结果")
            print("\n🚀 融合优势:")
            print("   ✅ 零CPU-NPU数据搬运")
            print("   ✅ 端到端NPU计算")  
            print("   ✅ 最低延迟 + 最高吞吐量")
            exit(0)
        else:
            print("\n❌ 数据生成失败!")
            exit(1)
            
    except Exception as e:
        print(f"\n❌ 数据生成出错: {e}")
        import traceback
        traceback.print_exc()
        exit(1)