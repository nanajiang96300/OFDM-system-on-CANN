#!/usr/bin/python3
# coding=utf-8
import sys
import numpy as np
import os

# 容差设置
relative_tol = 1e-2   # 1%相对容差
absolute_tol = 1e-4   # 绝对容差 
error_tol = 0.02      # 2%元素错误率容差

def get_subcarrier_regions():
    """定义新架构的子载波区域映射"""
    DC_INDEX = 128
    pilot_offsets = np.array([-117, -103, -89, -75, -57, -39, -25, -11, 
                              11, 25, 39, 57, 75, 89, 103, 117])
    pilot_indices = DC_INDEX + pilot_offsets
    
    g1 = np.arange(0, 7)          # 左保护带
    data1 = np.arange(7, 125)     # 左数据区
    dc_reg = np.arange(125, 132)  # DC隔离区
    data2 = np.arange(132, 250)    # 右数据区
    g2 = np.arange(250, 256)      # 右保护带
    
    # 220个有效子载波 (数据区除去导频)
    active_mask = np.concatenate([data1, data2])
    valid_data_indices = np.array([idx for idx in active_mask if idx not in pilot_indices])
    
    return {
        "pilots": pilot_indices,
        "valid": valid_data_indices,
        "dc": dc_reg,
        "guards": np.concatenate([g1, g2])
    }

def real_to_complex_result(real_result):
    """将实数结果转换回复数: [Batch, 512] -> [Batch, 256]"""
    BATCH, TWO_N = real_result.shape
    N = TWO_N // 2
    real_part = real_result[:, 0:N]
    imag_part = real_result[:, N:2*N]
    return real_part + 1j * imag_part

def verify_result(output_file, golden_file):
    print("="*70)
    print("OFDM信道估计验证 (架构: 7-118-7-118-6)")
    print("="*70)
    
    # 获取区域定义
    regions = get_subcarrier_regions()
    
    # 读取数据 (算子输出通常为 float32)
    try:
        output = np.fromfile(output_file, dtype=np.float32).reshape(-1, 512)
        golden = np.fromfile(golden_file, dtype=np.float32).reshape(-1, 512)
    except Exception as e:
        print(f"❌ 数据读取失败: {e}")
        return False

    BATCH = output.shape[0]
    print(f"✅ 成功读取数据: Batch={BATCH}, 256子载波(实数对)")

    # 1. 转换回复数域分析
    out_c = real_to_complex_result(output)
    gold_c = real_to_complex_result(golden)

    # 2. 针对 220 个有效载荷子载波进行高精度验证
    valid_out = out_c[:, regions["valid"]]
    valid_gold = gold_c[:, regions["valid"]]
    
    abs_error = np.abs(valid_out - valid_gold)
    mse = np.mean(abs_error ** 2)
    signal_mag = np.mean(np.abs(valid_gold))
    rel_mae = np.mean(abs_error) / (signal_mag + 1e-9)

    print(f"\n📊 有效载荷区分析 (220 Subcarriers):")
    print(f"   相对 MAE:     {rel_mae:.4%}")
    print(f"   MSE:          {mse:.2e}")
    print(f"   平均信号幅度:  {signal_mag:.4f}")

    # 3. 验证无效区域是否为零 (保护带和DC)
    invalid_indices = np.concatenate([regions["guards"], regions["dc"]])
    invalid_energy = np.mean(np.abs(out_c[:, invalid_indices])**2)
    
    print(f"\n🚫 无效区域验证 (Guards & DC):")
    if invalid_energy < 1e-7:
        print(f"   状态: ✅ 已清零 (能量: {invalid_energy:.2e})")
    else:
        print(f"   状态: ⚠️ 存在残留能量 (能量: {invalid_energy:.2e})")

    # 4. 逐元素实数比较 (用于断言)
    # 我们只对有效区域进行严格断言
    out_valid_real = output[:, np.concatenate([regions["valid"], regions["valid"]+256])]
    gold_valid_real = golden[:, np.concatenate([regions["valid"], regions["valid"]+256])]
    
    is_close = np.isclose(out_valid_real, gold_valid_real, rtol=relative_tol, atol=absolute_tol)
    error_ratio = 1.0 - np.mean(is_close)

    print(f"\n⚖️  断言统计 (有效区实数元素):")
    print(f"   不同元素比例: {error_ratio:.3%}")
    print(f"   容差要求:     {error_tol:.1%}")

    # 5. 结果判断
    pass_accuracy = rel_mae <= 0.05
    pass_error_rate = error_ratio <= error_tol
    
    print(f"\n📋 最终结论:")
    print(f"   [精度] {'✅ 通过' if pass_accuracy else '❌ 失败'}")
    print(f"   [一致性] {'✅ 通过' if pass_error_rate else '❌ 失败'}")

    if pass_accuracy and pass_error_rate:
        print(f"\n🎉 总体结果: ✅ 通过验证!")
        return True
    else:
        print(f"\n❌ 总体结果: ❌ 验证失败!")
        return False

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python verify_result.py <output_bin> <golden_bin>")
        sys.exit(1)
    
    success = verify_result(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)