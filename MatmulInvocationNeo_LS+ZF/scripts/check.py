#!/usr/bin/env python3
# check_golden_ls_format.py - 检查Golden LS数据格式
import numpy as np

def check_golden_ls_format():
    print("🔍 分析Golden LS数据格式")
    print("="*40)
    
    golden_ls = np.fromfile("output/golden_ls_channel.bin", dtype=np.float32)
    print(f"总大小: {len(golden_ls)} float32")
    print(f"应该是: 32 × 512 = {32*512}")
    
    if len(golden_ls) == 32 * 512:
        golden_ls = golden_ls.reshape(32, 512)
        
        print(f"📊 各batch前几个值:")
        for batch in range(min(4, 32)):
            print(f"   Batch {batch}: {golden_ls[batch, :8]}")
            
        print(f"📊 中间位置（应该是虚部开始）:")
        for batch in range(min(4, 32)):
            print(f"   Batch {batch} [256:264]: {golden_ls[batch, 256:264]}")
            
        # 检查是否所有batch都有相同的第一个值
        first_values = golden_ls[:, 0]
        if np.allclose(first_values, first_values[0]):
            print("❌ 所有batch的第一个值都相同 - 可能数据格式理解错误")
            print(f"   所有第一个值: {first_values[0]}")
        else:
            print("✅ 不同batch有不同的值 - 数据格式可能正确")
            
        # 检查0.313721这个值是否在Golden LS中
        target_val = 0.313721
        matches = np.where(np.abs(golden_ls - target_val) < 0.001)
        if len(matches[0]) > 0:
            print(f"🔍 找到0.313721在Golden LS中的位置:")
            for i in range(min(5, len(matches[0]))):
                batch, pos = matches[0][i], matches[1][i]
                print(f"   位置[{batch}, {pos}]: {golden_ls[batch, pos]}")
        else:
            print("❌ Golden LS中没有找到0.313721这个值")
            print("   说明NPU输出的值不是直接来自Golden LS")
    else:
        print("❌ Golden LS文件大小不正确")

if __name__ == "__main__":
    check_golden_ls_format()