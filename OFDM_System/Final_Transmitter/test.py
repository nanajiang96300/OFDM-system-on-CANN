import numpy as np
import os

# 配置路径
FILE_PATH = "./input/x1_gm.bin"  # 如果文件在当前目录，直接写 "x1_gm.bin"

def main():
    if not os.path.exists(FILE_PATH):
        print(f"❌ 错误: 找不到文件 {FILE_PATH}")
        return

    # 1. 使用 uint8 读取
    print(f"正在读取文件: {FILE_PATH} ...")
    data = np.fromfile(FILE_PATH, dtype=np.uint8)

    # 2. 打印基础信息
    print("\n" + "="*30)
    print("       文件基础信息")
    print("="*30)
    print(f"数据类型: {data.dtype}")
    print(f"总字节数: {data.size}")
    print(f"一维维度: {data.shape}")
    print(f"前20个值: {data[:20]}")
    print(f"后20个值: {data[-20:]}")

    # 3. 维度分析 (针对你的 LDPC 项目)
    print("\n" + "="*30)
    print("       维度匹配分析")
    print("="*30)
    
    BATCH_SIZE = 3072  # 你代码中的固定 Batch
    
    # 检查是否能被 Batch 整除
    if data.size % BATCH_SIZE == 0:
        cols = data.size // BATCH_SIZE
        print(f"✅ 数据总量可以被 Batch ({BATCH_SIZE}) 整除")
        print(f"推测形状: ({BATCH_SIZE}, {cols})")
        
        if cols == 252:
            print("👉 分析: 这是一个【未补零】的文件 (每帧 252 位有效信息)。")
            print("   ⚠️ 警告: 送入 LDPC 编码前必须手动补 4 个零！")
        elif cols == 256:
            print("👉 分析: 这是一个【已补零/完整】的文件 (每帧 256 位)。")
            print("   ❓ 检查: 请确认这 256 位中，最后 4 位是否真的是 0？")
            # 检查最后 4 位是否为 0
            temp_reshape = data.reshape(BATCH_SIZE, 256)
            last_4_cols = temp_reshape[:, 252:]
            if np.all(last_4_cols == 0):
                print("   ✅ 确认: 最后 4 列全为 0，可以直接送入算子。")
            else:
                print("   ❌ 警告: 最后 4 列包含非零数据！")
                print("      这会导致 LDPC 校验失败，必须在代码中强制清零！")
        else:
            print(f"👉 未知列宽: {cols}")
    else:
        print(f"❌ 警告: 数据总量 ({data.size}) 无法被 Batch ({BATCH_SIZE}) 整除！")
        print(f"   余数: {data.size % BATCH_SIZE}")

if __name__ == "__main__":
    main()