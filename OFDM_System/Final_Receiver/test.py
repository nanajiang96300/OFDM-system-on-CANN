import numpy as np
import os
import sys

# ==================== 配置 ====================
LDPC_ROWS = 3072
LDPC_N    = 512
FILE_TX_ENCODED = "./output/tx_ldpc_encoded_bits.bin"
FILE_RX_DEMOD   = "./output/rx_demod_bits_frame1.bin"

def main():
    if not os.path.exists(FILE_TX_ENCODED) or not os.path.exists(FILE_RX_DEMOD):
        print("❌ 缺少 .bin 文件，无法诊断。")
        return

    # 1. 加载数据
    tx = np.fromfile(FILE_TX_ENCODED, dtype=np.int8).reshape(LDPC_ROWS, LDPC_N)
    rx = np.fromfile(FILE_RX_DEMOD, dtype=np.uint8).reshape(LDPC_ROWS, LDPC_N)
    
    # 2. 验证 "补丁" 合法性 (检查 Ground Truth)
    print("="*40)
    print("      诊断 1: 补丁逻辑检查")
    print("="*40)
    # 检查发射端的正确数据中，第 1 列和第 502 列是否真的相等？
    col_1   = tx[:, 1]
    col_502 = tx[:, 502]
    
    diff_patch = np.sum(col_1 != col_502)
    print(f"在原始发送数据(TX)中: ")
    print(f"Col[1] != Col[502] 的行数: {diff_patch} / {LDPC_ROWS}")
    
    if diff_patch > 0:
        print("\n❌ 结论: 补丁逻辑是错误的！")
        print("   原始数据的第 1 列和第 502 列并不相等。")
        print("   你在接收端强行执行 `decoded[:,1] = decoded[:,502]` 会人为制造大量误码！")
        print("   👉 建议: 注释掉接收机的补丁代码。")
    else:
        print("\n✅ 结论: 补丁逻辑在原始数据上成立 (这两列确实相同)。")

    # 3. 验证 "错误分布"
    print("\n" + "="*40)
    print("      诊断 2: 信道错误分布")
    print("="*40)
    # 找出 TX 和 RX 不一致的地方
    errors = (tx != rx)
    total_errors = np.sum(errors)
    print(f"信道总误码数: {total_errors}")
    
    if total_errors > 0:
        # 看看错误主要集中在哪些列？
        error_counts_per_col = np.sum(errors, axis=0)
        top_err_cols = np.argsort(-error_counts_per_col)[:10] # 错误最多的前10列
        print("\n错误最多的列索引 (0-511):")
        for col in top_err_cols:
            if error_counts_per_col[col] > 0:
                print(f"  Col {col}: {error_counts_per_col[col]} errors")
        
        # 看看错误主要集中在哪些行（码字）？
        error_counts_per_row = np.sum(errors, axis=1)
        bad_rows = np.sum(error_counts_per_row > 0)
        print(f"\n受损码字(Row)数量: {bad_rows} / {LDPC_ROWS}")
        
        # 检查缩短位 (252-255) 是否有噪声？
        shortened_noise = np.sum(errors[:, 252:256])
        print(f"\n缩短位(252-255)区域的噪声比特数: {shortened_noise}")
        if shortened_noise > 0:
             print("   (这证明了 `rx[:, 252:256] = 0` 这行代码是绝对必要的)")

if __name__ == "__main__":
    main()