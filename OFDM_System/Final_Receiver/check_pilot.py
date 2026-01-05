import numpy as np

def check_indices():
    # 1. 模拟发射端逻辑
    tx_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
    tx_indices = sorted([128 - x for x in tx_offsets] + [128 + x for x in tx_offsets])
    
    # 2. 模拟接收端逻辑 (从之前代码复制)
    rx_protect = np.concatenate([np.arange(-128, -121), np.arange(-3, 4), np.arange(122, 128)]) + 128
    rx_pilot_raw = np.array([-117,-103,-89,-75,-57,-39,-25,-11,11,25,39,57,75,89,103,117]) + 128
    
    print(f"发射端导频数量: {len(tx_indices)}")
    print(f"接收端导频数量: {len(rx_pilot_raw)}")
    
    # 比较内容
    diff = set(tx_indices) ^ set(rx_pilot_raw)
    if len(diff) == 0:
        print("✅ 导频索引完全一致。")
    else:
        print(f"❌ 导频索引不匹配！差异: {diff}")
        print(f"TX: {tx_indices}")
        print(f"RX: {rx_pilot_raw}")

if __name__ == "__main__":
    check_indices()