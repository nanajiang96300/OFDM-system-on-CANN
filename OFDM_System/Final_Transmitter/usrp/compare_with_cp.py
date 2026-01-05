import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

def load_data():
    PATH_MATLAB = 'tx_signal_LDPC.mat'
    PATH_PYTHON = 'tx_signal_py_full.mat' # 确认文件名
    try:
        m_data = sio.loadmat(PATH_MATLAB)['tx_signal'].flatten()
        p_data = sio.loadmat(PATH_PYTHON)['tx_signal'].flatten()
        min_len = min(len(m_data), len(p_data))
        return m_data[:min_len], p_data[:min_len]
    except Exception as e:
        print(f"Read Error: {e}")
        return None, None

def check_segment(name, data_m, data_p, start_idx, length):
    end_idx = start_idx + length
    if end_idx > len(data_m): return False
    
    seg_m = data_m[start_idx:end_idx]
    seg_p = data_p[start_idx:end_idx]
    
    # 允许微小的浮点误差
    max_diff = np.max(np.abs(seg_m - seg_p))
    status = "✅ PASS" if max_diff < 1e-4 else f"❌ FAIL ({max_diff:.4f})"
    print(f"[{name:<16}] Range [{start_idx:<7}:{end_idx:<7}] | {status}")
    return max_diff < 1e-4

def main():
    m_data, p_data = load_data()
    if m_data is None: return

    print("-" * 60)
    
    # 参数定义
    SYM_LEN = 272        # 256 + 16
    CHUNK_SYMS = 298     # 每个块的数据符号数
    CHUNK_LEN = CHUNK_SYMS * SYM_LEN # 81056
    
    idx = 0
    
    # 1. 头部静默
    check_segment("Silence Head", m_data, p_data, idx, 10)
    idx += 10
    
    # 2. 循环检查 4 个 Block
    for i in range(4):
        print(f"\n--- Checking Block {i+1} ---")
        
        # SW1
        check_segment(f"Blk{i+1} SW1", m_data, p_data, idx, SYM_LEN)
        idx += SYM_LEN
        
        # SW2 or SW3
        sw_name = "SW2" if i == 0 else "SW3"
        check_segment(f"Blk{i+1} {sw_name}", m_data, p_data, idx, SYM_LEN)
        idx += SYM_LEN
        
        # Data Chunk (只检查第一个和最后一个符号，确保对齐)
        check_segment(f"Blk{i+1} DataStart", m_data, p_data, idx, SYM_LEN)
        
        # 【关键修正】：这里直接加上整个 Chunk 长度
        idx += CHUNK_LEN 

    # 3. 尾部静默
    print("\n--- Checking Tail ---")
    check_segment("Silence Tail", m_data, p_data, idx, 10)

if __name__ == "__main__":
    main()