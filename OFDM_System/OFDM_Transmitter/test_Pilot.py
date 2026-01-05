import numpy as np
import time

# ==================== 修复后的极速版 OFDM 映射器 ====================
class CPUOFDMMapperOptimized:
    def __init__(self, batch_size=1192):
        self.batch_size = batch_size
        self.n_fft = 256
        
        # 1. 计算导频索引 (Visual Domain)
        pilot_offsets = [117, 103, 89, 75, 57, 39, 25, 11]
        self.pilot_indices = sorted([128 - x for x in pilot_offsets] + [128 + x for x in pilot_offsets])
        
        # 2. 计算排除位 (7 Guard, 6 Guard, 7 DC)
        guard_left = set(range(0, 7))
        guard_right = set(range(250, 256))
        dc_center = set(range(125, 132))
        
        excluded = set(self.pilot_indices) | guard_left | guard_right | dc_center
        self.data_indices_single = np.array([i for i in range(256) if i not in excluded], dtype=np.int32)
        
        # 3. 预分配内存并初始化
        self.frame_buffer = np.zeros((batch_size, 256), dtype=np.complex64)
        
        # --- 修复点：将 pilot_values 定义为 self 属性 ---
        self.pilot_values = np.array([
            0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j, -0.7071 - 0.7071j,
            0.7071 + 0.7071j, -0.7071 - 0.7071j, 0.7071 - 0.7071j, -0.7071 + 0.7071j,
            -0.7071 - 0.7071j, 0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j,
            0.7071 + 0.7071j, -0.7071 + 0.7071j, 0.7071 - 0.7071j, -0.7071 - 0.7071j
        ], dtype=np.complex64)
        
        # 初始化时就填入导频，运行过程中不再变动
        self.frame_buffer[:, self.pilot_indices] = self.pilot_values
        
        # 4. 预计算全量扁平化索引
        row_offsets = np.arange(batch_size)[:, None] * 256
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_symbols(self, data_symbols):
        """
        输入: data_symbols (1192, 220)
        输出: 频域帧 (1192, 256)
        """
        # 利用 ravel() 获取 1D 视图，执行一次性 scatter 赋值
        self.frame_buffer.ravel()[self.flat_data_indices] = data_symbols.ravel()
        return self.frame_buffer

# ==================== 验证测试函数 ====================
def test_optimized_mapping():
    batch_size = 1192
    num_data = 220
    data_in = (np.random.randn(batch_size, num_data) + 1j*np.random.randn(batch_size, num_data)).astype(np.complex64)
    
    mapper = CPUOFDMMapperOptimized(batch_size=batch_size)
    
    # 计时
    t0 = time.perf_counter()
    for _ in range(100):
        tx_freq = mapper.map_symbols(data_in)
    t_avg = (time.perf_counter() - t0) * 1000 / 100
    
    print(f"\n🚀 Optimized OFDM Mapping Latency: {t_avg:.4f} ms")
    print(f"   Shape Check: {tx_freq.shape}")
    print(f"   DC Check (Index 128): {tx_freq[0, 128]} (Should be 0j)")
    print(f"   Guard Check (Index 0): {tx_freq[0, 0]} (Should be 0j)")
    
    # 这里不会报错了
    print(f"   Pilot Check (Index 11): {tx_freq[0, 11]} (Should be {mapper.pilot_values[0]})")
    
    # 进一步核对导频是否准确
    if np.allclose(tx_freq[0, mapper.pilot_indices], mapper.pilot_values):
        print("✅ Pilot Verification Passed!")

if __name__ == "__main__":
    test_optimized_mapping()