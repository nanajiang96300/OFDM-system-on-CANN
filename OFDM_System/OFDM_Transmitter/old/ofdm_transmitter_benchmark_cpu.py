"""
完整OFDM发送器 - 高性能向量化优化版
集成LDPC编码 + QAM调制 + 导频插入 + IFFT
包含详细性能分析
"""

import numpy as np
import sys
import os
import time
import argparse
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional
from collections import defaultdict

# ==================== 1. 性能测量工具 (保持不变) ====================

@dataclass
class TimingResult:
    module_name: str
    elapsed_ms: float
    timestamp: float

class PerformanceMonitor:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.timings: List[TimingResult] = []
        self.module_stats: Dict[str, List[float]] = defaultdict(list)
        self.frame_timings: List[Dict[str, float]] = []
        
    def start_frame(self):
        self.current_frame_timings = {}
        self.frame_start_time = time.perf_counter()
    
    def record_module(self, module_name: str, elapsed_ms: float):
        if hasattr(self, 'current_frame_timings'):
            self.current_frame_timings[module_name] = elapsed_ms
        self.module_stats[module_name].append(elapsed_ms)
        if self.verbose:
            print(f"  [{module_name}] 耗时: {elapsed_ms:.3f} ms")
    
    def end_frame(self):
        if hasattr(self, 'current_frame_timings'):
            frame_total = (time.perf_counter() - self.frame_start_time) * 1000
            self.current_frame_timings['total'] = frame_total
            self.frame_timings.append(self.current_frame_timings.copy())
    
    def print_summary(self):
        print("\n" + "=" * 80)
        print("性能统计摘要 (优化版)")
        print("=" * 80)
        
        summary = {}
        for k, v in self.module_stats.items():
            if v: summary[k] = np.mean(v)
        
        # 按耗时排序
        sorted_modules = sorted(summary.items(), key=lambda x: x[1], reverse=True)
        
        print(f"{'模块名称':<20} {'平均耗时(ms)':<15} {'占比':<10}")
        print("-" * 80)
        
        total_avg = np.mean([f['total'] for f in self.frame_timings]) if self.frame_timings else 0
        
        for name, avg_time in sorted_modules:
            pct = (avg_time / total_avg * 100) if total_avg > 0 else 0
            print(f"{name:<20} {avg_time:>10.3f} ms     {pct:>6.1f}%")
            
        print("-" * 80)
        print(f"{'总计 (Total)':<20} {total_avg:>10.3f} ms")
        print("=" * 80 + "\n")


# ==================== 2. 核心算法实现 (向量化优化版) ====================

# --- 优化点 1: 向量化 QAM64 调制 ---
def qam64_modulation_optimized(bits):
    """
    向量化 QAM64 调制 (无循环)
    输入: bits (numpy array, 0/1)
    输出: real_part, imag_part (归一化后的符号)
    """
    # 检查长度
    n_bits = len(bits)
    if n_bits % 6 != 0:
        raise ValueError(f"比特数 {n_bits} 不是 6 的倍数")
        
    # 1. 重塑为 (N, 6)
    # columns 0-2: Real bits, columns 3-5: Imag bits
    bits_reshaped = bits.reshape(-1, 6)
    
    # 2. 权重矩阵 [4, 2, 1] 用于二进制转十进制
    weights = np.array([4, 2, 1], dtype=np.float32)
    
    # 3. 矩阵乘法计算整数值 (0-7) -> 映射到 (-3.5 到 +3.5)
    # 映射公式: (val * 1) - 3.5 是不对的，标准格雷码映射通常是查表
    # 这里沿用你之前的逻辑: (b2*4 + b1*2 + b0) - 3.5 
    # 注意：工业级标准通常需要格雷码转换，这里为了性能对比保持逻辑一致
    
    real_vals = np.dot(bits_reshaped[:, 0:3], weights) - 3.5
    imag_vals = np.dot(bits_reshaped[:, 3:6], weights) - 3.5
    
    # 4. 归一化 (sqrt(42))
    norm_factor = 6.48074069841  # np.sqrt(42)
    real_part = real_vals / norm_factor
    imag_part = imag_vals / norm_factor
    
    return real_part, imag_part

# --- 优化点 2: 向量化 导频插入 ---
def insert_pilots_optimized(qam_real, qam_imag):
    """
    向量化 导频插入 (无循环)
    """
    # 参数配置
    data_per_ofdm = 220
    pilots_per_ofdm = 16
    nulls_per_ofdm = 20
    subcarriers = 256
    
    num_data_symbols = len(qam_real)
    num_ofdm = num_data_symbols // data_per_ofdm
    
    # 1. 预分配结果矩阵
    ofdm_real = np.zeros((num_ofdm, subcarriers), dtype=np.float32)
    ofdm_imag = np.zeros((num_ofdm, subcarriers), dtype=np.float32)
    
    # 2. 生成索引掩码 (只需计算一次)
    all_indices = np.arange(subcarriers)
    
    # 导频位置: 10, 25, 40...
    pilot_indices = np.arange(10, 10 + pilots_per_ofdm * 15, 15)
    
    # 保护频带位置: 前10个，后10个
    guard_indices = np.concatenate([
        np.arange(0, nulls_per_ofdm // 2),
        np.arange(subcarriers - nulls_per_ofdm // 2, subcarriers)
    ])
    
    # 数据位置: 排除导频和保护频带
    mask = np.ones(subcarriers, dtype=bool)
    mask[pilot_indices] = False
    mask[guard_indices] = False
    data_indices = all_indices[mask]
    
    # 检查数据载波数量是否正确
    assert len(data_indices) == data_per_ofdm, f"数据载波计算错误: {len(data_indices)} != {data_per_ofdm}"
    
    # 3. 批量赋值 (Vectorized Assignment)
    
    # A. 插入导频 (固定为 1.0 + 0j)
    ofdm_real[:, pilot_indices] = 1.0
    ofdm_imag[:, pilot_indices] = 0.0
    
    # B. 插入数据
    # 先将扁平的 QAM 符号 reshape 为 (帧数, 每帧数据量)
    qam_r_view = qam_real[:num_ofdm*data_per_ofdm].reshape(num_ofdm, data_per_ofdm)
    qam_i_view = qam_imag[:num_ofdm*data_per_ofdm].reshape(num_ofdm, data_per_ofdm)
    
    # 利用 NumPy 的广播机制直接赋值
    ofdm_real[:, data_indices] = qam_r_view
    ofdm_imag[:, data_indices] = qam_i_view
    
    # C. 保护频带已经是 0.0 (初始化时 zeros)，无需操作
    
    return ofdm_real, ofdm_imag


# ==================== 3. 模拟模块封装 ====================

class LDPCEncoderSim:
    """LDPC 编码器 (模拟)"""
    def __init__(self, h_matrix_path, device='npu:0', verbose=False):
        self.verbose = verbose
    
    def load_h_matrix(self):
        if self.verbose: print("  [Sim] LDPC H矩阵加载 (跳过)")

    def encode(self, data):
        # input: (12, 256, 252) -> output: (12, 256, 512)
        # 简单模拟: 复制数据 + 随机校验位
        n_blocks, rows, cols = data.shape
        out_cols = 512
        
        # 预分配
        encoded = np.zeros((n_blocks, rows, out_cols), dtype=np.int8)
        encoded[:, :, :cols] = data
        # 快速生成随机校验位
        encoded[:, :, cols:] = np.random.randint(0, 2, size=(n_blocks, rows, out_cols-cols), dtype=np.int8)
        
        # 模拟一点计算延迟 (比纯 Python 循环快，比硬件慢)
        # time.sleep(0.005) 
        return encoded

class IFFT256ProcessorSim:
    """IFFT 处理器 (模拟)"""
    def __init__(self, model_path, device_id=0, verbose=False):
        self.verbose = verbose
        
    def initialize(self):
        if self.verbose: print("  [Sim] IFFT 处理器初始化")
            
    def process(self, freq_data):
        # freq_data: (real, imag) tuple
        real, imag = freq_data
        complex_data = real + 1j * imag
        
        # 使用 NumPy FFT (CPU 版本)
        # 注意: 真实的 ACL/NPU 版本会更快，且不需要 CPU 计算
        time_domain = np.fft.ifft(complex_data, axis=1)
        
        # 强制转换为 complex64 (float32)
        return time_domain.astype(np.complex64)
    
    def finalize(self):
        pass


# ==================== 4. 完整发送器类 ====================

class CompleteOFDMTransmitterBenchmark:
    def __init__(self, h_matrix_path="", ifft_model_path="", npu_device="npu:0", verbose=False):
        self.verbose = verbose
        
        # 参数
        self.num_ldpc_blocks = 12
        self.ldpc_rows = 256
        self.ldpc_input_cols = 252
        self.ldpc_output_cols = 512
        self.padding_bits = 576
        self.total_bits = 1573440
        
        # 模块
        self.ldpc_encoder = LDPCEncoderSim(h_matrix_path, verbose=verbose)
        self.ifft_processor = IFFT256ProcessorSim(ifft_model_path, verbose=verbose)
        self.perf_monitor = PerformanceMonitor(verbose=verbose)
        
    def initialize(self):
        print("[System] 初始化资源...")
        self.ldpc_encoder.load_h_matrix()
        self.ifft_processor.initialize()
        
    def generate_source_data(self):
        start = time.perf_counter()
        total_bits = self.num_ldpc_blocks * self.ldpc_rows * self.ldpc_input_cols
        # 使用 numpy 快速生成
        data = np.random.randint(0, 2, size=total_bits, dtype=np.int8)
        data = data.reshape(self.num_ldpc_blocks, self.ldpc_rows, self.ldpc_input_cols)
        
        self.perf_monitor.record_module('1_source_gen', (time.perf_counter()-start)*1000)
        return data

    def transmit(self):
        self.perf_monitor.start_frame()
        
        # 1. Source Gen
        source = self.generate_source_data()
        
        # 2. LDPC Encode
        t0 = time.perf_counter()
        encoded = self.ldpc_encoder.encode(source)
        self.perf_monitor.record_module('2_ldpc_encode', (time.perf_counter()-t0)*1000)
        
        # 3. Zero Padding
        t0 = time.perf_counter()
        flat = encoded.ravel() # 使用 ravel() 而不是 flatten() 避免复制
        padded = np.pad(flat, (0, self.padding_bits), 'constant')
        self.perf_monitor.record_module('3_zero_padding', (time.perf_counter()-t0)*1000)
        
        # 4. QAM64 Mod (Optimized)
        t0 = time.perf_counter()
        qam_r, qam_i = qam64_modulation_optimized(padded)
        self.perf_monitor.record_module('4_qam64_mod', (time.perf_counter()-t0)*1000)
        
        # 5. Pilot Insert (Optimized)
        t0 = time.perf_counter()
        ofdm_r, ofdm_i = insert_pilots_optimized(qam_r, qam_i)
        self.perf_monitor.record_module('5_pilot_insert', (time.perf_counter()-t0)*1000)
        
        # 6. IFFT (Simulated)
        t0 = time.perf_counter()
        time_signal = self.ifft_processor.process((ofdm_r, ofdm_i))
        self.perf_monitor.record_module('6_ifft_mod', (time.perf_counter()-t0)*1000)
        
        self.perf_monitor.end_frame()
        return time_signal

    def cleanup(self):
        self.ifft_processor.finalize()
        
    def __enter__(self):
        self.initialize()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

# ==================== 5. 主程序入口 ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_frames', type=int, default=10, help='测试帧数')
    parser.add_argument('--verbose', action='store_true', help='打印详细日志')
    args = parser.parse_args()
    
    print("="*60)
    print(f"OFDM 发送端性能测试 (向量化优化版)")
    print("="*60)
    
    with CompleteOFDMTransmitterBenchmark(verbose=args.verbose) as tx:
        # 预热
        print("预热中...")
        for _ in range(3):
            tx.transmit()
            
        # 正式测试
        print(f"开始测试 {args.num_frames} 帧...")
        start_all = time.perf_counter()
        
        for i in range(args.num_frames):
            tx.transmit()
            if (i+1) % 10 == 0:
                print(f"已处理 {i+1} 帧")
                
        end_all = time.perf_counter()
        
        # 报告
        tx.perf_monitor.print_summary()
        
        total_time = end_all - start_all
        fps = args.num_frames / total_time
        print(f"总体吞吐量: {fps:.2f} FPS")
        print("注意: 这里的 IFFT 和 LDPC 仍为 CPU 模拟，真实 NPU 会更快。")
        print("但 QAM 和 Pilot 插入的耗时应该已经从几百ms降至 <5ms。")

if __name__ == "__main__":
    main()