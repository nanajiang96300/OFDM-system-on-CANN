"""
完整OFDM发送器 - NPU硬件加速独立版
文件名: ofdm_transmitter_benchmark.py

功能:
该脚本将 LDPC 编码 (torch_npu)、QAM/导频处理 (CPU) 和 IFFT 调制 (ACL) 
的所有逻辑集成在一个文件中，无需任何外部自定义 Python 模块。

依赖:
1. 硬件: Huawei Ascend NPU (e.g. 310B1/310P3/910)
2. 环境: CANN Toolkit, PyTorch, torch_npu
3. 文件: 
   - ./input/x2_gm.bin (LDPC H矩阵)
   - ./idft256_mat_1192.om (ATC转换后的模型)
"""

import os
import sys
import time
import argparse
import ctypes
import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Dict
from collections import defaultdict

# 深度学习框架导入
import torch
import torch_npu
try:
    from pybind import ldpc_encode_custom
except ImportError:
    print("[Error] 无法导入 'ldpc_encode_custom'。请确保已编译并安装该自定义算子。")
    sys.exit(1)

# ACL 导入
import acl

# ==============================================================================
# 第一部分: LDPC 编码器实现 (原 ldpc_encoder_module.py)
# ==============================================================================

class LDPCEncoder:
    """
    LDPC编码器类
    使用torch_npu自定义算子实现LDPC编码
    """
    
    def __init__(self, h_matrix_path="./input/x2_gm.bin", device="npu:0", verbose=False):
        self.device = device
        self.h_matrix_path = h_matrix_path
        self.h_matrix = None
        self.verbose = verbose
        
        # LDPC参数
        self.M = 256  # 行数
        self.K = 256  # 输入列数（需要padding）
        self.N = 512  # 输出列数
        self.K_actual = 252  # 实际输入列数
        self.num_blocks = 12  # 块数
    
    def load_h_matrix(self):
        """加载H矩阵到NPU设备"""
        if self.h_matrix is not None:
            return
        
        try:
            h_matrix_np = np.fromfile(self.h_matrix_path, dtype=np.int8)
            h_matrix_np = h_matrix_np.reshape(self.K, self.N)
            
            # 转移到NPU
            self.h_matrix = torch.from_numpy(h_matrix_np).to(self.device).contiguous()
            
            if self.verbose:
                print(f"[LDPC] H矩阵加载完成: {self.h_matrix.shape}")
                
        except FileNotFoundError:
            raise FileNotFoundError(
                f"H矩阵文件未找到: {self.h_matrix_path}\n"
                f"请确保文件路径正确，或使用set_h_matrix()方法直接设置H矩阵"
            )
        except Exception as e:
            raise RuntimeError(f"H矩阵加载失败: {e}")
    
    def encode(self, input_data):
        """
        执行LDPC编码
        输入: (12, 256, 252) int8
        输出: (12, 256, 512) int16
        """
        # 确保H矩阵已加载
        if self.h_matrix is None:
            self.load_h_matrix()
        
        # 1. 验证输入
        input_data = np.asarray(input_data, dtype=np.int8)
        if input_data.shape != (self.num_blocks, self.M, self.K_actual):
            raise ValueError(f"输入数据形状错误！期望: ({self.num_blocks}, {self.M}, {self.K_actual}), 实际: {input_data.shape}")
        
        # 2. Padding: (12, 256, 252) -> (12*256, 256)
        padded_data = np.zeros((self.num_blocks * self.M, self.K), dtype=np.int8)
        
        for block_idx in range(self.num_blocks):
            start_row = block_idx * self.M
            end_row = start_row + self.M
            padded_data[start_row:end_row, :self.K_actual] = input_data[block_idx, :, :]
        
        # 3. 转换为torch tensor并传输到NPU
        bits_in = torch.from_numpy(padded_data).to(self.device).contiguous()
        
        # 4. 调用LDPC编码算子
        output_npu = ldpc_encode_custom.run_ldpc_encode(bits_in, self.h_matrix)
        
        # 5. 传回CPU并转换为numpy
        output_np = output_npu.cpu().numpy()  # 形状: (12*256, 512)
        
        # 6. Reshape: (12*256, 512) -> (12, 256, 512)
        output_data = output_np.reshape(self.num_blocks, self.M, self.N)
        
        # 转换为int16
        output_data = output_data.astype(np.int16)
        
        return output_data


# ==============================================================================
# 第二部分: IFFT256 处理器实现 (ACL) (原 ifft256_module.py)
# ==============================================================================

# ACL常量
MODEL_BATCH = 1192
ACL_MEM_MALLOC_NORMAL_ONLY = 0
ACL_MEMCPY_HOST_TO_DEVICE = 0
ACL_MEMCPY_DEVICE_TO_HOST = 1
ACL_SUCCESS = 0
ACL_ERROR_REPEAT_INITIALIZE = 100002

# 全局ACL初始化状态
_acl_initialized = False

def check_ret(msg, ret):
    if ret != ACL_SUCCESS:
        raise RuntimeError(f"{msg} failed, ret={ret}")

def safe_acl_init():
    global _acl_initialized
    if _acl_initialized: return True
    ret = acl.init()
    if ret == ACL_SUCCESS or ret == ACL_ERROR_REPEAT_INITIALIZE:
        _acl_initialized = True
        return True
    else:
        raise RuntimeError(f"acl.init failed, ret={ret}")

def create_io_resources(model_desc, input_shape):
    # 计算输入大小并分配设备内存
    input_size = int(np.prod(input_shape) * np.dtype(np.float32).itemsize)
    input_device, ret = acl.rt.malloc(input_size, ACL_MEM_MALLOC_NORMAL_ONLY)
    check_ret("acl.rt.malloc input", ret)

    # 创建输入数据集
    input_buf = acl.create_data_buffer(input_device, input_size)
    input_ds = acl.mdl.create_dataset()
    _, ret = acl.mdl.add_dataset_buffer(input_ds, input_buf)
    check_ret("acl.mdl.add_dataset_buffer input", ret)

    # 准备输出资源
    out_num = acl.mdl.get_num_outputs(model_desc)
    output_ds = acl.mdl.create_dataset()
    out_dev, out_sizes, out_bufs = [], [], []

    for i in range(out_num):
        size_i = acl.mdl.get_output_size_by_index(model_desc, i)
        dev_i, ret = acl.rt.malloc(size_i, ACL_MEM_MALLOC_NORMAL_ONLY)
        check_ret("acl.rt.malloc output", ret)

        buf_i = acl.create_data_buffer(dev_i, size_i)
        _, ret = acl.mdl.add_dataset_buffer(output_ds, buf_i)
        check_ret("acl.mdl.add_dataset_buffer output", ret)

        out_dev.append(dev_i)
        out_sizes.append(size_i)
        out_bufs.append(buf_i)

    return {
        "input_device": input_device, "input_size": input_size,
        "input_buf": input_buf, "input_ds": input_ds,
        "out_dev": out_dev, "out_sizes": out_sizes,
        "out_bufs": out_bufs, "output_ds": output_ds,
    }

def destroy_io_resources(io_res):
    try:
        acl.rt.free(io_res["input_device"])
        acl.destroy_data_buffer(io_res["input_buf"])
        acl.mdl.destroy_dataset(io_res["input_ds"])
        for dev, buf in zip(io_res["out_dev"], io_res["out_bufs"]):
            acl.rt.free(dev)
            acl.destroy_data_buffer(buf)
        acl.mdl.destroy_dataset(io_res["output_ds"])
    except Exception:
        pass

def run_acl_model(model_id, model_desc, host_x, io_res):
    # H2D Copy
    input_bytes = host_x.tobytes()
    input_ptr = acl.util.bytes_to_ptr(input_bytes)
    ret = acl.rt.memcpy(io_res["input_device"], io_res["input_size"], input_ptr, io_res["input_size"], ACL_MEMCPY_HOST_TO_DEVICE)
    check_ret("acl.rt.memcpy H2D", ret)

    # Execute
    start = time.time()
    ret = acl.mdl.execute(model_id, io_res["input_ds"], io_res["output_ds"])
    check_ret("acl.mdl.execute", ret)
    elapsed = time.time() - start

    # D2H Copy
    out_size = io_res["out_sizes"][0]
    host_out_buf = ctypes.create_string_buffer(out_size)
    host_out_ptr = ctypes.addressof(host_out_buf)
    ret = acl.rt.memcpy(host_out_ptr, out_size, io_res["out_dev"][0], out_size, ACL_MEMCPY_DEVICE_TO_HOST)
    check_ret("acl.rt.memcpy D2H", ret)

    host_out_bytes = acl.util.ptr_to_bytes(host_out_ptr, out_size)
    host_out = np.frombuffer(host_out_bytes, dtype=host_x.dtype).reshape(host_x.shape)
    return host_out, elapsed

class IFFT256Processor:
    """IFFT256处理器类 (ACL)"""
    def __init__(self, model_path="idft256_mat_1192.om", device_id=0, verbose=False):
        self.model_path = model_path
        self.device_id = device_id
        self.model_batch = MODEL_BATCH
        self.verbose = verbose
        self.context = None
        self.stream = None
        self.model_id = None
        self.model_desc = None
        self.io_res = None
        self.is_initialized = False
        self._owns_context = False

    def initialize(self):
        if self.is_initialized: return
        safe_acl_init()
        
        # 尝试复用 torch_npu 的 context
        ret = acl.rt.set_device(self.device_id)
        self.context, ret = acl.rt.get_context()
        if ret != ACL_SUCCESS or self.context is None:
            self.context, ret = acl.rt.create_context(self.device_id)
            if ret != ACL_SUCCESS: raise RuntimeError(f"create_context failed, ret={ret}")
            self._owns_context = True
        else:
            self._owns_context = False

        self.stream, ret = acl.rt.create_stream()
        if ret != ACL_SUCCESS: raise RuntimeError(f"create_stream failed, ret={ret}")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        check_ret("acl.mdl.load_from_file", ret)

        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        check_ret("acl.mdl.get_desc", ret)

        input_shape = (self.model_batch, 2, 256)
        self.io_res = create_io_resources(self.model_desc, input_shape)
        self.is_initialized = True
        if self.verbose: print(f"[IFFT256] 初始化完成: {self.model_path}")

    def process(self, ofdm_symbols):
        if not self.is_initialized: raise RuntimeError("IFFT未初始化")
        
        if isinstance(ofdm_symbols, tuple):
            ofdm_real, ofdm_imag = ofdm_symbols
            ofdm_real = np.asarray(ofdm_real, dtype=np.float32)
            ofdm_imag = np.asarray(ofdm_imag, dtype=np.float32)
        else:
            ofdm_symbols = np.asarray(ofdm_symbols)
            ofdm_real = ofdm_symbols.real.astype(np.float32)
            ofdm_imag = ofdm_symbols.imag.astype(np.float32)

        host_input = np.zeros((self.model_batch, 2, 256), dtype=np.float32)
        host_input[:, 0, :] = ofdm_real
        host_input[:, 1, :] = ofdm_imag

        host_output, _ = run_acl_model(self.model_id, self.model_desc, host_input, self.io_res)

        ifft_real = host_output[:, 0, :]
        ifft_imag = host_output[:, 1, :]
        return (ifft_real + 1j * ifft_imag).astype(np.complex64)

    def finalize(self):
        if not self.is_initialized: return
        try:
            if self.io_res: destroy_io_resources(self.io_res)
            if self.model_id: acl.mdl.unload(self.model_id)
            if self.model_desc: acl.mdl.destroy_desc(self.model_desc)
            if self.stream: acl.rt.destroy_stream(self.stream)
            if hasattr(self, '_owns_context') and self._owns_context and self.context:
                acl.rt.destroy_context(self.context)
        except Exception: pass
        self.is_initialized = False
        if self.verbose: print("[IFFT256] 资源已释放")

    def __enter__(self): self.initialize(); return self
    def __exit__(self, exc_type, exc_val, exc_tb): self.finalize()


# ==============================================================================
# 第三部分: 性能监控与 CPU 辅助算法
# ==============================================================================

@dataclass
class TimingResult:
    module_name: str
    elapsed_ms: float
    timestamp: float

class PerformanceMonitor:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.module_stats = defaultdict(list)
        self.frame_timings = []
        self.frame_start_time = 0
        self.current_frame_timings = {}
        
    def start_frame(self):
        self.current_frame_timings = {}
        self.frame_start_time = time.perf_counter()
    
    def record_module(self, module_name: str, elapsed_ms: float):
        self.current_frame_timings[module_name] = elapsed_ms
        self.module_stats[module_name].append(elapsed_ms)
        if self.verbose:
            print(f"  [{module_name}] 耗时: {elapsed_ms:.3f} ms")
    
    def end_frame(self):
        frame_total = (time.perf_counter() - self.frame_start_time) * 1000
        self.current_frame_timings['total'] = frame_total
        self.frame_timings.append(self.current_frame_timings.copy())
    
    def print_summary(self):
        print("\n" + "=" * 80)
        print("性能统计摘要 (集成版)")
        print("=" * 80)
        
        summary = {k: np.mean(v) for k, v in self.module_stats.items() if v}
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

# 1. 在全局或类初始化时预计算查表 (LUT)
# QAM64 单维只有 8 种电平值
_QAM64_NORM = 6.48074069841
_QAM64_LEVELS = np.array([-3.5, -1.5, -1.5, 0.5, -0.5, 1.5, 1.5, 3.5], dtype=np.float32) / _QAM64_NORM
# 注意：上面的顺序是基于权重 [4, 2, 1] 的自然映射 (000->-3.5 ... 111->3.5)
# 但通常我们需要严格对应 bits [b0, b1, b2] -> index.
# index = b0*4 + b1*2 + b2*1.
# 0 (000) -> 0*4 + 0*2 + 0*1 = 0 -> -3.5
# 1 (001) -> -2.5 ...
# 让我们重新生成正确的线性映射表：
_QAM64_LUT = (np.arange(8, dtype=np.float32) * 2 - 7) / 2  # 生成 [-3.5, -2.5, ..., 3.5]
_QAM64_LUT = _QAM64_LUT / _QAM64_NORM

def qam64_modulation_optimized(bits):
    """
    极速版 QAM64 调制 (查表法)
    替代原有的 qam64_modulation_optimized
    """
    # 1. 确保输入是 int8 (LDPC/Padding输出通常已经是 int 类型，避免转 float)
    # 只需要 reshape，不需要 astype(float)
    # bits 形状: (Total_Bits, ) -> (N, 6)
    n_symbols = bits.size // 6
    bits_reshaped = bits.reshape(n_symbols, 6)
    
    # 2. 计算整数索引 (代替矩阵乘法)
    # 我们可以利用位运算或者整数加权求和，这比 float dot 快得多
    # 实部索引 (Bits 0,1,2): idx = b0*4 + b1*2 + b2*1
    # 虚部索引 (Bits 3,4,5): idx = b3*4 + b4*2 + b5*1
    # 这里的 bits 已经是 0/1 的整数
    
    # 利用 int8 的特性，直接加权
    # 注意：输入 bits 需要是整数类型 (int8/int16/int32)
    # 如果 bits 是 float，这里需要先转回 int，但通常流程里 padding 后还是 int
    
    # 权重广播: (N, 3) * (3,)
    # 实部索引 (0-7)
    real_indices = (bits_reshaped[:, 0] << 2) + (bits_reshaped[:, 1] << 1) + bits_reshaped[:, 2]
    
    # 虚部索引 (0-7)
    imag_indices = (bits_reshaped[:, 3] << 2) + (bits_reshaped[:, 4] << 1) + bits_reshaped[:, 5]
    
    # 3. 查表 (Fancy Indexing)
    # NumPy 的数组索引非常快
    real_part = _QAM64_LUT[real_indices]
    imag_part = _QAM64_LUT[imag_indices]
    
    return real_part, imag_part

def insert_pilots_optimized(qam_real, qam_imag):
    """向量化 导频插入 (CPU)"""
    data_per_ofdm = 220
    pilots_per_ofdm = 16
    nulls_per_ofdm = 20
    subcarriers = 256
    
    num_data_symbols = len(qam_real)
    num_ofdm = num_data_symbols // data_per_ofdm
    
    ofdm_real = np.zeros((num_ofdm, subcarriers), dtype=np.float32)
    ofdm_imag = np.zeros((num_ofdm, subcarriers), dtype=np.float32)
    
    all_indices = np.arange(subcarriers)
    pilot_indices = np.arange(10, 10 + pilots_per_ofdm * 15, 15)
    guard_indices = np.concatenate([np.arange(0, nulls_per_ofdm // 2), np.arange(subcarriers - nulls_per_ofdm // 2, subcarriers)])
    
    mask = np.ones(subcarriers, dtype=bool)
    mask[pilot_indices] = False
    mask[guard_indices] = False
    data_indices = all_indices[mask]
    
    ofdm_real[:, pilot_indices] = 1.0
    ofdm_real[:, data_indices] = qam_real[:num_ofdm*data_per_ofdm].reshape(num_ofdm, data_per_ofdm)
    ofdm_imag[:, data_indices] = qam_imag[:num_ofdm*data_per_ofdm].reshape(num_ofdm, data_per_ofdm)
    
    return ofdm_real, ofdm_imag


# ==============================================================================
# 第四部分: 主发送器与入口
# ==============================================================================

class CompleteOFDMTransmitterBenchmark:
    def __init__(self, h_matrix_path="./input/x2_gm.bin", ifft_model_path="./model/idft256_mat_1192.om", npu_device="npu:0", verbose=False):
        self.verbose = verbose
        # 实例化内部类
        self.ldpc_encoder = LDPCEncoder(h_matrix_path=h_matrix_path, device=npu_device, verbose=verbose)
        self.ifft_processor = IFFT256Processor(model_path=ifft_model_path, device_id=0, verbose=verbose)
        self.perf_monitor = PerformanceMonitor(verbose=verbose)
        
        self.num_ldpc_blocks = 12
        self.padding_bits = 576
        self.ldpc_rows = 256
        self.ldpc_input_cols = 252

    def initialize(self):
        print("[System] 正在初始化 NPU 资源...")
        t_start = time.time()
        self.ldpc_encoder.load_h_matrix()
        self.ifft_processor.initialize()
        print(f"[System] 初始化完成，耗时 {time.time() - t_start:.2f}s")
        
    def transmit(self):
        self.perf_monitor.start_frame()
        
        # 1. Source Gen
        t0 = time.perf_counter()
        data = np.random.randint(0, 2, size=(self.num_ldpc_blocks, self.ldpc_rows, self.ldpc_input_cols), dtype=np.int8)
        self.perf_monitor.record_module('1_source_gen', (time.perf_counter()-t0)*1000)
        
        # 2. LDPC
        t0 = time.perf_counter()
        encoded = self.ldpc_encoder.encode(data)
        self.perf_monitor.record_module('2_ldpc_encode (NPU)', (time.perf_counter()-t0)*1000)
        
        # 3. Padding
        t0 = time.perf_counter()
        padded = np.pad(encoded.ravel(), (0, self.padding_bits), 'constant')
        self.perf_monitor.record_module('3_zero_padding', (time.perf_counter()-t0)*1000)
        
        # 4. QAM
        t0 = time.perf_counter()
        qam_r, qam_i = qam64_modulation_optimized(padded)
        self.perf_monitor.record_module('4_qam64_mod', (time.perf_counter()-t0)*1000)
        
        # 5. Pilot
        t0 = time.perf_counter()
        ofdm_r, ofdm_i = insert_pilots_optimized(qam_r, qam_i)
        self.perf_monitor.record_module('5_pilot_insert', (time.perf_counter()-t0)*1000)
        
        # 6. IFFT
        t0 = time.perf_counter()
        result = self.ifft_processor.process((ofdm_r, ofdm_i))
        self.perf_monitor.record_module('6_ifft_mod (ACL)', (time.perf_counter()-t0)*1000)
        
        self.perf_monitor.end_frame()
        return result

    def __enter__(self): self.initialize(); return self
    def __exit__(self, exc_type, exc_val, exc_tb): 
        self.ifft_processor.finalize()
        print("[System] 资源已释放")

def main():
    parser = argparse.ArgumentParser(description="OFDM NPU Transmitter Benchmark (All-in-One)")
    parser.add_argument('--num_frames', type=int, default=100)
    parser.add_argument('--h_matrix', type=str, default='./input/x2_gm.bin')
    parser.add_argument('--ifft_model', type=str, default='./model/idft256_mat_1192.om')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    
    if not os.path.exists(args.h_matrix) or not os.path.exists(args.ifft_model):
        print("[Error] 缺少 H矩阵 或 IFFT模型文件，请检查路径。")
        return

    print("="*60)
    print(f"OFDM 发送端性能测试 (集成独立版)")
    print("="*60)
    
    try:
        with CompleteOFDMTransmitterBenchmark(args.h_matrix, args.ifft_model, verbose=args.verbose) as tx:
            print("\n>>> 正在预热...")
            for _ in range(10): tx.transmit()
            print(">>> 预热完成")
                
            print(f"\n>>> 开始测试 {args.num_frames} 帧...")
            start = time.perf_counter()
            for i in range(args.num_frames):
                tx.transmit()
                if (i+1) % 20 == 0: print(f"已处理 {i+1}/{args.num_frames} 帧")
            total_time = time.perf_counter() - start
            
            tx.perf_monitor.print_summary()
            print(f"FPS: {args.num_frames / total_time:.2f}")
            
    except Exception as e:
        print(f"\n运行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()