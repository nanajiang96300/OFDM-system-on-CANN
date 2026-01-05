"""
完整OFDM发送器 - 全PyTorch NPU流水线版
目标：消除中间环节的CPU-NPU数据搬运，实现最大吞吐量
"""

import torch
import torch_npu
import numpy as np
import sys
import os
import time
import argparse
from dataclasses import dataclass
from typing import Tuple, List, Dict
from collections import defaultdict

# ==================== 导入硬件算子 ====================
try:
    from ldpc_encoder_module import LDPCEncoder
    from ifft256_module import IFFT256Processor
except ImportError as e:
    sys.exit(f"错误: 无法导入算子模块: {e}")

# 全局设备配置
DEVICE = "npu:0"
torch.npu.set_device(DEVICE)

# ==================== 1. PyTorch 版算法实现 (NPU) ====================

class TorchAlgo:
    """包含所有通信算法的 PyTorch 实现"""
    
    @staticmethod
    def qam64_modulate(bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        PyTorch 版 QAM64 调制
        输入: bits [N] (int8/float on NPU)
        输出: real, imag [N/6] (float32 on NPU)
        """
        # 1. 转换类型并 Reshape (无内存拷贝)
        # 假设输入已经是 NPU 上的 Tensor
        bits = bits.to(torch.float32).view(-1, 6)
        
        # 2. 权重向量 (常驻 NPU)
        # [4, 2, 1]
        weights = torch.tensor([4.0, 2.0, 1.0], device=bits.device)
        
        # 3. 矩阵乘法代替循环 (NPU 擅长这个)
        # bits[:, :3] shape: [M, 3], weights: [3] -> result: [M]
        real_vals = torch.matmul(bits[:, 0:3], weights) - 3.5
        imag_vals = torch.matmul(bits[:, 3:6], weights) - 3.5
        
        # 4. 归一化
        norm_factor = 6.48074069841
        return real_vals / norm_factor, imag_vals / norm_factor

    @staticmethod
    def insert_pilots(qam_real: torch.Tensor, qam_imag: torch.Tensor):
        """
        PyTorch 版导频插入
        输入: qam_real/imag (NPU Tensor)
        输出: ofdm_real/imag (NPU Tensor)
        """
        data_per_ofdm = 220
        pilots_per_ofdm = 16
        nulls_per_ofdm = 20
        subcarriers = 256
        
        num_data_symbols = qam_real.numel()
        num_ofdm = num_data_symbols // data_per_ofdm
        
        # 1. 预分配 NPU 内存
        ofdm_real = torch.zeros((num_ofdm, subcarriers), device=qam_real.device, dtype=torch.float32)
        ofdm_imag = torch.zeros((num_ofdm, subcarriers), device=qam_real.device, dtype=torch.float32)
        
        # 2. 计算索引 (建议在初始化时预计算好，为了演示这里实时计算)
        # 注意：使用 torch.arange 在 NPU 上生成索引
        all_indices = torch.arange(subcarriers, device=qam_real.device)
        
        pilot_indices = torch.arange(10, 10 + pilots_per_ofdm * 15, 15, device=qam_real.device)
        
        guard_low = torch.arange(0, nulls_per_ofdm // 2, device=qam_real.device)
        guard_high = torch.arange(subcarriers - nulls_per_ofdm // 2, subcarriers, device=qam_real.device)
        guard_indices = torch.cat([guard_low, guard_high])
        
        # 生成 Mask
        mask = torch.ones(subcarriers, dtype=torch.bool, device=qam_real.device)
        mask[pilot_indices] = False
        mask[guard_indices] = False
        data_indices = all_indices[mask]
        
        # 3. 填充导频
        ofdm_real[:, pilot_indices] = 1.0
        ofdm_imag[:, pilot_indices] = 0.0
        
        # 4. 填充数据 (利用 index_put 或者高级索引)
        qam_r_reshaped = qam_real[:num_ofdm*data_per_ofdm].view(num_ofdm, data_per_ofdm)
        qam_i_reshaped = qam_imag[:num_ofdm*data_per_ofdm].view(num_ofdm, data_per_ofdm)
        
        ofdm_real[:, data_indices] = qam_r_reshaped
        ofdm_imag[:, data_indices] = qam_i_reshaped
        
        return ofdm_real, ofdm_imag

# ==================== 2. LDPC 封装 (强制返回 Tensor) ====================

class LDPCEncoderNPU(LDPCEncoder):
    """继承原LDPC类，但强制让数据留在 NPU 上"""
    def encode_tensor(self, input_data_npu):
        """
        输入: input_data_npu (Tensor on NPU, int8, shape [12, 256, 252])
        输出: output_data_npu (Tensor on NPU, int16, shape [12, 256, 512])
        """
        # 1. Padding
        # NPU 上的 Tensor 操作
        batch, rows, cols_in = input_data_npu.shape
        # 我们需要 pad 到 256 列 (self.K)
        # input is [12, 256, 252]
        # pad logic: 最后一维 pad (0, 4) -> (252+4=256)
        padded_npu = torch.nn.functional.pad(input_data_npu, (0, 4))
        
        # Reshape to [Batch*Rows, Cols] -> [12*256, 256]
        bits_in_flat = padded_npu.view(-1, self.K)
        
        # 2. 调用自定义算子
        # 假设 ldpc_encode_custom.run_ldpc_encode 接受 Tensor 并返回 Tensor
        import ldpc_encode_custom
        output_npu = ldpc_encode_custom.run_ldpc_encode(bits_in_flat, self.h_matrix)
        
        # 3. Reshape Back [12, 256, 512]
        output_reshaped = output_npu.view(self.num_blocks, self.M, self.N)
        
        return output_reshaped

# ==================== 3. 性能监控 (适配 PyTorch) ====================

class PerformanceMonitorTorch:
    def __init__(self):
        self.timings = defaultdict(list)
    
    def record(self, name, elapsed_ms):
        self.timings[name].append(elapsed_ms)
        
    def print_summary(self):
        print("\n" + "="*60)
        print("PyTorch NPU 流水线性能统计")
        print("="*60)
        total_avg = 0
        for name, times in self.timings.items():
            if name == 'Total': continue
            avg = np.mean(times)
            total_avg += avg
            print(f"{name:<20}: {avg:>8.3f} ms")
        print("-" * 60)
        # 使用记录的总时间，而不是累加值，因为可能存在重叠或同步开销
        real_total = np.mean(self.timings['Total'])
        print(f"{'Total (Measured)':<20}: {real_total:>8.3f} ms")
        print(f"{'FPS':<20}: {1000/real_total:>8.2f}")
        print("="*60)

# ==================== 4. 主流程类 ====================

class OFDMTransmitterTorch:
    def __init__(self, h_path, ifft_path):
        self.monitor = PerformanceMonitorTorch()
        
        # 初始化 LDPC
        self.ldpc = LDPCEncoderNPU(h_matrix_path=h_path, device=DEVICE)
        self.ldpc.load_h_matrix()
        
        # 初始化 ACL IFFT (注意：ACL 仍然需要 Host 内存，这是目前无法避免的断点)
        self.ifft = IFFT256Processor(model_path=ifft_path, device_id=0)
        self.ifft.initialize()
        
        # 预计算一些常量 Tensor 以节省时间
        self.padding_zeros = torch.zeros(576, device=DEVICE, dtype=torch.int16)

    def run_frame(self):
        # 必须同步以准确测时
        torch.npu.synchronize()
        t_start_frame = time.time()

        # --- 1. Source Gen (NPU) ---
        t0 = time.time()
        # 直接在 NPU 上生成随机数
        source_bits = torch.randint(0, 2, (12, 256, 252), device=DEVICE, dtype=torch.int8)
        torch.npu.synchronize()
        self.monitor.record('1_SourceGen', (time.time()-t0)*1000)

        # --- 2. LDPC Encode (NPU) ---
        t0 = time.time()
        # 输入 NPU Tensor -> 输出 NPU Tensor
        encoded_data = self.ldpc.encode_tensor(source_bits)
        torch.npu.synchronize()
        self.monitor.record('2_LDPC', (time.time()-t0)*1000)

        # --- 3. Padding (NPU) ---
        t0 = time.time()
        # Flatten
        flat_data = encoded_data.view(-1)
        # Pad (concatenate)
        padded_data = torch.cat([flat_data, self.padding_zeros])
        torch.npu.synchronize()
        self.monitor.record('3_Padding', (time.time()-t0)*1000)

        # --- 4. QAM64 (NPU) ---
        t0 = time.time()
        qam_r, qam_i = TorchAlgo.qam64_modulate(padded_data)
        torch.npu.synchronize()
        self.monitor.record('4_QAM', (time.time()-t0)*1000)

        # --- 5. Pilot Insert (NPU) ---
        t0 = time.time()
        ofdm_r, ofdm_i = TorchAlgo.insert_pilots(qam_r, qam_i)
        torch.npu.synchronize()
        self.monitor.record('5_Pilot', (time.time()-t0)*1000)

        # --- 6. IFFT (ACL - 需要 D2H) ---
        t0 = time.time()
        
        # [关键瓶颈]
        # ACL 接口只接受 CPU numpy array。
        # 我们必须在这里把 NPU 上的 ofdm_r/i 拉回 CPU。
        # 这是整个流程中唯一一次显式的大数据搬运。
        
        # 尽量使用非阻塞传输 (虽然这里为了逻辑简单用了同步)
        cpu_r = ofdm_r.cpu().numpy()
        cpu_i = ofdm_i.cpu().numpy()
        
        # 调用 ACL
        time_signal = self.ifft.process((cpu_r, cpu_i))
        
        # 如果需要，time_signal 是 CPU 上的结果
        self.monitor.record('6_IFFT_ACL', (time.time()-t0)*1000)

        torch.npu.synchronize()
        self.monitor.record('Total', (time.time()-t_start_frame)*1000)

    def cleanup(self):
        self.ifft.finalize()

# ==================== 5. 运行入口 ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_frames', type=int, default=100)
    args = parser.parse_args()

    # 路径检查 (请修改为你实际的路径)
    h_path = "./input/x2_gm.bin"
    ifft_path = "idft256_mat_1192.om"

    if not os.path.exists(h_path) or not os.path.exists(ifft_path):
        print("错误：找不到权重文件或OM模型")
        return

    print("初始化全 PyTorch 流水线...")
    tx = OFDMTransmitterTorch(h_path, ifft_path)

    print("预热 (Warmup)...")
    for _ in range(10):
        tx.run_frame()

    print(f"开始测试 {args.num_frames} 帧...")
    try:
        for i in range(args.num_frames):
            tx.run_frame()
            if (i+1) % 20 == 0:
                print(f"Frame {i+1}/{args.num_frames}")
    finally:
        tx.monitor.print_summary()
        tx.cleanup()

if __name__ == "__main__":
    main()