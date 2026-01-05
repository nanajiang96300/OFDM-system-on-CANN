import torch
import torch_npu
import numpy as np
import os
import time
from torch_npu.testing.testcase import TestCase, run_tests

# 禁用私有格式，确保内存排布可预测
torch.npu.config.allow_internal_format = False

class TestLSMatmulWorkspace(TestCase):
    def build_physical_matrix_b(self):
        """构造 7-118-7-118-6 架构的插值矩阵 [32, 512]"""
        pilot_indices = 128 + np.array([-117, -103, -89, -75, -57, -39, -25, -11, 
                                       11, 25, 39, 57, 75, 89, 103, 117])
        # 模拟 LS 系数和插值权重
        W = np.zeros((256, 16), dtype=np.complex64)
        for k in range(256):
            if k < 7 or 250 <= k or (125 <= k < 132): continue # 保护带和DC
            idx = np.searchsorted(pilot_indices, k)
            if idx == 0: W[k, 0] = 1.0
            elif idx == 16: W[k, 15] = 1.0
            else:
                p_l, p_r = pilot_indices[idx-1], pilot_indices[idx]
                a = (k - p_l) / (p_r - p_l)
                W[k, idx-1], W[k, idx] = 1.0 - a, a
        
        # 转换为实数块 [[R, -I], [I, R]]
        M_c = W.T # [16, 256]
        R, I = np.real(M_c), np.imag(M_c)
        res = np.zeros((32, 512), dtype=np.float32)
        res[0:16, 0:256], res[0:16, 256:512] = R, -I
        res[16:32, 0:256], res[16:32, 256:512] = I, R
        return res.astype(np.float16)

    def test_matmul_ls_with_protection(self):
        M, K, N = 1192, 32, 512
        device = 'npu:0'
        
        print(f"--- 1. 初始化物理架构数据 ---")
        a_np = np.random.uniform(-1, 1, (M, K)).astype(np.float16)
        b_np = self.build_physical_matrix_b()
        
        # 显式使用连续内存
        a = torch.from_numpy(a_np).to(device).contiguous()
        b = torch.from_numpy(b_np).to(device).contiguous()
        
        # --- 2. Workspace 分配保护 ---
        # 310B Matmul 库通常需要 128KB - 256KB 的 Workspace
        # 建议根据 Tiling 传回的实际 workspaceSize 分配
        workspace_size = 256 * 1024 # 预分配 256KB 
        workspace = torch.zeros(workspace_size, dtype=torch.uint8, device=device)
        
        # 初始化输出为特定值，用于检测 NPU 是否真正写入
        output = torch.full((M, N), -999.0, dtype=torch.float32, device=device)

        print(f"--- 2. 运行算子 ---")
        try:
            import matmul_LS_custom
            # 假设你的 pybind 接口支持接收 workspace 参数
            matmul_LS_custom.run_matmul_LS_custom(a, b, output, workspace)
        except Exception as e:
            print(f"❌ 运行失败: {e}")
            return

        torch.npu.synchronize()

        # --- 3. 结果分析 ---
        out_cpu = output.cpu()
        print(f"\n📊 输出特征检查:")
        print(f"   NaN 数量: {torch.isnan(out_cpu).sum().item()}")
        print(f"   Max 值:   {out_cpu.max().item():.4f}")
        print(f"   初始值残留检出: {(out_cpu == -999.0).sum().item()} (若不为0则说明部分区域未计算)")

        # 采样有效载荷区 (子载波 11-20)
        print(f"   有效区采样 [Batch 0, Sub 11-15]: {out_cpu[0, 11:16].tolist()}")

        # 精度比对
        golden = torch.matmul(a.cpu().float(), b.cpu().float())
        max_diff = torch.max(torch.abs(out_cpu - golden)).item()
        print(f"   与 Golden 最大偏差: {max_diff:.6e}")

if __name__ == "__main__":
    run_tests()