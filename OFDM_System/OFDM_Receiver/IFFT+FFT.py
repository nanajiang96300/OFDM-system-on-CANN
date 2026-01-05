import numpy as np
import acl
import os
import sys
import ctypes
import time

# ==================== ACL 算子封装 ====================
class FFTProcessor:
    def __init__(self, model_path, batch_size=1192, name="FFT"):
        self.name = name
        self.batch_size = batch_size
        print(f"[{self.name}] Loading model: {model_path}")
        
        # ACL 初始化资源
        self.model_id, ret = acl.mdl.load_from_file(model_path)
        if ret != 0: raise RuntimeError(f"Load model failed: {ret}")
        self.model_desc = acl.mdl.create_desc()
        acl.mdl.get_desc(self.model_desc, self.model_id)
        
        # 申请内存 [Batch, 2, 256] float32
        self.size = batch_size * 2 * 256 * 4 
        self.dev_in, ret1 = acl.rt.malloc(self.size, 0)
        self.dev_out, ret2 = acl.rt.malloc(self.size, 0)
        if ret1 != 0 or ret2 != 0: raise RuntimeError("Malloc failed")
        
        # 创建 Dataset
        self.ds_in = acl.mdl.create_dataset()
        self.ds_out = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(self.ds_in, acl.create_data_buffer(self.dev_in, self.size))
        acl.mdl.add_dataset_buffer(self.ds_out, acl.create_data_buffer(self.dev_out, self.size))

    def forward(self, x_complex):
        """
        输入: numpy complex64 [Batch, 256]
        输出: numpy complex64 [Batch, 256]
        内部: 自动转 float32 [Batch, 2, 256] 进 NPU
        """
        # 1. 预处理：Complex64 -> Float32 Planar [Batch, 2, 256]
        x_planar = np.stack([x_complex.real, x_complex.imag], axis=1).astype(np.float32)
        
        # 2. 搬运 Host -> Device
        ptr_in = acl.util.bytes_to_ptr(x_planar.tobytes())
        acl.rt.memcpy(self.dev_in, self.size, ptr_in, self.size, 1) # 1: Host->Device
        
        # 3. 推理
        start = time.time()
        ret = acl.mdl.execute(self.model_id, self.ds_in, self.ds_out)
        if ret != 0: raise RuntimeError(f"Execute failed: {ret}")
        # print(f"[{self.name}] Exec time: {(time.time()-start)*1000:.3f} ms")
        
        # 4. 搬运 Device -> Host
        host_buffer = ctypes.create_string_buffer(self.size)
        ptr_out = ctypes.addressof(host_buffer)
        acl.rt.memcpy(ptr_out, self.size, self.dev_out, self.size, 2) # 2: Device->Host
        
        # 5. 后处理：Float32 Planar -> Complex64
        out_planar = np.frombuffer(host_buffer, dtype=np.float32).reshape(self.batch_size, 2, 256)
        out_complex = out_planar[:, 0, :] + 1j * out_planar[:, 1, :]
        return out_complex

    def release(self):
        acl.rt.free(self.dev_in)
        acl.rt.free(self.dev_out)
        acl.mdl.unload(self.model_id)

# ==================== 统计辅助函数 ====================
def print_stats(step_name, data):
    # data: complex array
    mag = np.abs(data)
    mean_val = np.mean(mag)
    max_val = np.max(mag)
    energy = np.sum(mag**2)
    print(f"{step_name:<20} | Mean: {mean_val:.4f} | Max: {max_val:.4f} | Energy: {energy:.2e}")
    return mean_val

def check_peak_position(name, data, expected_idx):
    # 检查峰值是否在预期位置（用于判断是否需要 fftshift）
    peak_idx = np.argmax(np.abs(data[0])) # 只看第0个batch
    is_match = (peak_idx == expected_idx)
    status = "✅" if is_match else f"❌ (Found at {peak_idx})"
    print(f"{name:<20} | Expected Peak: {expected_idx:3d} | Actual: {peak_idx:3d} {status}")

# ==================== 主测试逻辑 ====================
def run_isolation_test():
    acl.init()
    acl.rt.set_device(0)
    print("="*80)
    print("🧪 FFT/IFFT Isolation Diagnostic")
    print("="*80)

    try:
        ifft_op = FFTProcessor("model/idft256_mat_1192.om", name="NPU_IFFT")
        fft_op = FFTProcessor("model/dft256_mat_1192.om", name="NPU_FFT")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    BATCH = 1192
    N = 256

    # ------------------------------------------------------
    # Test Case 1: 能量守恒测试 (使用随机信号)
    # ------------------------------------------------------
    print(f"\n[Test 1] Random Signal Loopback (Scaling Check)")
    
    # 生成标准化随机信号 (Mean ~= 1.0)
    x_freq_in = (np.random.randn(BATCH, N) + 1j * np.random.randn(BATCH, N)).astype(np.complex64)
    x_freq_in /= np.std(x_freq_in) 
    
    print_stats("1. Input (Freq)", x_freq_in)
    
    # ---> NPU 流程
    t_npu = ifft_op.forward(x_freq_in)
    print_stats("2. NPU IFFT Out", t_npu)
    
    f_npu = fft_op.forward(t_npu)
    print_stats("3. NPU FFT Out", f_npu)
    
    # ---> CPU 流程 (NumPy 标准)
    # numpy.fft.ifft 包含 1/N 缩放
    t_cpu = np.fft.ifft(x_freq_in) 
    # numpy.fft.fft 不包含缩放
    f_cpu = np.fft.fft(t_cpu)      
    
    print_stats("Ref. CPU IFFT Out", t_cpu)
    print_stats("Ref. CPU FFT Out", f_cpu)

    # 结果分析
    print("\n--- Scaling Analysis ---")
    ratio_ifft = np.mean(np.abs(t_npu)) / np.mean(np.abs(t_cpu))
    ratio_loop = np.mean(np.abs(f_npu)) / np.mean(np.abs(x_freq_in))
    print(f"NPU IFFT vs CPU IFFT Ratio: {ratio_ifft:.4f} (Expected ~1.0 or 256.0)")
    print(f"NPU Loopback Gain (Out/In): {ratio_loop:.4f}")
    
    if 0.9 < ratio_loop < 1.1:
        print("💡 Conclusion: NPU Operators match Unit Gain (No scaling needed).")
    elif 250 < ratio_loop < 260:
        print("💡 Conclusion: Output is scaled by N (256). You usually need to divide by N somewhere.")
    elif ratio_loop < 0.1:
        print("💡 Conclusion: Significant Loss. Check data types or zeros.")

    # ------------------------------------------------------
    # Test Case 2: 位置/移位测试 (Impulse Check)
    # ------------------------------------------------------
    print(f"\n[Test 2] Impulse Signal (Shift/Ordering Check)")
    # 在 Index 1 (非 DC, 非边缘) 放置一个 1.0，其他全 0
    # 如果系统没有 Shift 问题，IFFT -> FFT 后，Index 1 应该还是 1.0
    x_impulse = np.zeros((BATCH, N), dtype=np.complex64)
    target_idx = 1
    x_impulse[:, target_idx] = 100.0 + 0j # 大一点方便看
    
    # NPU Flow
    t_imp = ifft_op.forward(x_impulse)
    f_imp = fft_op.forward(t_imp)
    
    check_peak_position("NPU Loopback", f_imp, target_idx)
    
    # 验证具体数值
    in_val = x_impulse[0, target_idx]
    out_val = f_imp[0, target_idx]
    print(f"Input Val at idx {target_idx}: {in_val:.4f}")
    print(f"Output Val at idx {target_idx}: {out_val:.4f}")
    
    # ------------------------------------------------------
    # Test Case 3: 视觉中心测试 (Visual Center vs Hardware DC)
    # ------------------------------------------------------
    print(f"\n[Test 3] Visual Center (DC=128) Handling")
    # 如果你的系统假设 128 是直流分量，但直接送入 NPU IFFT
    # NPU 会把 128 当作高频分量 (Nyquist频率)。
    # 经过 FFT 后，它应该回到 128。
    x_dc_vis = np.zeros((BATCH, N), dtype=np.complex64)
    x_dc_vis[:, 128] = 100.0 + 0j
    
    f_vis_out = fft_op.forward(ifft_op.forward(x_dc_vis))
    check_peak_position("Visual DC Loopback", f_vis_out, 128)
    
    print("\n" + "="*80)
    ifft_op.release()
    fft_op.release()
    acl.finalize()

if __name__ == "__main__":
    run_isolation_test()