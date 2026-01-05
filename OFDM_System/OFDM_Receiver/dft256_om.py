import numpy as np
import acl
import time
import ctypes

class FFTProcessor:
    def __init__(self, model_path, batch_size=1192):
        self.model_path = model_path
        self.batch_size = batch_size
        self.model_id = None
        self.model_desc = None
        self.io_res = None
        self.ACL_MEM_MALLOC_NORMAL_ONLY = 0
        self.ACL_MEMCPY_HOST_TO_DEVICE = 0
        self.ACL_MEMCPY_DEVICE_TO_HOST = 1
        
        self._init_resource()

    def _check_ret(self, msg, ret):
        if ret != 0:
            raise RuntimeError(f"{msg} failed ret={ret}")

    def _init_resource(self):
        # 1. 加载模型
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        self._check_ret("load_model", ret)
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        self._check_ret("get_desc", ret)

        # 2. 创建 IO 资源 (预分配 [1192, 2, 256])
        input_shape = (self.batch_size, 2, 256)
        input_size = int(np.prod(input_shape) * 4) 
        
        input_dev, ret = acl.rt.malloc(input_size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
        input_buf = acl.create_data_buffer(input_dev, input_size)
        input_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(input_ds, input_buf)

        output_ds = acl.mdl.create_dataset()
        out_num = acl.mdl.get_num_outputs(self.model_desc)
        out_devs, out_sizes, out_bufs = [], [], []
        
        for i in range(out_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            dev, _ = acl.rt.malloc(size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
            buf = acl.create_data_buffer(dev, size)
            acl.mdl.add_dataset_buffer(output_ds, buf)
            out_devs.append(dev); out_sizes.append(size); out_bufs.append(buf)

        self.io_res = {
            "input_dev": input_dev, "input_size": input_size, "input_ds": input_ds,
            "out_dev": out_devs, "out_sizes": out_sizes, "output_ds": output_ds,
            "input_shape": input_shape
        }

    def forward(self, host_x):
        """
        host_x: numpy array, 维度 [1192, 2, 256]
        """
        input_ptr = acl.util.bytes_to_ptr(host_x.tobytes())
        acl.rt.memcpy(self.io_res["input_dev"], self.io_res["input_size"], 
                      input_ptr, self.io_res["input_size"], self.ACL_MEMCPY_HOST_TO_DEVICE)

        ret = acl.mdl.execute(self.model_id, self.io_res["input_ds"], self.io_res["output_ds"])
        self._check_ret("execute", ret)

        out_size = self.io_res["out_sizes"][0]
        host_out_buf = ctypes.create_string_buffer(out_size)
        host_out_ptr = ctypes.addressof(host_out_buf)
        acl.rt.memcpy(host_out_ptr, out_size, self.io_res["out_dev"][0], 
                      out_size, self.ACL_MEMCPY_DEVICE_TO_HOST)
        
        out_data = np.frombuffer(acl.util.ptr_to_bytes(host_out_ptr, out_size), dtype=np.float32)
        return out_data.reshape(self.io_res["input_shape"])

    def release(self):
        acl.rt.free(self.io_res["input_dev"])
        for dev in self.io_res["out_dev"]: acl.rt.free(dev)
        acl.mdl.unload(self.model_id)

# ==========================================
# FFT 模块验证测试代码
# ==========================================
def test_fft_module():
    print("开始验证 FFT 模块...")
    
    # 1. 环境初始化
    acl.init()
    acl.rt.set_device(0)
    ctx, _ = acl.rt.create_context(0)

    try:
        # 2. 实例化算子
        fft_op = FFTProcessor("model/dft256_mat_1192.om")

        # 3. 构造测试数据
        # 生成随机复数数据 [batch, 256]
        batch = 1192
        n_fft = 256
        test_data_complex = (np.random.randn(batch, n_fft) + 
                             1j * np.random.randn(batch, n_fft)).astype(np.complex64)

        # 转换为 NPU 输入格式 [batch, 2, 256] (0:实部, 1:虚部)
        npu_input = np.stack([test_data_complex.real, test_data_complex.imag], axis=1).astype(np.float32)

        # 4. NPU 推理
        npu_output_raw = fft_op.forward(npu_input)
        
        # 5. 转换 NPU 输出回复数格式以便对比
        npu_res_complex = npu_output_raw[:, 0, :] + 1j * npu_output_raw[:, 1, :]

        # 6. CPU 标杆计算 (使用 NumPy)
        cpu_res_complex = np.fft.fft(test_data_complex, axis=-1)

        # 7. 精度验证
        # 计算平均绝对误差 (MAE)
        mae = np.mean(np.abs(npu_res_complex - cpu_res_complex))
        # 检查是否在容差范围内 (FP32 一般取 1e-4 或 1e-5)
        is_correct = np.allclose(npu_res_complex, cpu_res_complex, atol=1e-2)

        print("-" * 30)
        print(f"验证结果: {'通过 (PASSED)' if is_correct else '失败 (FAILED)'}")
        print(f"最大偏差: {np.max(np.abs(npu_res_complex - cpu_res_complex)):.2e}")
        print(f"平均误差 (MAE): {mae:.2e}")
        print("-" * 30)

    finally:
        fft_op.release()
        acl.rt.destroy_context(ctx)
        acl.rt.reset_device(0)
        acl.finalize()

if __name__ == "__main__":
    test_fft_module()