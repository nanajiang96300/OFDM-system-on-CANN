import numpy as np
import torch
import torch_npu
import acl
import os
import sys
import time
import uhd
import ctypes

# 引用算子模块
sys.path.append(os.getcwd())
try:
    from pybind import ldpc_encode_custom
    from pybind import qam64_mod_custom
except ImportError:
    pass

# ==================== 全局配置 ====================
M, K, N = 256, 256, 512
NUM_CHUNKS = 12
BATCH_SIZE = 1192
N_FFT = 256
BATCH_SIZE_LDPC = 3072
LDPC_N = 512
LDPC_INPUT_TOTAL   = NUM_CHUNKS * M * K 
LDPC_OUTPUT_TOTAL  = NUM_CHUNKS * M * N 
OFDM_CAPACITY_BITS = 1573440 
NUM_DATA_CARRIERS  = 220
PADDING_LEN        = OFDM_CAPACITY_BITS - LDPC_OUTPUT_TOTAL

FILE_INPUT  = "./input/x1_gm.bin"
FILE_MATRIX = "./input/matrix_G_1227.bin"

# USRP 配置
USRP_ADDR = "addr=192.168.10.2"

# TX_GAIN   = 0
TX_GAIN   = 31.5
TX_FREQ   = 2.45e9
TX_RATE   = 10e6
WARMUP_ZEROS_LEN = 5000  # 头部全零预热长度

# ==================== ACL 处理器 ====================
class FFTProcessor:
    def __init__(self, model_path, batch_size=1192):
        self.model_path = model_path
        self.batch_size = batch_size
        self.model_id = None
        self.io_res = None
        self.ACL_MEM_MALLOC_NORMAL_ONLY = 0
        self.ACL_MEMCPY_HOST_TO_DEVICE = 0
        self.ACL_MEMCPY_DEVICE_TO_HOST = 1
        self._init_resource()

    def _check_ret(self, msg, ret):
        if ret != 0: raise RuntimeError(f"{msg} failed ret={ret}")

    def _init_resource(self):
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        self._check_ret("load_model", ret)
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        self._check_ret("get_desc", ret)

        input_shape = (self.batch_size, 2, 256)
        input_size = int(np.prod(input_shape) * 4) 
        input_dev, ret = acl.rt.malloc(input_size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
        input_buf = acl.create_data_buffer(input_dev, input_size)
        input_ds = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(input_ds, input_buf)

        output_ds = acl.mdl.create_dataset()
        out_num = acl.mdl.get_num_outputs(self.model_desc)
        out_devs, out_sizes = [], []
        for i in range(out_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            dev, _ = acl.rt.malloc(size, self.ACL_MEM_MALLOC_NORMAL_ONLY)
            buf = acl.create_data_buffer(dev, size)
            acl.mdl.add_dataset_buffer(output_ds, buf)
            out_devs.append(dev); out_sizes.append(size)

        self.io_res = {
            "input_dev": input_dev, "input_size": input_size, 
            "input_ds": input_ds, "output_ds": output_ds,
            "out_dev": out_devs, "out_sizes": out_sizes,
            "input_shape": input_shape
        }

    def forward(self, host_x):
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

# ==================== 映射处理类 ====================
class OFDMFrameMapper:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        # 配置与验证版/MATLAB 一致
        pilot_offsets = [-120, -104, -88, -72, -56, -40, -24, -8, 8, 24, 40, 56, 72, 88, 104, 120]
        self.pilot_indices = np.array([128 + x for x in pilot_offsets], dtype=np.int32)
        guard_indices = set(range(0, 8)) | set(range(126, 131)) | set(range(249, 256))
        excluded = set(self.pilot_indices) | guard_indices
        self.data_indices_single = np.array([i for i in range(N_FFT) if i not in excluded], dtype=np.int32)
        
        self.frame_buffer = np.zeros((batch_size, N_FFT), dtype=np.complex64)
        pilot_values = np.tile([-1, 1], 8).astype(np.complex64)
        self.frame_buffer[:, self.pilot_indices] = pilot_values
        
        row_offsets = np.arange(batch_size)[:, None] * N_FFT
        self.flat_data_indices = (row_offsets + self.data_indices_single).ravel()

    def map_to_frame(self, real, imag):
        data_syms = ((real + 1j * imag)).astype(np.complex64)
        self.frame_buffer.ravel()[self.flat_data_indices] = data_syms.ravel()
        return self.frame_buffer

# ==================== 辅助函数：ZC序列与加载 ====================
def zc_sequence(u, seq_len):
    n = np.arange(seq_len)
    return np.exp(-1j * np.pi * u * n * (n + 1) / seq_len)

def load_and_tile_data(path, single_size, target_size, dtype_hint=np.int8):
    if not os.path.exists(path): return None
    data = np.fromfile(path, dtype=dtype_hint)
    if data.size == single_size: data = np.tile(data, NUM_CHUNKS)
    return data[:target_size]

# ==================== 系统类：整合 TX 流程 ====================
class TXSystem:
    def __init__(self):
        self.acl_init = False
        self.ifft_op = None
        self.mapper = None
        self.warmup_done = False
        self.debug_dump_done = False # [新增] 防止重复保存文件
        
        # 预加载静态资源 (SyncWords)
        self._init_sync_words()
        
        # 加载输入数据
        self.x1_bits = load_and_tile_data(FILE_INPUT, M*K, LDPC_INPUT_TOTAL)
        self.h_matrix = np.fromfile(FILE_MATRIX, dtype=np.int8)
        
        # 预分配 Tensor 内存以减少开销
        self.in_tensor = None
        self.h_tensor = None
        self.padding_np = np.zeros(PADDING_LEN, dtype=np.int8)
        self.warmup_zeros = np.zeros(WARMUP_ZEROS_LEN, dtype=np.complex64)

    def _init_sync_words(self):
        # 生成 Sync Words
        n_cp = 16
        pilot_seq_ts1 = zc_sequence(17, N_FFT // 2)
        sw1_freq = np.zeros(N_FFT, dtype=complex)
        sw1_freq[::2] = np.sqrt(2) * pilot_seq_ts1
        pre1 = np.fft.ifft(sw1_freq) * np.sqrt(N_FFT)
        self.syncword1 = np.concatenate([pre1[-n_cp:], pre1])

        sw2_freq = zc_sequence(23, N_FFT)
        pre2 = np.fft.ifft(sw2_freq) * np.sqrt(N_FFT)
        self.syncword2 = np.concatenate([pre2[-n_cp:], pre2])

        sw3_freq = zc_sequence(19, N_FFT)
        pre3 = np.fft.ifft(sw3_freq) * np.sqrt(N_FFT)
        self.syncword3 = np.concatenate([pre3[-n_cp:], pre3])
        
        self.silence_seq = np.zeros(10, dtype=np.complex64)

    def init_hardware(self):
        acl.init()
        torch.npu.set_device(0)
        self.acl_init = True
        try:
            print("[Init] Loading IFFT Model...")
            self.ifft_op = FFTProcessor("model/idft256_mat_1192.om")
            self.mapper = OFDMFrameMapper()
            
            # 预热 tensor
            self.in_tensor = torch.from_numpy(self.x1_bits.reshape(NUM_CHUNKS*M, K)).to("npu:0").contiguous()
            self.h_tensor = torch.from_numpy(self.h_matrix.reshape(K, N)).to("npu:0").contiguous()
            
        except Exception as e:
            print(f"❌ Hardware Init Failed: {e}")
            sys.exit(1)

    def process_one_frame(self):
        t0 = time.perf_counter()
        
        # [修改]：确保最后 4 列清零
        temp_data = self.x1_bits.copy().reshape(-1, 256)
        temp_data[:, 252:] = 0
        self.in_tensor = torch.from_numpy(temp_data).to("npu:0").contiguous()

        # 1. LDPC Encode
        enc_tensor = ldpc_encode_custom.run_ldpc_encode(self.in_tensor, self.h_tensor)
        
        # 2. Padding & QAM
        enc_bits_cpu = enc_tensor.cpu().numpy().astype(np.int8) # Shape: (3072, 512)
        
        # =========================================================
        # 【新增】矩阵交织 (Matrix Interleaver)
        # 原理：把 (3072行, 512列) 的矩阵转置为 (512行, 3072列)
        # 效果：信道上的突发干扰会被打散到不同的帧里
        # =========================================================
        # 1. 确保形状是 (Batch, N)
        enc_bits_reshaped = enc_bits_cpu.reshape(BATCH_SIZE_LDPC, LDPC_N) # 确保维度是 (3072, 512)
        
        # 2. 转置 (Transpose) -> 这就是交织！
        # 这里的 .T 之后，再 flatten，就是按列读出，实现了数据的打散
        interleaved_bits = enc_bits_reshaped.T.flatten()
        
        # =========================================================
        # [新增] 保存 LDPC 编码后的数据 (仅保存一次)
        # =========================================================
        if not self.debug_dump_done:
            save_path = "./output/tx_ldpc_encoded_bits_wireless.bin" # 改个名区分一下
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # 注意：我们要存交织前的数据作为“标准答案”来算 BER，还是存交织后的？
            # 建议：存【交织前】的原始数据作为 Ground Truth (rx端需自己解交织后再对比)
            enc_bits_cpu.tofile(save_path) 
            print(f"\n[Debug] 💾 LDPC Original bits (Ground Truth) saved.")
            self.debug_dump_done = True
        
        # 3. Padding & QAM
        # [修改] 注意这里用的是 interleaved_bits (交织后的数据) 送入 QAM
        qam_in_bits_np = np.concatenate([interleaved_bits, self.padding_np]).astype(np.uint8)
        qam_in_npu = torch.from_numpy(qam_in_bits_np).to("npu:0").contiguous()
        qam_real_npu, qam_imag_npu = qam64_mod_custom.run_qam_mod(qam_in_npu)
        torch.npu.synchronize() # 确保 NPU 算子完成
        
        # 3. Mapping
        qam_real_cpu = qam_real_npu.cpu().float().numpy()
        qam_imag_cpu = qam_imag_npu.cpu().float().numpy()
        tx_freq_frame = self.mapper.map_to_frame(qam_real_cpu, qam_imag_cpu)
        
        # 4. IFFT
        ifft_in_np = np.stack([tx_freq_frame.real, tx_freq_frame.imag], axis=1).astype(np.float32)
        time_domain_raw = self.ifft_op.forward(ifft_in_np)
        
        # 5. IFFT Gain Compensation (16.0) & Reshape
        tx_time_frame = (time_domain_raw[:, 0, :] + 1j * time_domain_raw[:, 1, :]) * 16.0
        
        # 6. Frame Assembly (CP added here)
        # 添加 CP (Copy last 16 to front)
        n_cp = 16
        cp = tx_time_frame[:, -n_cp:]
        tx_with_cp = np.concatenate([cp, tx_time_frame], axis=1) # (1192, 272)
        x_time_cp = tx_with_cp.T # (272, 1192)
        
        # 组装 4 个 Chunks
        n_chunk_sym = 298
        data_c1 = x_time_cp[:, 0*n_chunk_sym : 1*n_chunk_sym].flatten(order='F')
        data_c2 = x_time_cp[:, 1*n_chunk_sym : 2*n_chunk_sym].flatten(order='F')
        data_c3 = x_time_cp[:, 2*n_chunk_sym : 3*n_chunk_sym].flatten(order='F')
        data_c4 = x_time_cp[:, 3*n_chunk_sym : 4*n_chunk_sym].flatten(order='F')
        
        full_signal = np.concatenate([
            self.silence_seq, 
            self.syncword1, self.syncword2, data_c1,
            self.syncword1, self.syncword3, data_c2,
            self.syncword1, self.syncword3, data_c3,
            self.syncword1, self.syncword3, data_c4,
            self.silence_seq
        ])
        
        # 添加 USRP 暖机全零
        final_tx_data = np.concatenate([self.warmup_zeros, full_signal]).astype(np.complex64)
        
        # 归一化 (保持 /4.0)
        final_tx_data = final_tx_data / 4.0
        
        t_total = (time.perf_counter() - t0) * 1000
        return final_tx_data, t_total

    def warmup(self, count=20):
        print(f"\n[System] Warming up NPU ({count} iterations)...")
        for i in range(count):
            _, t = self.process_one_frame()
            if (i+1) % 5 == 0:
                print(f"  -> Warmup {i+1}/{count}: {t:.2f} ms")
        print("[System] Warmup Complete.\n")

    def release(self):
        if self.ifft_op: self.ifft_op.release()
        # acl.finalize()

# ==================== 主程序 ====================
def main():
    tx_sys = TXSystem()
    tx_sys.init_hardware()
    
    # 1. 预热算子
    # 注意：这里调用 process_one_frame 会触发第一次文件保存
    tx_sys.warmup(20)
    
    print("[USRP] Initializing...")
    try:
        usrp = uhd.usrp.MultiUSRP(USRP_ADDR)
        usrp.set_tx_gain(TX_GAIN) 
        usrp.set_tx_antenna("TX/RX")
        usrp.set_tx_freq(TX_FREQ)
        usrp.set_tx_rate(TX_RATE)
        
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        streamer = usrp.get_tx_stream(st_args)
        md = uhd.types.TXMetadata()
        
        print("\n🚀 [System] Starting Real-time Transmission (1 frame/sec)...")
        send_count = 0
        
        while True:
            # --- 生成数据帧 ---
            tx_data, t_proc = tx_sys.process_one_frame()
            send_count += 1
            
            # --- 发送 ---
            md.start_of_burst = True
            md.end_of_burst = True
            
            # 记录发送时间
            t_send_start = time.time()
            num_sent = streamer.send(tx_data, md)
            
            print(f"Frame {send_count:<4} | Proc Time: {t_proc:.2f} ms | Sent Samples: {num_sent} / {len(tx_data)}")
            
            # 等待一秒 (减去处理消耗的时间，保持精确间隔，或者简单 sleep)
            time.sleep(1.0) 
            
    except Exception as e:
        print(f"\n❌ Runtime Error: {e}")
    except KeyboardInterrupt:
        print("\n[System] Stopping...")
    finally:
        tx_sys.release()

if __name__ == "__main__":
    main()