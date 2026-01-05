import numpy as np
import os

def get_pilot_info():
    """
    基于 7-118-7-118-6 架构定义导频绝对索引和 QPSK 样值
    """
    DC_INDEX = 128
    # 1. 硬件定义的导频相对位置 (从图片提取)
    offsets = np.array([-117, -103, -89, -75, -57, -39, -25, -11, 
                        11, 25, 39, 57, 75, 89, 103, 117])
    pilot_indices = DC_INDEX + offsets
    
    # 2. 提供的 QPSK 导频数值 (Real, Imag)
    pilot_values_raw = [
        (0.7071, 0.7071), (0.7071, -0.7071), (-0.7071, 0.7071), (-0.7071, -0.7071),
        (0.7071, 0.7071), (-0.7071, -0.7071), (0.7071, -0.7071), (-0.7071, 0.7071),
        (-0.7071, -0.7071), (0.7071, 0.7071), (-0.7071, 0.7071), (0.7071, -0.7071),
        (0.7071, 0.7071), (-0.7071, 0.7071), (0.7071, -0.7071), (-0.7071, -0.7071)
    ]
    pilot_values = np.array([complex(r, i) for r, i in pilot_values_raw], dtype=np.complex64)
    
    return pilot_indices, pilot_values

def build_compact_matrix_m():
    """
    构建紧凑矩阵 M = D * W_transpose (复数域 16x256)
    """
    N_SUBCARRIERS = 256
    N_PILOTS = 16
    pilot_indices, pilot_values = get_pilot_info()
    
    # 1. LS 估计系数 D (1/Xp)
    inv_pilots = 1.0 / pilot_values
    
    # 2. 构建线性插值矩阵 W (256x16)
    # 结构: H[k] = (1-a)*Hp[i] + a*Hp[i+1]
    W = np.zeros((N_SUBCARRIERS, N_PILOTS), dtype=np.complex64)
    
    # 架构区域定义 (用于边界处理)
    G1, DATA1, DC, DATA2, G2 = (range(0,7), range(7,125), range(125,132), range(132,250), range(250,256))

    for k in range(N_SUBCARRIERS):
        if k in G1 or k in G2 or k in DC:
            continue # 保护带和DC不插值
            
        # 寻找相邻导频
        right_idx = np.searchsorted(pilot_indices, k)
        
        if right_idx == 0: # 第一个导频左侧，外推
            W[k, 0] = 1.0
        elif right_idx == N_PILOTS: # 最后一个导频右侧，外推
            W[k, N_PILOTS-1] = 1.0
        else:
            left_idx = right_idx - 1
            pos_l, pos_r = pilot_indices[left_idx], pilot_indices[right_idx]
            a = (k - pos_l) / (pos_r - pos_l) # 插值权重
            W[k, left_idx] = 1.0 - a
            W[k, right_idx] = a

    # 3. 组合 M = D * W_transpose (注意: 算子执行 Y * M, 所以 M 是 16x256)
    # M[i, k] = (1/Xp[i]) * W[k, i]
    M_complex = np.zeros((N_PILOTS, N_SUBCARRIERS), dtype=np.complex64)
    for i in range(N_PILOTS):
        M_complex[i, :] = inv_pilots[i] * W[:, i]
        
    return M_complex

def complex_to_real_block(M_complex):
    """
    将复数矩阵 [16, 256] 转换为实数块矩阵 [32, 512]
    格式遵循用户定义的: [[R, -I], [I, R]]
    """
    M, N = M_complex.shape
    R = np.real(M_complex)
    I = np.imag(M_complex)
    
    res = np.zeros((2*M, 2*N), dtype=np.float32)
    res[0:M, 0:N] = R
    res[0:M, N:2*N] = -I
    res[M:2*M, 0:N] = I
    res[M:2*M, N:2*N] = R
    return res.astype(np.float16)

def generate_data():
    BATCH = 1192
    K_COMPLEX, N_COMPLEX = 16, 256
    K_REAL, N_REAL = 32, 512
    
    print(f"🎯 开始生成数据 (7-118-7-118-6 架构)...")
    
    # 1. 生成输入 x2 (紧凑矩阵 M)
    M_complex = build_compact_matrix_m()
    x2 = complex_to_real_block(M_complex)
    
    # 2. 生成输入 x1 (接收导频数据块)
    # 为模拟真实感，给导频加上随机信道增益
    pilot_indices, pilot_values = get_pilot_info()
    x1_complex = np.zeros((BATCH, K_COMPLEX), dtype=np.complex64)
    
    for b in range(BATCH):
        # 模拟每帧不同的衰落信道
        channel_gain = np.random.uniform(0.5, 1.5) * np.exp(1j * np.random.uniform(0, 2*np.pi))
        x1_complex[b, :] = pilot_values * channel_gain
        
    # 转换为实数格式 [Real_Part, Imag_Part]
    x1 = np.concatenate([np.real(x1_complex), np.imag(x1_complex)], axis=1).astype(np.float16)

    # 3. 计算参考结果 (Golden)
    # Y_real * M_real_block
    print(f"📊 计算参考结果 (CPU float32)...")
    golden = np.matmul(x1.astype(np.float32), x2.astype(np.float32))

    # 4. 保存文件
    input_dir, output_dir = "./input", "./output"
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    x1.tofile(os.path.join(input_dir, "x1_gm.bin"))
    x2.tofile(os.path.join(input_dir, "x2_gm.bin"))
    golden.astype(np.float32).tofile(os.path.join(output_dir, "golden.bin"))

    # 统计输出
    print("-" * 70)
    print(f"📁 x1_gm.bin  (Pilots) - Shape: {x1.shape}, Val: {x1[0,0]:.4f}...")
    print(f"📁 x2_gm.bin  (Matrix) - Shape: {x2.shape}")
    print(f"📁 golden.bin (Result) - Shape: {golden.shape}")
    print("-" * 70)
    print(f"💡 架构校验: 导频位置 {pilot_indices}")
    print("✅ 数据生成完成！")

if __name__ == "__main__":
    generate_data()