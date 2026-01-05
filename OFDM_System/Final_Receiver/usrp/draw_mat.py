import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_usrp_mat_constellation(file_path, var_name='rx_data'):
    """
    读取 USRP 捕获的 .mat 文件并绘制归一化后的星座图
    """
    if not os.path.exists(file_path):
        print(f"❌ 错误: 找不到文件 {file_path}")
        return

    # 1. 加载数据
    try:
        data_dict = sio.loadmat(file_path)
        if var_name not in data_dict:
            print(f"❌ 错误: 变量 '{var_name}' 不在文件中。可用变量: {list(data_dict.keys())}")
            return
        
        # 提取数据 (1192 * 220) 并平铺
        raw_data = data_dict[var_name].flatten()
        print(f"✅ 成功加载数据: {len(raw_data)} 个采样点 (共 {len(raw_data)/220:.0f} 个符号)")
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return

    # 2. 信号预处理
    # 去除直流偏移，防止星座图重心不在原点
    raw_data = raw_data - np.mean(raw_data)

    # 3. 自适应归一化 (关键)
    # 计算当前信号的 RMS (均方根) 幅度
    current_rms = np.sqrt(np.mean(np.abs(raw_data)**2))
    # 64QAM 理想格点 (-7, -5, ..., 7) 的 RMS 为 sqrt(42)
    target_rms = np.sqrt(42.0)
    
    # 缩放数据，使其平均功率对齐到标准格点
    if current_rms > 0:
        norm_data = raw_data * (target_rms / current_rms)
    else:
        norm_data = raw_data

    # 4. 绘图
    plt.figure(figsize=(10, 10))
    
    # 绘制实际接收到的样点
    plt.scatter(norm_data.real, norm_data.imag, s=1, c='royalblue', alpha=0.4, label='Received (Normalized)')

    # 5. 绘制理想 64QAM 参考格点
    
    ideal_levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
    gx, gy = np.meshgrid(ideal_levels, ideal_levels)
    plt.scatter(gx, gy, c='red', marker='x', s=60, linewidths=1.5, label='Ideal 64QAM Grid', zorder=3)

    # 6. 图形修饰
    plt.title(f"USRP RX Constellation Verification\nFile: {os.path.basename(file_path)} (Adaptive Scaled)")
    plt.xlabel("In-Phase (I)")
    plt.ylabel("Quadrature (Q)")
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.axhline(0, color='black', linewidth=1)
    plt.axvline(0, color='black', linewidth=1)
    
    # 设置显示范围
    plt.xlim([-10, 10])
    plt.ylim([-10, 10])
    plt.axis('equal') 
    plt.legend()

    # 保存图像
    save_path = "usrp_rx_constellation_fixed.png"
    plt.savefig(save_path, dpi=300)
    print(f"✅ 星座图已保存至: {save_path}")
    
    plt.show()

if __name__ == "__main__":
    # 执行绘图
    plot_usrp_mat_constellation('tx_out_time_usrp.mat', 'rx_data')