"""
工具函数模块

包含噪声添加、评估指标、可视化、结果保存等功能。
"""

import numpy as np
import cv2
import time
from pathlib import Path
from typing import Tuple, Optional

from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib.pyplot as plt
import pandas as pd


def add_mixed_noise(M: np.ndarray, 
                    array_omega: np.ndarray,
                    gaussian_std: float = 0.02,
                    salt_pepper_density: float = 0.1) -> np.ndarray:
    """
    添加混合噪声（高斯噪声 + 椒盐噪声）
    
    对应MATLAB代码：
        M_noise1 = M + 0.02*randn(m,n);
        M_noise = imnoise(M_noise1,"salt & pepper",0.1);
        M_noise = M_noise.*array_Omega;
    
    Parameters
    ----------
    M : np.ndarray
        原始图像矩阵，已归一化到[0,1]
    array_omega : np.ndarray
        观测索引矩阵，1表示观测，0表示缺失
    gaussian_std : float
        高斯噪声标准差，默认0.02
    salt_pepper_density : float
        椒盐噪声密度，默认0.1
    
    Returns
    -------
    M_noise : np.ndarray
        添加噪声后的矩阵，仅保留观测位置的值
    """
    m, n = M.shape
    
    # 添加高斯噪声
    # MATLAB: M_noise1 = M + 0.02*randn(m,n)
    M_noise1 = M + gaussian_std * np.random.randn(m, n)
    
    # 添加椒盐噪声
    # MATLAB: imnoise(M_noise1, "salt & pepper", 0.1)
    M_noise = add_salt_pepper_noise(M_noise1, salt_pepper_density)
    
    # 仅保留观测位置的值
    # MATLAB: M_noise = M_noise.*array_Omega
    M_noise = M_noise * array_omega
    
    return M_noise


def add_salt_pepper_noise(I: np.ndarray, density: float) -> np.ndarray:
    """
    添加椒盐噪声
    
    MATLAB imnoise(I, "salt & pepper", d) 的Python实现
    
    Parameters
    ----------
    I : np.ndarray
        输入图像矩阵
    density : float
        噪声密度，表示受影响的像素比例
    
    Returns
    -------
    I_noisy : np.ndarray
        添加椒盐噪声后的图像
    """
    m, n = I.shape
    I_noisy = I.copy()

    # 生成噪声掩码：单个随机矩阵同时决定是否受影响及盐/胡椒类型
    rand_vals = np.random.rand(m, n)
    noise_mask = rand_vals < density          # 受噪声影响的像素
    salt_mask = rand_vals < density * 0.5      # 受影响像素中约一半为盐

    # 设置盐噪声（值为1）
    I_noisy[noise_mask & salt_mask] = 1.0

    # 设置胡椒噪声（值为0）
    I_noisy[noise_mask & ~salt_mask] = 0.0
    
    return I_noisy


def calculate_psnr(A: np.ndarray, ref: np.ndarray, data_range: float = None) -> float:
    """
    计算峰值信噪比（PSNR）

    对应MATLAB代码：psnr(M, X_A)

    Parameters
    ----------
    A : np.ndarray
        待评估图像
    ref : np.ndarray
        参考图像（原始图像）
    data_range : float, optional
        数据动态范围。若为None则自动从ref中推断（max - min）

    Returns
    -------
    psnr_value : float
        PSNR值（dB）
    """
    if data_range is None:
        data_range = ref.max() - ref.min()
        if data_range == 0:
            data_range = 1.0
    psnr_value = peak_signal_noise_ratio(ref, A, data_range=data_range)
    return psnr_value


def calculate_ssim(A: np.ndarray, ref: np.ndarray) -> float:
    """
    计算结构相似性指数（SSIM）
    
    对应MATLAB代码：ssim(M, X_A)
    
    Parameters
    ----------
    A : np.ndarray
        待评估图像
    ref : np.ndarray
        参考图像（原始图像）
    
    Returns
    -------
    ssim_value : float
        SSIM值
    """
    # 注意：图像已归一化到[0,1]，data_range必须设为1.0
    ssim_value = structural_similarity(ref, A, data_range=1.0)
    return ssim_value


def load_image(image_path: str) -> np.ndarray:
    """
    加载图像并转换为灰度、归一化
    
    对应MATLAB代码：
        image = imread('18.jpg');
        if(z>1)
            image=rgb2gray(image);
        end
        image = mat2gray(image);
    
    Parameters
    ----------
    image_path : str
        图像文件路径
    
    Returns
    -------
    M : np.ndarray
        归一化后的灰度图像矩阵，范围[0,1]
    """
    # 读取图像
    # MATLAB: imread('18.jpg')
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    
    if img is None:
        raise FileNotFoundError(f"无法加载图像: {image_path}")
    
    # 转换为灰度图像
    # MATLAB: if(z>1) image=rgb2gray(image); end
    if len(img.shape) == 3:
        # OpenCV读取为BGR，转换为灰度
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    
    # 归一化到[0,1]
    # MATLAB: mat2gray(image)
    M = img_gray.astype(np.float64)
    M = (M - M.min()) / (M.max() - M.min())
    
    return M


def generate_observation_mask(m: int, n: int, per: float = 0.8) -> np.ndarray:
    """
    生成观测索引矩阵
    
    对应MATLAB代码：array_Omega = binornd(1, per, [m, n]);
    
    Parameters
    ----------
    m : int
        矩阵行数
    n : int
        矩阵列数
    per : float
        观测比例，默认0.8
    
    Returns
    -------
    array_omega : np.ndarray
        观测索引矩阵，1表示观测，0表示缺失
    """
    # MATLAB: binornd(1, per, [m, n])
    array_omega = np.random.binomial(1, per, (m, n))
    return array_omega


def visualize_results(M: np.ndarray,
                      M_noise: np.ndarray,
                      X_hoat: np.ndarray,
                      X_homt: np.ndarray,
                      psnr_hoat: float,
                      psnr_homt: float,
                      ssim_hoat: float,
                      ssim_homt: float,
                      save_path: Optional[str] = None) -> None:
    """
    可视化结果
    
    Parameters
    ----------
    M : np.ndarray
        原始图像
    M_noise : np.ndarray
        噪声图像
    X_hoat : np.ndarray
        HOAT恢复结果
    X_homt : np.ndarray
        HOMT恢复结果
    psnr_hoat : float
        HOAT的PSNR值
    psnr_homt : float
        HOMT的PSNR值
    ssim_hoat : float
        HOAT的SSIM值
    ssim_homt : float
        HOMT的SSIM值
    save_path : Optional[str]
        保存路径，如果为None则不保存
    """
    # 创建图形
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 第一行：图像对比
    axes[0, 0].imshow(M, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(M_noise, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('噪声图像')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(X_hoat, cmap='gray', vmin=0, vmax=1)
    axes[0, 2].set_title(f'HOAT恢复\nPSNR={psnr_hoat:.2f}dB, SSIM={ssim_hoat:.4f}')
    axes[0, 2].axis('off')
    
    # 第二行：HOMT结果和指标对比
    axes[1, 0].imshow(X_homt, cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title(f'HOMT恢复\nPSNR={psnr_homt:.2f}dB, SSIM={ssim_homt:.4f}')
    axes[1, 0].axis('off')
    
    # PSNR对比柱状图
    axes[1, 1].bar(['HOAT', 'HOMT'], [psnr_hoat, psnr_homt], color=['blue', 'green'])
    axes[1, 1].set_title('PSNR对比')
    axes[1, 1].set_ylabel('PSNR (dB)')
    
    # SSIM对比柱状图
    axes[1, 2].bar(['HOAT', 'HOMT'], [ssim_hoat, ssim_homt], color=['blue', 'green'])
    axes[1, 2].set_title('SSIM对比')
    axes[1, 2].set_ylabel('SSIM')
    
    plt.tight_layout()
    
    # 保存图像
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()


def save_metrics_to_csv(metrics_dict: dict,
                        save_path: str) -> None:
    """
    保存指标数据到CSV文件
    
    Parameters
    ----------
    metrics_dict : dict
        指标数据字典，包含：
        - 'psnr_hoat': HOAT的PSNR列表
        - 'psnr_homt': HOMT的PSNR列表
        - 'ssim_hoat': HOAT的SSIM列表
        - 'ssim_homt': HOMT的SSIM列表
        - 'time_hoat': HOAT的运行时间列表
        - 'time_homt': HOMT的运行时间列表
    save_path : str
        CSV文件保存路径
    """
    # 创建DataFrame
    df = pd.DataFrame({
        'iteration': range(1, len(metrics_dict['psnr_hoat']) + 1),
        'psnr_hoat': metrics_dict['psnr_hoat'],
        'psnr_homt': metrics_dict['psnr_homt'],
        'ssim_hoat': metrics_dict['ssim_hoat'],
        'ssim_homt': metrics_dict['ssim_homt'],
        'time_hoat': metrics_dict['time_hoat'],
        'time_homt': metrics_dict['time_homt']
    })
    
    # 保存到CSV
    df.to_csv(save_path, index=False)
    
    # 计算并保存统计摘要
    summary_path = save_path.replace('.csv', '_summary.csv')
    summary_df = pd.DataFrame({
        'metric': ['psnr_hoat', 'psnr_homt', 'ssim_hoat', 'ssim_homt', 'time_hoat', 'time_homt'],
        'mean': [
            np.mean(metrics_dict['psnr_hoat']),
            np.mean(metrics_dict['psnr_homt']),
            np.mean(metrics_dict['ssim_hoat']),
            np.mean(metrics_dict['ssim_homt']),
            np.mean(metrics_dict['time_hoat']),
            np.mean(metrics_dict['time_homt'])
        ],
        'std': [
            np.std(metrics_dict['psnr_hoat']),
            np.std(metrics_dict['psnr_homt']),
            np.std(metrics_dict['ssim_hoat']),
            np.std(metrics_dict['ssim_homt']),
            np.std(metrics_dict['time_hoat']),
            np.std(metrics_dict['time_homt'])
        ]
    })
    
    summary_df.to_csv(summary_path, index=False)


class Timer:
    """
    计时器类
    
    对应MATLAB的tic/toc功能
    
    Usage:
        timer = Timer()
        timer.start()
        # ... 代码执行 ...
        elapsed = timer.stop()
    """
    
    def __init__(self):
        self.start_time = None
        self.elapsed_time = None
    
    def start(self) -> None:
        """开始计时"""
        self.start_time = time.perf_counter()
    
    def stop(self) -> float:
        """停止计时并返回耗时"""
        self.elapsed_time = time.perf_counter() - self.start_time
        return self.elapsed_time
    
    def get_elapsed(self) -> float:
        """获取耗时"""
        return self.elapsed_time