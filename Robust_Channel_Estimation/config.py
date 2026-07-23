"""共享系统参数配置。

集中管理信道估计流水线各脚本共用的参数，避免在多处重复定义。
如需修改参数，只需改此文件。

使用方式：
    from config import fs, T, Ts, nt, m0, p0, paths, pilot_length, H_true
"""

from channel import _compute_m0, leakage_channel_matrix

# ==================== 系统参数 ====================
fs = 4          # 采样率 (Hz)
T = 8.0         # 块时长 (s)
Ts = 0.25       # 符号周期 (s) = 1/fs
nt = int(fs * T)   # 有效观测点数 n_T = 32

# ==================== 信道路径 ====================
paths = [
    {"eta": 1.0 + 0.0j, "tau": 0.0, "nu": 1.8},     # 直达径
    {"eta": 0.6 + 0.1j, "tau": 0.5, "nu": -1.8},    # 反射径
]

# ==================== 派生参数 ====================
m0 = _compute_m0(paths, Ts)                # 最大时延抽头数
p0 = len(paths)                            # 路径数
pilot_length = nt + m0 - 1                 # 导频总长度
H_true = leakage_channel_matrix(fs, paths, nt)  # 真实信道矩阵
