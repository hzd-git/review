import numpy as np
from scipy.linalg import toeplitz


def _compute_m0(paths, Ts):
    """计算最大时延抽头数 m0。"""
    tau_max = max(p["tau"] for p in paths) if paths else 0
    tau_max_samples = tau_max / Ts
    tau_max_nearest = round(tau_max_samples)
    if abs(tau_max_samples - tau_max_nearest) < 1e-9:
        tau_max_samples = tau_max_nearest
    return int(np.ceil(tau_max_samples)) + 1


def generate_lfm(fs, T, f0, f1):
    """生成LFM（线性调频）信号。

    参数:
        fs: 采样率 (Hz)
        T:  信号时长 (s)
        f0: 起始频率 (Hz)
        f1: 终止频率 (Hz)

    返回:
        Xn: LFM信号，1D复数数组
    """
    N = int(round(fs * T))
    t = np.arange(N) / fs
    K = (f1 - f0) / T
    phase = 2 * np.pi * (f0 * t + 0.5 * K * t ** 2)
    Xn = np.exp(1j * phase)
    return Xn


def rect_pulse(t, Ts):
    """矩形成形脉冲。

    p(t) = 1, 0 <= t < Ts; 0, otherwise

    参数:
        t:  时间值，标量或数组
        Ts: 符号周期 (s)

    返回:
        脉冲值，与t同形状
    """
    return np.where((t >= 0) & (t < Ts), 1.0, 0.0)


def leakage_vector(tau_k, nu_bar_k, m0, Ts):
    """计算第k条路径的时延泄漏向量。

    g_k[m] = p(m*Ts - tau_k) * exp(-j*2*pi*nu_bar_k*m), m = 0, ..., m0-1

    参数:
        tau_k:     第k条路径的时延 (s)
        nu_bar_k:  归一化多普勒频移 (无量纲，= nu_k * Ts)
        m0:        最大离散时延抽头数
        Ts:        符号周期 (s)

    返回:
        g_k: 泄漏向量，1D复数数组，长度m0
    """
    m = np.arange(m0)
    # 用延迟采样数计算，避免浮点精度问题
    d = tau_k / Ts
    d_nearest = round(d)
    if abs(d - d_nearest) < 1e-9:
        d = d_nearest
    # 矩形脉冲: p=1 when d <= m < d+1
    p_vals = np.where((m >= d) & (m < d + 1), 1.0, 0.0)
    phase = -2 * np.pi * nu_bar_k * m
    g_k = p_vals * np.exp(1j * phase)
    return g_k


def channel(Xn, fs, paths, noise_sigma=0.0):
    """水声信道仿真主函数。

    y[n] = sum_m h[n,m] * x[n-m] + z[n]
    h_k^[l][n,m] = eta_tilde_k * exp(j*2*pi*nu_bar_k*n) * g_k[m]

    参数:
        Xn:         输入信号，1D复数数组
        fs:         采样率 (Hz)
        paths:      路径参数列表，每项为 {"eta": complex, "tau": float, "nu": float}
        noise_sigma: AWGN噪声标准差，0表示无噪声

    返回:
        Yn: 输出信号，1D复数数组，长度与Xn相同
    """
    N = len(Xn)
    Ts = 1.0 / fs

    m0 = _compute_m0(paths, Ts)

    Yn = np.zeros(N, dtype=complex)
    n = np.arange(N)

    for p in paths:
        eta_k = p["eta"]
        tau_k = p["tau"]
        nu_k = p["nu"]

        # 归一化多普勒
        nu_bar_k = nu_k * Ts

        # 等效复增益: eta_tilde_k = eta_k * exp(-j*2*pi*nu_k*tau_k)
        eta_tilde_k = eta_k * np.exp(-1j * 2 * np.pi * nu_k * tau_k)

        # 泄漏向量
        g_k = leakage_vector(tau_k, nu_bar_k, m0, Ts)

        # 卷积: g_k 与 Xn 的卷积
        s_k_tilde = np.convolve(g_k, Xn)[:N]

        # 多普勒相位旋转
        doppler_phase = np.exp(1j * 2 * np.pi * nu_bar_k * n)
        s_k = eta_tilde_k * doppler_phase * s_k_tilde

        Yn += s_k

    # AWGN噪声
    if noise_sigma > 0:
        Yn += noise_sigma * (np.random.randn(N) + 1j * np.random.randn(N)) / np.sqrt(2)

    return Yn


def time_domain_channel_matrix(N, fs, paths):
    """构造时域信道矩阵（N×N，非文档定义的 H_l）。

    注意: 这是时域耦合矩阵，不是文档定义的低秩泄漏信道矩阵 H_l。
    文档定义的 H_l 请使用 leakage_channel_matrix()。

    数学形式:
        Y = H_td @ X + z

    其中 H_td 是 N×N 的复数矩阵（时变信道，非Toeplitz）。

    第 n 行第 col 列的元素（col = n - m，m 为时延抽头索引）:
        H_td[n, col] = Σ_k η̃_k · exp(j·2π·ν̄_k·n) · g_k[m]

    参数:
        N:     信号长度（采样点数）
        fs:    采样率 (Hz)
        paths: 路径参数列表

    返回:
        H_td: N×N 复数矩阵

    警告:
        对于大N（如N>10000），矩阵会占用大量内存。
        如只需计算输出，请使用 channel() 函数。
    """
    Ts = 1.0 / fs
    m0 = _compute_m0(paths, Ts)

    H_td = np.zeros((N, N), dtype=complex)
    n_arr = np.arange(N)

    for p in paths:
        eta_k = p["eta"]
        tau_k = p["tau"]
        nu_k = p["nu"]

        nu_bar_k = nu_k * Ts
        eta_tilde_k = eta_k * np.exp(-1j * 2 * np.pi * nu_k * tau_k)
        g_k = leakage_vector(tau_k, nu_bar_k, m0, Ts)

        # 多普勒相位向量 (N,)
        doppler = np.exp(1j * 2 * np.pi * nu_bar_k * n_arr)

        # 找到 g_k 的非零抽头索引
        nonzero_idx = np.nonzero(g_k)[0]

        for m_idx in nonzero_idx:
            col = n_arr - m_idx
            # 只处理 col >= 0 的有效行
            valid = col >= 0
            rows = np.where(valid)[0]
            cols = col[valid]
            H_td[rows, cols] += eta_tilde_k * doppler[rows] * g_k[m_idx]

    return H_td


# def leakage_channel_matrix(fs, paths, nt):
#     """构造文档定义的泄漏信道矩阵 H_l。
#
#     数学形式:
#         H_l ≜ Σ_k η̄_k · g_k · d(ν_k)^H
#
#     其中:
#         g_k:     时延泄漏向量，长度 m₀（列向量）
#         d(ν_k):  多普勒范德蒙德向量，长度 nₜ
#                  d(ν_k)[n] = exp(-j·2π·ν̄_k·n), n=0,...,nₜ-1
#         η̄_k:    等效复增益 η̄_k = η_k · exp(-j·2π·ν_k·τ_k)
#
#     维度: H_l ∈ ℂ^(m₀ × nₜ)，秩 ≤ p₀（路径数），天然低秩
#
#     观测模型:
#         y = diag(X · H_l) + z
#         其中 X 是 nₜ×m₀ 导频托普利茨矩阵
#
#     参数:
#         fs:    采样率 (Hz)
#         paths: 路径参数列表
#         nt:    观测块长度 nₜ（信号采样点数）
#
#     返回:
#         H_l: m₀×nₜ 复数矩阵，低秩
#     """
#     Ts = 1.0 / fs
#     m0 = _compute_m0(paths, Ts)
#
#     H_l = np.zeros((m0, nt), dtype=complex)
#     n_arr = np.arange(nt)
#
#     for p in paths:
#         eta_k = p["eta"]
#         tau_k = p["tau"]
#         nu_k = p["nu"]
#
#         nu_bar_k = nu_k * Ts
#         eta_tilde_k = eta_k * np.exp(-1j * 2 * np.pi * nu_k * tau_k)
#
#         # 泄漏向量 g_k: (m0,)
#         g_k = leakage_vector(tau_k, nu_bar_k, m0, Ts)
#
#         # 多普勒范德蒙德向量 d(ν_k)^H: (nt,)
#         d_H = np.exp(1j * 2 * np.pi * nu_bar_k * n_arr)
#
#         # 秩-1 外积: g_k · d(ν_k)^H，形状 (m0, nt)
#         H_l += eta_tilde_k * np.outer(g_k, d_H)
#
#     return H_l
def leakage_channel_matrix(fs, paths, nt, normalize_g=True):
    """构造论文式(10)定义的泄漏信道矩阵 H_l，严格对齐观测时刻。

    数学形式：
        H_l = Σ_k η̄_k · g_k · d(ν_k)^H，shape = (m0, nt)，秩 ≤ 路径数 p0
        第 j 列对应 0基时刻 t_j = m0 - 1 + j，与导频矩阵行一一对应

    参数:
        fs: 采样率 Hz
        paths: 路径列表，每项包含 eta, tau, nu
        nt: 有效观测点数 n_T
        normalize_g: 是否对 g_k 做 L2 归一化（对齐论文原子定义 ||g||₂=1）

    返回:
        H_l: m0 × nt 复数低秩矩阵
    """
    Ts = 1.0 / fs
    m0 = _compute_m0(paths, Ts)
    assert m0 > 0, "m0 计算异常，请检查路径时延参数"

    H_l = np.zeros((m0, nt), dtype=complex)
    # 时刻对齐：与 pilot_toeplitz 有效行的时刻完全一致
    t_arr = np.arange(m0 - 1, m0 - 1 + nt)  # 0基离散时刻，共 nt 个点

    for p in paths:
        eta_k = p["eta"]
        tau_k = p["tau"]
        nu_k = p["nu"]

        nu_bar_k = nu_k * Ts  # 归一化多普勒
        # 等效复增益：包含时延引入的多普勒相位偏移
        eta_tilde_k = eta_k * np.exp(-1j * 2 * np.pi * nu_k * tau_k)

        # 时延泄漏向量 g_k：包含脉冲形状 + 多普勒相位，shape=(m0,)
        # 要求外部 leakage_vector 实现：g[m] = p(m*Ts - tau) * exp(-j2π * nu_bar * m)
        g_k = leakage_vector(tau_k, nu_bar_k, m0, Ts)

        # 对齐论文原子定义：g_k 归一化，能量吸收到等效增益中
        if normalize_g:
            g_norm = np.linalg.norm(g_k)
            g_k = g_k / g_norm
            eta_tilde_k *= g_norm

        # 多普勒向量 d(ν_k)^H：行向量，d_H[j] = exp(j2π * nu_bar * t_j)
        d_H = np.exp(1j * 2 * np.pi * nu_bar_k * t_arr)

        # 秩1外积累加
        H_l += eta_tilde_k * np.outer(g_k, d_H)

    return H_l

# def pilot_toeplitz(Xn, m0):
#     """构造导频托普利茨矩阵。
#
#     X[n, m] = x[n-m]，维度 nₜ×m₀
#
#     参数:
#         Xn: 输入信号，1D复数数组
#         m0: 列数（最大时延抽头数）
#
#     返回:
#         X: nₜ×m₀ 托普利茨矩阵
#     """
#     # toeplitz(c, r): 第1列=c，第1行=r
#     # 第1列: X[0,0]=x[0], X[1,0]=x[1], ... → c = Xn
#     # 第1行: X[0,0]=x[0], X[0,1]=x[-1]=0, ... → r = [x[0], 0, 0, ..., 0]
#     assert m0 <= len(Xn), f"m0={m0} 不能大于信号长度 {len(Xn)}"
#     c = Xn
#     r = np.zeros(m0, dtype=complex)
#     r[0] = Xn[0]
#     return toeplitz(c, r)
def pilot_toeplitz(Xn, m0, return_valid=True):
    """构造因果卷积的导频托普利茨矩阵，严格对齐论文观测模型。

    物理定义：
        第 i 行对应 0基观测时刻 t_i = m0 - 1 + i，共 nt 个有效观测
        行向量 x_{t_i}^T = [x[t_i], x[t_i-1], ..., x[t_i - m0 + 1]]
        完全匹配卷积公式 y[t] = sum_{m=0}^{m0-1} h[t,m] * x[t-m]

    参数:
        Xn: 发送导频序列，1维数组（0基索引）。return_valid=True 时长度需 >= m0
        m0: 最大时延抽头数（列数）
        return_valid: 是否仅返回有效观测行（去除含前导零的瞬态行）

    返回:
        X: 托普利茨矩阵
           return_valid=True: shape = (nt, m0)，nt = len(Xn) - m0 + 1
           return_valid=False: shape = (len(Xn), m0)
    """
    assert isinstance(Xn, np.ndarray) and Xn.ndim == 1, "Xn 必须是 1 维数组"
    assert isinstance(m0, int) and m0 > 0, "m0 必须是正整数"
    assert len(Xn) >= m0, f"导频长度 {len(Xn)} 小于 m0={m0}，无法构造完整滑动窗"

    # 构造完整因果托普利茨矩阵：下三角为导频值，上三角补零
    c = Xn  # 第一列
    r = np.zeros(m0, dtype=Xn.dtype)
    r[0] = Xn[0]  # 第一行仅首元素非零
    X_full = toeplitz(c, r)  # shape: (len(Xn), m0)

    if return_valid:
        # 截取从 m0-1 开始的行：每行均包含完整 m0 个有效导频值
        # 对应论文 1基观测起始时刻 n=m0
        return X_full[m0 - 1:, :]
    else:
        return X_full


def default_paths():
    """返回典型水声信道默认多径参数。

    基于浅海信道典型参数:
    - 3条多径（直达径 + 2条反射径）
    - 时延: 0~30ms
    - 多普勒: -5~5 Hz（对应相对速度约 ±1.5 m/s，声速 1500 m/s）
    - 增益按距离衰减

    返回:
        paths: 路径参数列表
    """
    return [
        {"eta": 1.0 + 0.0j, "tau": 0.000, "nu": 0.0},    # 直达径
        {"eta": 0.6 + 0.1j, "tau": 0.010, "nu": 3.0},     # 海面反射
        {"eta": 0.3 - 0.2j, "tau": 0.030, "nu": -5.0},    # 海底反射
    ]


if __name__ == "__main__":
    fs = 48000
    T = 0.1
    f0 = 10000
    f1 = 20000

    Xn = generate_lfm(fs, T, f0, f1)
    paths = default_paths()
    Yn = channel(Xn, fs, paths, noise_sigma=0.1)

    print(f"输入信号: 长度={len(Xn)}, 类型={Xn.dtype}")
    print(f"输出信号: 长度={len(Yn)}, 类型={Yn.dtype}")
    print(f"信道路径数: {len(paths)}")
    for i, p in enumerate(paths):
        print(f"  路径{i}: eta={p['eta']}, tau={p['tau']*1000:.1f}ms, nu={p['nu']:.1f}Hz")

    # 构造文档定义的泄漏信道矩阵 H_l
    nt = len(Xn)
    Ts = 1.0 / fs
    m0 = _compute_m0(paths, Ts)
    H_l = leakage_channel_matrix(fs, paths, nt)
    np.save("H_l.npy", H_l)
    print(f"\n泄漏信道矩阵 H_l = Σ_k η̄_k · g_k · d(ν_k)^H:")
    print(f"  形状: {H_l.shape} (m₀×nₜ)")
    print(f"  内存: {H_l.nbytes / 1024:.1f} KB")
    print(f"  秩: {np.linalg.matrix_rank(H_l, tol=1e-8)} (≤ p₀={len(paths)})")
    print(f"  已保存至 H_l.npy")
