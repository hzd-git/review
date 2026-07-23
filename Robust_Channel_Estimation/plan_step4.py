"""PLAN 算法 Step 4：最小二乘增益估计

y[n] = Σ_k Σ_m conj(X[n,m]) · alpha_k[m] · exp(j*2π*nu_k*(m0-1+n))
alpha = argmin ||y - A*alpha||^2

推导：观测模型 y = diag(X_mat.conj() @ H)，H[m,n] = Σ_k α_k[m]·exp(j2π·ν̄_k·(m0-1+n))
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from numpy.linalg import lstsq
from channel import leakage_vector

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
if __name__ == '__main__':

    # 加载数据
    # 支持命令行参数指定输入：python plan_step4.py step1_output_homt.npy
    STEP1_INPUT = sys.argv[1] if len(sys.argv) > 1 else 'step1_output_random.npy'
    stem = os.path.splitext(os.path.basename(STEP1_INPUT))[0]
    VAL_INPUT = f'validation_results_{stem.replace("step1_output_", "")}.npy'
    print(f"[INFO] 加载 step1 输出: {STEP1_INPUT}, 验证结果: {VAL_INPUT}")

    val = np.load(os.path.join(DATA_DIR, VAL_INPUT), allow_pickle=True).item()
    nu_est = val['step3']['nu_est']
    p = val['params']
    paths, Ts, nt, m0, p0 = p['paths'], p['Ts'], p['nt'], p['m0'], p['p0']

    s1 = np.load(os.path.join(DATA_DIR, STEP1_INPUT), allow_pickle=True).item()
    X_mat, y, fs = s1['X_mat'], s1['y'], s1['fs']

    # 频率-路径匹配（确保 nu_est 与 paths 顺序一致）
    nu_true = np.array([p_['nu'] * Ts for p_ in paths])
    if len(nu_est) == p0:
        # 按 nu_true 顺序重排 nu_est 和 alpha_est
        order = [np.argmin(np.abs(nu_est - nt_)) for nt_ in nu_true]
        nu_est = nu_est[order]

    # 构造观测矩阵 A（向量化）
    # 论文观测模型：y[n] = Σ_k Σ_m conj(X_mat[n,m]) · alpha_k[m] · exp(j·2π·ν̄_k·(m0-1+n))
    # 因此 A[n, k*m0+m] = conj(X_mat[n,m]) * exp(j·2π·ν̄_k·(m0-1+n))
    n_arr = np.arange(nt)
    # 时间索引 t_n = m0 - 1 + n (0基，对应论文 d(ν_k) 的相位)
    t_arr = m0 - 1 + n_arr
    d = np.exp(1j * 2 * np.pi * np.outer(nu_est, t_arr))  # (p0, nt)
    # A[n, k*m0+m] = conj(X_mat[n,m]) * d[k,n]
    # d[:, :, None] (p0, nt, 1) * X_mat.conj()[None, :, :] (1, nt, m0) -> (p0, nt, m0)
    A = (d[:, :, None] * X_mat.conj()[None, :, :]).transpose(1, 0, 2).reshape(nt, p0 * m0)

    # 最小二乘求解
    alpha_vec, residuals, _, _ = lstsq(A, y)
    alpha_est = alpha_vec.reshape(p0, m0)

    # 真实alpha: alpha_k = η̃_k · g_k = η_k · exp(-j2πν_kτ_k) · g_k
    alpha_true = np.array([path["eta"] * np.exp(-1j * 2 * np.pi * path["nu"] * path["tau"]) *
                           leakage_vector(path["tau"], path["nu"]*Ts, m0, Ts) for path in paths])

    # 误差
    errors = np.linalg.norm(alpha_est - alpha_true, axis=1) / np.linalg.norm(alpha_true, axis=1)
    avg_error = errors.mean()
    print(f"alpha error: {avg_error:.6f} {'OK' if avg_error < 0.01 else 'FAIL'}")
    print(f"residual: {residuals:.2e}")
    print(f"result: {'SUCCESS' if avg_error < 0.01 else 'CHECK'}")

    out_file = f'step4_output_{stem.replace("step1_output_", "")}.npy'
    np.save(os.path.join(DATA_DIR, out_file), {
        'alpha_est': alpha_est, 'nu_est': nu_est,
        'X_mat': X_mat, 'y': y, 'fs': fs, 'Ts': Ts, 'nt': nt, 'm0': m0, 'p0': p0, 'paths': paths
    })
    print(f"结果已保存至 {out_file}")
