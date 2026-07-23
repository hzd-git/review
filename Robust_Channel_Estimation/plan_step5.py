"""PLAN 算法 Step 5：重建 H_l 并最终验证

H_l = Σ_k alpha_k · d(nu_k)^H
d(ν_k)[n] = exp(j·2π·ν̄_k·(m0-1+n))，对应论文式 (10)

用法：
    python plan_step5.py                          # 默认加载 step4_output.npy
    python plan_step5.py step4_output_homt.npy    # 指定输入
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from channel import leakage_channel_matrix

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
if __name__ == '__main__':

    # 加载数据 — 支持命令行参数指定输入
    STEP4_INPUT = sys.argv[1] if len(sys.argv) > 1 else 'step4_output.npy'
    stem = os.path.splitext(os.path.basename(STEP4_INPUT))[0]
    print(f"[INFO] 加载 step4 输出: {STEP4_INPUT}")

    d = np.load(os.path.join(DATA_DIR, STEP4_INPUT), allow_pickle=True).item()
    alpha_est = np.asarray(d['alpha_est'])  # (p0, m0)
    nu_est, X_mat, y, m0 = d['nu_est'], d['X_mat'], d['y'], d['m0']
    fs, nt, paths = d['fs'], d['nt'], d['paths']

    # 真实信道
    H_true = leakage_channel_matrix(fs, paths, nt, normalize_g=True)

    # 重构 H_l = alpha_est.T @ d(nu)
    # 论文定义：H_l[m, n] = Σ_k α_k[m] · exp(j·2π·ν̄_k·(m0-1+n))
    # alpha_est: (p0, m0), 转置后 (m0, p0)
    # d_nu: (p0, nt)，列 n 对应相位 j·2π·ν̄_k·(m0-1+n)
    # H_l: (m0, nt)
    n_arr = np.arange(nt)
    t_arr = m0 - 1 + n_arr  # 与 leakage_channel_matrix 中保持一致
    d_nu = np.exp(1j * 2 * np.pi * np.outer(nu_est, t_arr))  # (p0, nt)
    H_l_est = alpha_est.T @ d_nu  # (m0, nt)

    # 误差
    error_H = np.linalg.norm(H_l_est - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
    error_y = np.max(np.abs(np.diag(X_mat.conj() @ H_l_est) - y))

    print(f"H error: {error_H:.6f} {'OK' if error_H < 0.01 else 'FAIL'}")
    print(f"y error: {error_y:.2e}")
    print(f"Result: {'SUCCESS' if error_H < 0.01 else 'CHECK'}")

    suffix = stem.replace('step4_output_', '').replace('step4_output', '')
    out_file = f'step5_output_{suffix}.npy' if suffix else 'step5_output.npy'
    np.save(os.path.join(DATA_DIR, out_file), {
        'H_l_est': H_l_est, 'error_H': error_H, 'error_y': error_y
    })
    print(f"结果已保存至 {out_file}")
