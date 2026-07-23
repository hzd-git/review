"""PLAN 算法 Step 4 扩展：从 alpha_k 恢复延迟向量 g_k 和路径增益 eta_tilde_k

alpha_k = eta_tilde_k * g_k
g_k[m] = rect(m*Ts - tau_k) * exp(-j*2π·ν̄_k·m)
eta_tilde_k = eta_k * exp(-j*2π·ν_k·τ_k)  (标量复数)

用法：
    python plan_step4b.py                          # 默认加载 step4_output.npy
    python plan_step4b.py step4_output_homt.npy    # 指定输入
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from channel import leakage_vector

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
if __name__ == '__main__':

    # 加载数据 — 支持命令行参数指定输入
    STEP4_INPUT = sys.argv[1] if len(sys.argv) > 1 else 'step4_output.npy'
    stem = os.path.splitext(os.path.basename(STEP4_INPUT))[0]
    print(f"[INFO] 加载 step4 输出: {STEP4_INPUT}")

    s4 = np.load(os.path.join(DATA_DIR, STEP4_INPUT), allow_pickle=True).item()
    alpha_est, nu_est = s4['alpha_est'], s4['nu_est']
    Ts, m0, p0, paths = s4['Ts'], s4['m0'], s4['p0'], s4['paths']

    # 真实值
    eta_tilde_true = np.array([p['eta'] * np.exp(-1j * 2 * np.pi * p['nu'] * p['tau']) for p in paths])
    g_true = np.array([leakage_vector(p['tau'], p['nu']*Ts, m0, Ts) for p in paths])
    tau_true = np.array([p['tau'] for p in paths])

    # 步骤 1：估计 tau_k（用 |alpha_k| 包络的 sinc 峰值位置 + 抛物线插值）
    tau_est = np.zeros(p0)
    for k in range(p0):
        m_peak = np.argmax(np.abs(alpha_est[k]))
        # 抛物线插值精细化峰值位置
        if 0 < m_peak < m0 - 1:
            y = np.abs(alpha_est[k])
            y0, y1, y2 = y[m_peak-1], y[m_peak], y[m_peak+1]
            denom = y0 - 2*y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-10 else 0.0
            tau_est[k] = (m_peak + delta) * Ts
        else:
            tau_est[k] = m_peak * Ts

    # 步骤 2：构造 g_k
    g_est = np.array([leakage_vector(tau_est[k], nu_est[k], m0, Ts) for k in range(p0)])

    # 步骤 3：解 eta_tilde_k = (g_k^H * alpha_k) / (g_k^H * g_k)
    eta_tilde_est = np.array([np.vdot(g_est[k], alpha_est[k]) / np.vdot(g_est[k], g_est[k]) for k in range(p0)])

    # 归一化 g 用于误差比较
    g_est_norm = g_est / np.linalg.norm(g_est, axis=1, keepdims=True)
    g_true_norm = g_true / np.linalg.norm(g_true, axis=1, keepdims=True)

    # 误差
    tau_err = np.abs(tau_est - tau_true)
    eta_err = np.abs(eta_tilde_est - eta_tilde_true) / np.abs(eta_tilde_true)
    g_err = np.linalg.norm(g_est_norm - g_true_norm, axis=1) / np.linalg.norm(g_true_norm, axis=1)

    # 输出
    print(f"tau_err={tau_err.mean():.4f}, eta_tilde_err={eta_err.mean():.6f}, g_err={g_err.mean():.6f}")

    # 保存
    suffix = stem.replace('step4_output_', '').replace('step4_output', '')
    out_file = f'step4b_output_{suffix}.npy' if suffix else 'step4b_output.npy'
    np.save(os.path.join(DATA_DIR, out_file), {
        'eta_tilde_est': eta_tilde_est, 'g_est': g_est, 'tau_est': tau_est,
        'eta_tilde_true': eta_tilde_true, 'g_true': g_true, 'tau_true': tau_true
    })
    print(f"结果已保存至 {out_file}")

    print(f"result: {'OK' if g_err.mean() < 0.1 else 'CHECK'}")
