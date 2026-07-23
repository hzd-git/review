"""PLAN 算法 Step 2-3 验证：对偶条件 + 频率估计

输入：data/step1_output_random.npy（可通过命令行参数指定）
输出：data/validation_results.npy, data/validation_random_pilot.png

用法：
    python verify_random_pilot.py                          # 默认基线
    python verify_random_pilot.py step1_output_homt.npy    # HOMT 鲁棒输出
    python verify_random_pilot.py step1_output_sdh.npy     # SDH 鲁棒输出
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from channel import leakage_channel_matrix
# ========== 解决中文乱码的核心设置 ==========
plt.rcParams['font.sans-serif'] = [
    'Microsoft YaHei',    # Windows 自带微软雅黑
    'SimHei',             # Windows 黑体
    'WenQuanYi Micro Hei',# Linux 文泉驿微米黑
    'Heiti TC',           # Mac 黑体-繁
    'Arial Unicode MS',   # Mac 通用字体
    'sans-serif'          # 最后兜底
]
plt.rcParams['axes.unicode_minus'] = False  # 让负号 '-' 正常显示，不会变成小方块
# ===========================================
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
if __name__ == '__main__':


    def nearest(arr, vals):
        """找到vals中每个值在arr中最接近的元素"""
        return np.array([arr[np.argmin(np.abs(arr - v))] for v in vals])


    # 加载数据 — 支持命令行参数指定输入
    STEP1_INPUT = sys.argv[1] if len(sys.argv) > 1 else 'step1_output_random.npy'
    print(f"[INFO] 加载 step1 输出: {STEP1_INPUT}")

    s1 = np.load(os.path.join(DATA_DIR, STEP1_INPUT), allow_pickle=True).item()
    ld, H_est, X_mat, y = s1['lambda_dual'], s1['H_est'], s1['X_mat'], s1['y']
    paths, Ts, nt, p0, fs = s1['paths'], s1['Ts'], s1['nt'], s1['p0'], s1['fs']

    # Step 1 验证
    H_true = leakage_channel_matrix(fs, paths, nt)
    error_H = np.linalg.norm(H_est - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
    num_pos = np.sum(np.linalg.eigvalsh(s1['Toep_z']) > 1e-6)
    rank_H = np.linalg.matrix_rank(H_est, tol=1e-6)
    print(f"Step 1: H_err={error_H:.6f}, Toep_z rank={num_pos}, H rank={rank_H}")
    assert error_H < 0.001 and num_pos <= p0 and rank_H <= p0, "Step 1 failed"

    # Step 2：对偶多项式 + Q(ν)
    nu_true = np.array([p["nu"] * Ts for p in paths])
    n_arr = np.arange(nt)
    # 论文定义：Pi^*(λ)[i, k] = λ(k) * x_k[i] = ld[k] * X_mat[k, i]（无共轭）
    Pi = X_mat.T * ld  # (m0, nt)

    # 细网格
    N_grid = 2000
    nu_grid = np.linspace(-0.5, 0.5, N_grid)
    D = np.exp(-1j * 2 * np.pi * np.outer(nu_grid, n_arr))  # (N_grid, nt)
    mu_all = Pi @ D.T  # (m0, N_grid)
    Q_vals = 1 - np.sum(np.abs(mu_all)**2, axis=0)
    mu_norms = np.sqrt(1 - Q_vals)
    print(f"Step 2: C-1 max||mu||={mu_norms.max():.6f}")

    # C-2 验证
    for nu in nu_true:
        mu = Pi @ np.exp(-1j * 2 * np.pi * nu * n_arr)
        print(f"  C-2: ||mu(nu={nu:.4f})||={np.linalg.norm(mu):.6f}")

    # Step 3：频率估计
    peaks, _ = find_peaks(-Q_vals, height=-0.2, distance=20)
    top_k = np.argsort(Q_vals[peaks])[:p0]
    nu_est = nu_grid[peaks[top_k]]
    errors = np.array([abs(nu_est[k] - nu_true[np.argmin(np.abs(nu_true - nu_est[k]))]) for k in range(p0)])
    avg_error = errors.mean()
    print(f"Step 3: est={nu_est}, true={nu_true}, avg_err={avg_error:.6f}")

    # 可视化
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].plot(nu_grid, Q_vals, 'b-')
    ax[0].axhline(0, color='r', ls='--')
    ax[0].plot(nu_true, nearest(Q_vals, nu_true), 'go', label='True')
    ax[0].plot(nu_est, nearest(Q_vals, nu_est), 'r^', label='Est')
    ax[0].set(xlabel='nu', ylabel='Q(nu)', title='Q(nu) curve'); ax[0].legend(); ax[0].grid()

    ax[1].plot(nu_grid, mu_norms, 'g-')
    ax[1].axhline(1, color='r', ls='--')
    ax[1].set(xlabel='nu', ylabel='||mu||', title='Dual polynomial norm'); ax[1].grid()

    x = np.arange(p0)
    ax[2].bar(x, nu_true, alpha=0.7, width=0.3, label='True')
    ax[2].bar(x+0.3, nu_est, alpha=0.7, width=0.3, label='Est')
    ax[2].set(xlabel='Path', ylabel='nu', title='Frequency comparison'); ax[2].legend(); ax[2].grid(axis='y')

    plt.tight_layout()
    # 输出文件名根据输入来源命名，避免不同算法验证结果互相覆盖
    stem = os.path.splitext(os.path.basename(STEP1_INPUT))[0]  # e.g., 'step1_output_homt'
    out_png = f'validation_{stem.replace("step1_output_", "")}.png'
    out_npy = f'validation_results_{stem.replace("step1_output_", "")}.npy'
    plt.savefig(os.path.join(DATA_DIR, out_png), dpi=150)
    print(f"Figure saved: {out_png}")

    np.save(os.path.join(DATA_DIR, out_npy), {
        'step1': {'H_error': error_H, 'num_pos_eig': num_pos, 'rank_H': rank_H, 'lambda_dual': ld, 'H_est': H_est, 'Toep_z': s1['Toep_z']},
        'step2': {'C1_max_mu': mu_norms.max(), 'Q_values': Q_vals, 'nu_grid': nu_grid},
        'step3': {'nu_est': nu_est, 'nu_true': nu_true, 'avg_error': avg_error},
        'params': {'pilot_name': s1['pilot_name'], 'nt': nt, 'm0': s1['m0'], 'p0': p0, 'paths': paths, 'Ts': Ts}
    })
    print(f"Results saved: {out_npy}")
