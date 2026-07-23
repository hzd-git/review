"""
[DEPRECATED 2026-07-22] 
此文件已废弃。原功能已合并到 test_random_pilot.py 中。
使用方式：python test_random_pilot.py --inject-outliers
本文件仅保留作为历史参考，不再维护。
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import cvxpy as cp
from channel import pilot_toeplitz
from sdp_utils import _toeplitz_constraints
from config import fs, Ts, nt, m0, p0, paths, pilot_length, H_true

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# ========== 导频生成器（参数从 config 导入） ==========
generators = [
    # ('LFM', lambda: generate_lfm(fs, pilot_length / fs, 1.0, 2.0)),
    ('Gaussian', lambda: (np.random.randn(pilot_length) + 1j * np.random.randn(pilot_length)) / np.sqrt(2)),
    ('QPSK', lambda: np.random.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], size=pilot_length) / np.sqrt(2)),
]


def solve_sdp(X_mat, y, m0, nt):
    """求解原子范数最小化 SDP（已从 test_random_pilot.py 合并，保留供参考）。"""
    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    z = cp.Variable(nt, complex=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)
    y_con = (y == cp.diag(X_mat.conj() @ H))
    constraints.append(y_con)
    constraints.append(cp.bmat([[Toep_z, H.H], [H, W]]) >> 0)

    objective = cp.Minimize(cp.real(z[0]) / 2 + cp.trace(W) / 2)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver='SCS', eps=1e-8, max_iters=50000, verbose=False)

    if problem.status not in ['optimal', 'optimal_inaccurate'] or H.value is None:
        print(f"  求解失败，状态：{problem.status}")
        return None
    return H.value, Toep_z.value, y_con.dual_value


if __name__ == '__main__':
    print("[DEPRECATED] 请使用: python test_random_pilot.py --inject-outliers")
    best = None
    for name, gen in generators:
        np.random.seed(42)
        pilot_signal = gen()
        X_mat = pilot_toeplitz(pilot_signal, m0, return_valid=True)
        y = np.diag(X_mat.conj() @ H_true).copy()
        y[5] += 5.0 + 3.0j
        y[15] += -4.0 + 2.0j

        result = solve_sdp(X_mat, y, m0, nt)
        if result is None:
            continue
        H_est, Toep_z_val, lambda_dual = result
        error_H = np.linalg.norm(H_est - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
        eig_vals = np.linalg.eigvalsh(Toep_z_val)
        rank_est = np.sum(eig_vals > 1e-6)
        rank_ok = rank_est <= len(paths)
        print(f"[{name}] H误差: {error_H:.6f}, Toep秩估计: {rank_est}")
        if error_H < 0.1 and rank_ok and (best is None or error_H < best['error_H']):
            best = {'pilot_name': name, 'error_H': error_H, 'H_est': H_est,
                    'lambda_dual': lambda_dual, 'Toep_z': Toep_z_val, 'X_mat': X_mat, 'y': y}

    if best:
        print(f"\n最优导频: {best['pilot_name']}, H估计误差: {best['error_H']:.6f}")
    else:
        print("所有导频均未通过校验")
