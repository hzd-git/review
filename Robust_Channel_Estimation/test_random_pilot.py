import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import cvxpy as cp
from channel import pilot_toeplitz
from sdp_utils import _toeplitz_constraints
from config import fs, Ts, nt, m0, paths, pilot_length, H_true

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


# ========== 1. 导频生成器（参数从 config 导入） ==========
generators = [
    # ('LFM', lambda: generate_lfm(fs, pilot_length / fs, 1.0, 2.0)),
    ('Gaussian', lambda: (np.random.randn(pilot_length) + 1j * np.random.randn(pilot_length)) / np.sqrt(2)),
    ('QPSK', lambda: np.random.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], size=pilot_length) / np.sqrt(2)),
]


# ========== 2. SDP 求解函数（PLAN Step 1） ==========
def solve_sdp(X_mat, y, m0, nt):
    """
    求解原子范数最小化半定规划，对齐论文命题1与式(32)
    min ||H||_A   s.t. y = Π(H)
    """
    assert X_mat.shape == (nt, m0), f"导频矩阵维度错误：期望 ({nt},{m0})，实际 {X_mat.shape}"
    assert len(y) == nt, f"观测向量长度错误：期望 {nt}，实际 {len(y)}"

    # 优化变量
    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    z = cp.Variable(nt, complex=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)

    # 约束3：无噪声测量方程（复内积对齐论文矩阵内积定义）
    y_con = (y == cp.diag(X_mat.conj() @ H))
    constraints.append(y_con)

    # 约束4：分块半正定（已蕴含子块半正定，无需额外约束）
    constraints.append(cp.bmat([[Toep_z, H.H], [H, W]]) >> 0)

    # 目标函数：化简自论文式(33)
    objective = cp.Minimize(cp.real(z[0]) / 2 + cp.trace(W) / 2)

    # 求解
    problem = cp.Problem(objective, constraints)
    problem.solve(solver='SCS', eps=1e-8, max_iters=50000, verbose=False)

    if problem.status not in ['optimal', 'optimal_inaccurate'] or H.value is None:
        print(f"  求解失败，状态：{problem.status}")
        return None

    return H.value, Toep_z.value, y_con.dual_value


# ========== 3. 遍历导频，选择最优结果 ==========
# 支持命令行参数：python test_random_pilot.py --inject-outliers 注入异常值
if __name__ == '__main__':
    inject_outliers = '--inject-outliers' in sys.argv
    if inject_outliers:
        print("[INFO] 注入人为异常值: y[5]+=(5+3j), y[15]+=(-4+2j)")

    best = None
    for name, gen in generators:
        np.random.seed(42)
        pilot_signal = gen()
        assert len(pilot_signal) == pilot_length

        X_mat = pilot_toeplitz(pilot_signal, m0, return_valid=True)
        assert X_mat.shape == (nt, m0)

        y = np.diag(X_mat.conj() @ H_true).copy()

        if inject_outliers:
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

        if error_H >= 0.1 or not rank_ok:
            continue
        if best is None or error_H < best['error_H']:
            best = {
                'pilot_name': name, 'error_H': error_H,
                'H_est': H_est, 'lambda_dual': lambda_dual,
                'Toep_z': Toep_z_val, 'X_mat': X_mat, 'y': y
            }

    # ========== 4. 保存结果 ==========
    if best:
        print(f"\n最优导频: {best['pilot_name']}, H估计误差: {best['error_H']:.6f}")
        save_data = {
            **best, 'fs': fs, 'Ts': Ts, 'nt': nt, 'm0': m0,
            'p0': len(paths), 'paths': paths, 'pilot_type': 'random'
        }
        out_file = 'step1_output_random_outlier.npy' if inject_outliers else 'step1_output_random.npy'
        np.save(os.path.join(DATA_DIR, out_file), save_data)
        print(f"结果已保存至 {out_file}")
    else:
        print("所有导频均未通过校验，请检查参数或求解器设置")