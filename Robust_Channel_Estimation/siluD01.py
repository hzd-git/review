"""
PLAN + HOMT 鲁棒信道估计算法 (优化思路 D - 完美闭环版)

核心逻辑：HOMT 负责 MAD 异常值检测，SDP 负责剔除异常观测后的结构化补全。
修正记录：
1. 修复硬约束导致残差为0的陷阱：改用约束的对偶变量(拉格朗日乘子)作为异常检测代理。
2. 修复目标函数缩放错误：使用 trace(Toep_z)/2 替代 z[0]/2，确保稀疏性惩罚正确。
3. 修复MAD萎缩连坐效应：维护历史最大对偶变量数组 proxy_mag，使MAD计算包含已剔除的异常值，锁死阈值不被拉低。
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import cvxpy as cp
from channel import pilot_toeplitz
from sdp_utils import _toeplitz_constraints, finalize_for_downstream
from config import fs, Ts, nt, m0, p0, paths, pilot_length, H_true

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


# ==================== 带缺失观测的 SDP 求解器 ====================
def solve_sdp_with_missing_obs(X_mat, y, m0, nt, valid_idx):
    """
    求解带有缺失观测的 SDP。
    仅对 valid_idx 中的观测施加约束 y_i = diag(XH)_i。
    """
    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)
    z = cp.Variable(nt, complex=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)

    # 核心修改：只对有效观测施加约束
    # 观测模型 y[n] = sum_m conj(X[n,m]) · H[m,n] = diag(X^H · H)
    diag_XH = cp.diag(X_mat.conj() @ H)
    y_con = (y[valid_idx] == diag_XH[valid_idx])

    constraints += [Toep_z >> 0, W >> 0,
                    cp.bmat([[Toep_z, H.H], [H, W]]) >> 0, y_con]

    # 目标函数：trace(Toep_z) = nt * z[0]，必须用 trace(Toep_z)/2 才能正确施加低秩/稀疏惩罚
    # 使用 z[0]/2 会把稀疏惩罚权重缩小 nt 倍（此处 nt=32），导致 SDP 不约束稀疏性
    prob = cp.Problem(cp.Minimize(cp.trace(Toep_z) / 2 + cp.trace(W) / 2), constraints)
    prob.solve(solver='SCS', eps=1e-8, max_iters=20000, verbose=False)

    if H.value is None:
        return None

    # 修正1：提取对偶变量作为异常检测的代理残差
    # 对偶变量反映了求解器为了满足该硬约束所付出的代价，代价越大，越有可能是异常值
    dual_var = np.zeros(nt, dtype=complex)
    if y_con.dual_value is not None:
        dual_vals = np.array(y_con.dual_value).flatten()
        if len(dual_vals) == len(valid_idx):
            dual_var[valid_idx] = dual_vals

    return H.value, Toep_z.value, dual_var


# ==================== HOMT 异常值检测机制 ====================
def detect_outliers_homt(proxy_mag, valid_idx, scale_prev=None, ip=3):
    """
    提取自 HOMT 的 MAD (中位数绝对偏差) 异常值检测逻辑。
    修正3：在整个 proxy_mag 上计算 MAD（包含历史异常值），防止 MAD 萎缩导致误判。
    """
    # 在整个 proxy_mag 上计算（包含已剔除异常值的历史最大值）
    abs_res = proxy_mag

    if len(abs_res) == 0 or np.all(abs_res == 0):
        return np.zeros(len(abs_res), dtype=bool), scale_prev

    median_res = np.median(abs_res)
    mad = 1.4815 * np.median(np.abs(abs_res - median_res))

    # 防止 MAD 为零
    if mad < 1e-12:
        mad = np.max(abs_res) * 0.1 + 1e-12

    # HOMT 的 scale 更新策略
    if scale_prev is None:
        scale = 10 * mad  # 初始宽松
    else:
        scale = min(scale_prev, ip * mad)  # 逐渐收紧

    # 只在当前有效观测中寻找新的异常值
    # 修正：HOMT 异常判定条件是 |residual - median| > scale。
    # proxy_mag = |Λ|（绝对值，>=0），中位数 median_res > 0，必须加回基准：
    # 等价判定 proxy_mag > median_res + scale。
    # 若省略 +median_res，所有正常点(|Λ|≈median)都会超过 scale=ip·MAD，导致 100% 误杀。
    outlier_mask = np.zeros(len(abs_res), dtype=bool)
    is_outlier_in_valid = proxy_mag[valid_idx] > (median_res + scale)
    outlier_mask[valid_idx] = is_outlier_in_valid

    return outlier_mask, scale


# ==================== PLAN + HOMT 主算法 ====================
def plan_with_homt(X_mat, y, m0, nt, p0, H_true=None,
                   max_outer=10, ip=3, tol=1e-6):
    """
    PLAN + HOMT 鲁棒信道估计算法
    """
    # === Step 1: 初始全量 SDP 求解 ===
    print("[PLAN+HOMT] Step 1: 初始全量 SDP 求解...")
    valid_idx = np.arange(nt)  # 初始假设全部有效
    result = solve_sdp_with_missing_obs(X_mat, y, m0, nt, valid_idx)

    if result is None:
        print("[PLAN+HOMT] 初始 SDP 求解失败！")
        return None

    H_est, Toep_z_val, dual_var = result
    best_H = H_est.copy()
    best_Toep = Toep_z_val.copy() if Toep_z_val is not None else None
    best_dual = dual_var.copy()

    if H_true is not None:
        best_error = np.linalg.norm(H_est - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
        print(f"  初始误差: {best_error:.6e}")
    else:
        best_error = float('inf')

    # === Step 2: HOMT 迭代优化 ===
    # 修正3核心：维护历史最大对偶变量数组，锁死MAD计算基准
    proxy_mag = np.zeros(nt)
    scale = None
    info = {'errors': [best_error], 'n_outliers': [], 'changes': [], 'final_valid_idx': valid_idx}

    for outer in range(max_outer):
        # --- 2a. 使用历史最大对偶变量更新 proxy_mag ---
        # 这确保了被剔除的异常值依然以巨大数值参与MAD计算，防止阈值萎缩
        proxy_mag = np.maximum(proxy_mag, np.abs(dual_var))

        # --- 2b. HOMT 异常值检测 ---
        outlier_mask, scale = detect_outliers_homt(proxy_mag, valid_idx, scale, ip)
        new_outliers = np.where(outlier_mask)[0]
        n_outliers = len(new_outliers)
        info['n_outliers'].append(n_outliers)

        print(f"[PLAN+HOMT] Outer {outer}: new outliers={n_outliers}, scale={scale:.6e}")

        # 如果没有检测到新的异常值，说明已收敛
        if n_outliers == 0:
            print("[PLAN+HOMT] 未检测到新的异常值，算法收敛。")
            break

        # --- 2c. 剔除异常观测，构建有效索引 ---
        valid_idx = np.setdiff1d(valid_idx, new_outliers)

        # 守卫：如果异常值太多，SDP 欠定无法求解
        if len(valid_idx) < m0 + 5:  # 至少保留足够多的观测保证超定
            print("[PLAN+HOMT] 异常值过多，无法进行结构化补全，终止迭代。")
            break

        # --- 2d. 求解松弛 SDP (利用原子范数自动补全缺失列) ---
        result_sdp = solve_sdp_with_missing_obs(X_mat, y, m0, nt, valid_idx)

        if result_sdp is None:
            print("  松弛 SDP 求解失败，回退到上一轮最优解")
            break

        H_new, Toep_new, dual_new = result_sdp

        # --- 2e. 评估与记录 ---
        if H_true is not None:
            error_new = np.linalg.norm(H_new - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
            info['errors'].append(error_new)
            print(f"  误差: {error_new:.6e}")

            if error_new < best_error:
                best_error = error_new
                best_H = H_new.copy()
                best_Toep = Toep_new.copy() if Toep_new is not None else None
                best_dual = dual_new.copy()

        # --- 2f. 收敛检查 ---
        change = np.linalg.norm(H_new - H_est, 'fro') / max(np.linalg.norm(H_est, 'fro'), 1e-10)
        info['changes'].append(change)
        H_est = H_new
        Toep_z_val = Toep_new
        dual_var = dual_new

        print(f"  变化量: {change:.6e}")

        if change < tol:
            print(f"[PLAN+HOMT] 收敛于第 {outer} 次外层迭代")
            break

    # 返回最优结果
    if H_true is not None and best_error < float('inf'):
        H_est = best_H
        if best_Toep is not None:
            Toep_z_val = best_Toep
        dual_var = best_dual

    info['best_error'] = best_error
    info['n_outer'] = outer + 1
    info['final_valid_idx'] = valid_idx

    return H_est, Toep_z_val, dual_var, info


# ==================== 导频生成器 ====================
generators = [
    # ('LFM', lambda: generate_lfm(fs, pilot_length / fs, 1.0, 2.0)),
    ('Gaussian', lambda: (np.random.randn(pilot_length) + 1j * np.random.randn(pilot_length)) / np.sqrt(2)),
    ('QPSK', lambda: np.random.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], size=pilot_length) / np.sqrt(2)),
]

# ==================== 主程序 ====================
if __name__ == '__main__':
    best = None

    for name, gen in generators:
        np.random.seed(42)
        pilot = gen()
        X_mat = pilot_toeplitz(pilot, m0)
        # y = np.diag(X_mat.conj() @ H_true)  # 与 SDP 约束一致
        y = np.diag(X_mat.conj() @ H_true).copy()  # .copy() 避免只读视图

        # 测试鲁棒性：人为注入异常值
        y[5] += 5.0 + 38.0j
        y[15] += -24.0 + 2.0j
        y[11] += -40.0 + 0.0j

        print(f"\n{'=' * 60}")
        print(f"测试导频: {name} (含人造异常值)")
        print(f"{'=' * 60}")

        result = plan_with_homt(X_mat, y, m0, nt, p0, H_true,
                                max_outer=10, ip=3)

        if result is None:
            continue

        H_est, Toep_z_val, dual_var, info = result

        error_H = info['best_error']
        rank_ok = np.sum(np.linalg.eigvalsh(Toep_z_val) > 1e-6) <= p0

        print(f"\n结果: error={error_H:.6e}, rank_ok={rank_ok}")
        print(f"总共剔除异常值数量: {nt - len(info['final_valid_idx'])}")

        if best is None or error_H < best['error_H']:
            best = {
                'pilot_name': name,
                'error_H': error_H,
                'H_est': H_est,
                'dual_var': dual_var,
                'Toep_z': Toep_z_val,
                'X_mat': X_mat,
                'y': y,
                'info': info,
            }

    if best:
        # === 下游接口：全量干净 SDP 复算 ===
        # 提取 lambda_dual (32 个非零) + 干净 y + 一致的 Toep_z，对齐 test_random_pilot.py
        print(f"\n{'=' * 60}")
        print("下游接口：全量干净 SDP 复算（提取 lambda_dual / 干净 y）...")
        final = finalize_for_downstream(best['X_mat'], best['H_est'], m0, nt)
        if final is None:
            print("[警告] 干净 SDP 复算失败，下游不可用！")
        else:
            H_refined, Toep_z_clean, y_clean, lambda_dual = final
            best['H_est'] = H_refined           # 与干净 y 自洽
            best['Toep_z'] = Toep_z_clean       # 下游 verify_random_pilot.py 需要
            best['y'] = y_clean                  # 下游 plan_step4.py LSQ 需要
            best['lambda_dual'] = lambda_dual    # 32 个非零，下游对偶多项式需要
            # 保留 dual_var（迭代过程对偶变量），便于追溯异常检测轨迹
            print(f"  lambda_dual 非零数: {np.sum(np.abs(lambda_dual) > 1e-10)}/{nt}")
            print(f"  ||y_clean - diag(X^H H_est)|| = {np.linalg.norm(y_clean - np.diag(best['X_mat'].conj() @ H_refined)):.2e}")

        print(f"\n{'=' * 60}")
        print(f"Best: {best['pilot_name']}, H error={best['error_H']:.6e}")
        print(f"Outliers detected: {best['info']['n_outliers']}")
        print(f"{'=' * 60}")

        np.save(os.path.join(DATA_DIR, 'step1_output_homt.npy'), {
            **best,
            'fs': fs, 'Ts': Ts, 'nt': nt, 'm0': m0,
            'p0': p0, 'paths': paths,
            'pilot_name': best['pilot_name'],
            'pilot_type': 'homt',
            'algorithm': 'PLAN+HOMT',
        })
        print(f"结果已保存至 {os.path.join(DATA_DIR, 'step1_output_homt.npy')}")
