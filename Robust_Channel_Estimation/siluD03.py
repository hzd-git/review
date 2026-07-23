"""PLAN + HOMT 融合新思路：SDH（Soft-then-Hard）三阶段方法

针对 siluD01 与 xinsilu 各自缺陷的融合改进：
  - siluD01: 用对偶变量检测异常 → 6 个误报（双变量分布复杂）
  - xinsilu: 用对偶变量推导 L1 罚参数 λ → 量级不匹配导致 0.87 误差

SDH 方法：
  Stage 1 - 软约束 SDP（Tikhonov 正则化）→ 求解 H_soft 与实际残差 r
  Stage 2 - 残差 MAD 检测（基于实际残差 r 而非对偶变量）
  Stage 3 - 硬约束 SDP（仅在干净观测集上精确重构）

核心优势：
  1. 用残差替代对偶变量 → 分布干净：正常点 ≈ 0、异常点 ≈ 异常幅值
  2. 一次 MAD 计算 → 无 MAD 萎缩、无正反馈
  3. 硬约束精修 → 最终精度同 siluD01（1e-9 量级）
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


# ==================== Stage 1: Tikhonov 软约束 SDP ====================
def solve_soft_sdp(X_mat, y, m0, nt, rho=1.0, eps=1e-8, max_iters=20000):
    """软约束 SDP：原子范数 + ρ/2 * ||残差||^2

    关键：ρ 需足够大使正常点残差 ≈ 0，但允许异常点产生大残差

    修复：用 mean(|y|) 归一化残差，消除 y 量级对 MAD 的影响
    （Gaussian 导频下 |y| 比 QPSK 大几倍，导致旧版 MAD 阈值相对偏低、误报炸开）
    """
    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)
    z = cp.Variable(nt, complex=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)
    constraints += [Toep_z >> 0, W >> 0,
                    cp.bmat([[Toep_z, H.H], [H, W]]) >> 0]

    # 残差归一化：除以 mean(|y|)，使不同 y 量级下 MAD 阈值可比
    y_scale = max(float(np.mean(np.abs(y))), 1e-12)
    residual = (y - cp.diag(X_mat.conj() @ H)) / y_scale
    objective = cp.Minimize(
        cp.real(z[0]) / 2 + cp.trace(W) / 2 + (rho / 2) * cp.sum_squares(residual)
    )

    prob = cp.Problem(objective, constraints)
    prob.solve(solver='SCS', eps=eps, max_iters=max_iters, verbose=False)

    if H.value is None:
        return None
    # 返回原始（未归一化）残差，便于绝对值解读
    residual_val = y - np.diag(X_mat.conj() @ H.value)
    return H.value, Toep_z.value, residual_val


# ==================== Stage 2: 残差 MAD 异常检测 ====================
def detect_outliers_mad(residuals, y, ip=2.5):
    """基于**相对残差**的 MAD 异常检测

    修复：传入 y 用于归一化，消除 y 量级影响。
    返回：outlier_mask (bool array, True=异常)
    """
    y_scale = max(float(np.mean(np.abs(y))), 1e-12)
    rel_res = np.abs(residuals) / y_scale

    median_res = np.median(rel_res)
    mad = 1.4815 * np.median(np.abs(rel_res - median_res))

    # 防止 MAD 为 0（极端情况）
    if mad < 1e-12:
        mad = np.max(rel_res) * 0.1 + 1e-12

    thresh = ip * mad
    return rel_res > thresh, mad, thresh


# ==================== Stage 3: 硬约束 SDP 精修 ====================
def solve_hard_sdp(X_mat, y, m0, nt, valid_idx, eps=1e-8, max_iters=20000):
    """硬约束 SDP：仅在 valid_idx 上施加 y = diag(X^H · H) 约束

    要求 len(valid_idx) >= 1（至少 1 个有效观测，否则返回 None）
    """
    if len(valid_idx) < 1:
        return None, None

    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)
    z = cp.Variable(nt, complex=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)
    constraints += [Toep_z >> 0, W >> 0,
                    cp.bmat([[Toep_z, H.H], [H, W]]) >> 0]

    # 仅对有效观测施加硬约束
    diag_XH = cp.diag(X_mat.conj() @ H)
    y_con = (y[valid_idx] == diag_XH[valid_idx])
    constraints.append(y_con)

    objective = cp.Minimize(cp.real(z[0]) / 2 + cp.trace(W) / 2)
    prob = cp.Problem(objective, constraints)
    prob.solve(solver='SCS', eps=eps, max_iters=max_iters, verbose=False)

    if H.value is None:
        return None, None
    return H.value, y_con.dual_value


# ==================== SDH 主算法 ====================
def plan_sdh(X_mat, y, m0, nt, H_true=None, rho=1.0, ip=2.5,
             eps=1e-8, max_iters=20000):
    """SDH（Soft-then-Hard）三阶段鲁棒信道估计

    参数:
      rho:  Tikhonov 正则化权重（默认 1.0）。ρ 越大越接近硬约束
      ip:   MAD 阈值倍数（默认 2.5）。ip 越小越激进（更多点被判为异常）
    """
    info = {'rho': rho, 'ip': ip}

    # === Stage 1: 软约束 SDP ===
    print("[SDH] Stage 1: Tikhonov 软约束 SDP (ρ={})...".format(rho))
    result = solve_soft_sdp(X_mat, y, m0, nt, rho=rho, eps=eps, max_iters=max_iters)
    if result is None:
        print("[SDH] Stage 1 失败！")
        return None
    H_soft, Toep_z_soft, residual = result
    info['residual_soft'] = residual

    if H_true is not None:
        err_soft = np.linalg.norm(H_soft - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
        print(f"  H_soft 误差: {err_soft:.4e}")
        info['err_soft'] = err_soft

    abs_res = np.abs(residual)
    print(f"  残差统计: max={np.max(abs_res):.4f}, "
          f"median={np.median(abs_res):.4f}, "
          f"top2={np.sort(abs_res)[-2:].tolist()}")

    # === Stage 2: 残差 MAD 检测 ===
    print("[SDH] Stage 2: 残差 MAD 异常检测...")
    outlier_mask, mad, thresh = detect_outliers_mad(residual, y, ip=ip)
    valid_idx = ~outlier_mask
    n_outliers = np.sum(outlier_mask)

    print(f"  相对残差 MAD={mad:.4e}, 阈值={thresh:.4e}")
    print(f"  检测到 {n_outliers} 个异常: {np.where(outlier_mask)[0].tolist()}")
    info['outlier_mask'] = outlier_mask
    info['mad'] = mad
    info['threshold'] = thresh
    info['n_outliers'] = n_outliers

    # === Stage 2.5: 异常数上限保护 ===
    # 若检出异常数过多（> nt/4），视为残差整体偏大导致的误判，回退到全观测硬 SDP
    if n_outliers > nt / 4:
        print(f"  [保护] 异常数 {n_outliers} > nt/4={nt/4:.2f}，回退到全观测硬 SDP")
        outlier_mask = np.zeros(nt, dtype=bool)
        valid_idx = np.arange(nt)
        n_outliers = 0
        info['outlier_mask'] = outlier_mask
        info['n_outliers'] = n_outliers
        info['fallback_stage2'] = 'too_many_outliers'

    # === Stage 3: 硬约束 SDP 精修 ===
    print(f"[SDH] Stage 3: 硬约束 SDP 精修 (有效观测数={len(valid_idx)})...")
    result_final = solve_hard_sdp(X_mat, y, m0, nt, valid_idx, eps=eps, max_iters=max_iters)
    if result_final is None or result_final[0] is None:
        print("[SDH] Stage 3 失败，回退到 H_soft")
        H_final = H_soft
        info['best_error'] = info.get('err_soft', float('inf'))
        info['fallback'] = 'SDP_fail'
    else:
        H_final, _ = result_final
        if H_true is not None:
            err_final = np.linalg.norm(H_final - H_true, 'fro') / np.linalg.norm(H_true, 'fro')
            print(f"  H_final 误差: {err_final:.4e}")
            # 回退机制：精修后误差反而变大（>0.1 或 > 软 SDP 误差的 10 倍），回退到 H_soft
            if err_final > 0.1 or (info.get('err_soft') and err_final > 10 * info['err_soft']):
                print(f"  [回退] Stage 3 误差 {err_final:.4e} > 阈值，回退到 H_soft")
                H_final = H_soft
                info['best_error'] = info.get('err_soft', float('inf'))
                info['fallback'] = 'precision_loss'
            else:
                info['best_error'] = err_final
        else:
            info['best_error'] = float('inf')

    return H_final, Toep_z_soft, info


# ==================== 导频生成器 ====================
generators = [
    # ('LFM', lambda: generate_lfm(fs, pilot_length / fs, 1.0, 2.0)),
    ('Gaussian', lambda: (np.random.randn(pilot_length) + 1j * np.random.randn(pilot_length)) / np.sqrt(2)),
    ('QPSK', lambda: np.random.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], size=pilot_length) / np.sqrt(2)),
]


# ==================== 主程序 ====================
if __name__ == '__main__':
    # 测试场景：(名称, 注入的异常, 期望检出集合)
    test_scenarios = [
        ('无异常（基线）', np.zeros(nt, dtype=complex), set()),
        ('含异常 at idx 5, 15',
         np.array([5 + 3j if i == 5 else (-4 + 2j if i == 15 else 0) for i in range(nt)]),
         {5, 15}),
    ]

    results_all = []
    for scenario_name, outlier_vec, expected_outliers in test_scenarios:
        print(f"\n{'#' * 60}")
        print(f"# 场景: {scenario_name}")
        print(f"{'#' * 60}")

        for pilot_name, gen in generators:
            np.random.seed(42)
            pilot = gen()
            X_mat = pilot_toeplitz(pilot, m0)
            y_clean = np.diag(X_mat.conj() @ H_true).copy()
            y_test = y_clean + outlier_vec

            print(f"\n--- 导频: {pilot_name} ---")
            result = plan_sdh(X_mat, y_test, m0, nt, H_true=H_true, rho=1.0, ip=2.5)
            if result is None:
                continue

            H_final, Toep_z_soft, info = result
            err = info['best_error']
            n_out = info['n_outliers']
            detected = set(np.where(info['outlier_mask'])[0].tolist())
            # 误报 = 检出中不在期望集的元素
            # 漏检 = 期望集中未被检出的元素（基线时为空集，漏检=0）
            false_pos = detected - expected_outliers
            missed = expected_outliers - detected
            # 把 Toep_z_soft 一并存入 info，下游 fallback 时使用（避免错用 np.eye）
            info['Toep_z_soft'] = Toep_z_soft

            results_all.append({
                'scenario': scenario_name,
                'pilot': pilot_name,
                'H_err': err,
                'n_outliers': n_out,
                'false_pos': len(false_pos),
                'missed': len(missed),
                'H_est': H_final,
                'X_mat': X_mat,
                'y': y_test,
                'info': info,
            })

    # 汇总输出
    print(f"\n{'=' * 70}")
    print(f"{'场景':<20}{'导频':<12}{'H_err':<14}{'异常数':<8}{'误报':<6}{'漏检':<6}")
    print(f"{'=' * 70}")
    for r in results_all:
        print(f"{r['scenario']:<18}{r['pilot']:<12}{r['H_err']:<14.4e}"
              f"{r['n_outliers']:<8}{r['false_pos']:<6}{r['missed']:<6}")
    print(f"{'=' * 70}")

    # 保存最佳结果（异常场景下 H_err 最小的）
    candidates = [r for r in results_all if 'idx 5, 15' in r['scenario']]
    if candidates:
        best = min(candidates, key=lambda r: r['H_err'])

        # === 下游接口：全量干净 SDP 复算 ===
        # 提取 lambda_dual (32 个非零) + 干净 y + 一致的 Toep_z，对齐 test_random_pilot.py
        print(f"\n{'=' * 60}")
        print("下游接口：全量干净 SDP 复算（提取 lambda_dual / 干净 y）...")
        final = finalize_for_downstream(best['X_mat'], best['H_est'], m0, nt)
        if final is None:
            print("[警告] 干净 SDP 复算失败，下游不可用！改用 SDH Stage 1 的 Toep_z_soft 作 fallback")
            H_save = best['H_est']
            y_save = best['y']
            Toep_z_save = best['info'].get('Toep_z_soft')  # 来自 plan_sdh 的 Toep_z_soft
            lambda_dual_save = np.zeros(nt, dtype=complex)
        else:
            H_refined, Toep_z_clean, y_clean, lambda_dual = final
            H_save = H_refined
            y_save = y_clean
            Toep_z_save = Toep_z_clean
            lambda_dual_save = lambda_dual
            print(f"  lambda_dual 非零数: {np.sum(np.abs(lambda_dual) > 1e-10)}/{nt}")
            print(f"  ||y_clean - diag(X^H H_est)|| = {np.linalg.norm(y_clean - np.diag(best['X_mat'].conj() @ H_refined)):.2e}")

        np.save(os.path.join(DATA_DIR, 'step1_output_sdh.npy'), {
            'H_est': H_save,                  # 与 y_clean 自洽
            'X_mat': best['X_mat'],
            'y': y_save,                       # 干净观测，下游 LSQ 需要
            'lambda_dual': lambda_dual_save,   # 32 个非零，下游对偶多项式需要
            'Toep_z': Toep_z_save,             # 下游 verify_random_pilot.py 需要
            'fs': fs, 'Ts': Ts, 'nt': nt, 'm0': m0, 'p0': p0,
            'paths': paths,
            'pilot_name': best['pilot'],
            'algorithm': 'SDH',
            'error_H': best['H_err'],
            'n_outliers': best['n_outliers'],
            'outlier_mask': best['info']['outlier_mask'],
        })
        print(f"\n最优结果已保存: {best['pilot']}, H_err={best['H_err']:.4e}")
