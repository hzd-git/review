"""SDP 求解公共工具模块。

提供：
  - _toeplitz_constraints(): Hermitian Toeplitz 约束构造
  - finalize_for_downstream(): 下游全量干净 SDP 复算（提取 lambda_dual/干净 y/Toep_z）

来源：从 siluD01.py 和 siluD03.py 中提取合并，消除代码重复。
"""

import numpy as np
import cvxpy as cp


def _toeplitz_constraints(Toep_z, z, nt):
    """构造 Hermitian Toeplitz 约束：第一列为 z。

    复用于 solve_sdp、solve_soft_sdp、solve_hard_sdp、finalize_for_downstream。
    与 test_random_pilot.py 中的内联实现逐行等价。

    参数:
        Toep_z: cp.Variable((nt, nt), hermitian=True)
        z:      cp.Variable(nt, complex=True)
        nt:     观测点数

    返回:
        constraints: list of cp.Constraint
    """
    constraints = [cp.imag(z[0]) == 0]
    for k in range(nt):
        diag_mask = np.diag(np.ones(nt - k, dtype=bool), k=-k)
        if k == 0:
            constraints.append(Toep_z[diag_mask] == z[0])
        else:
            # 下对角线为 z[k]，上对角线由 Hermitian 自动补共轭
            constraints.append(Toep_z[diag_mask] == z[k])
    return constraints


def finalize_for_downstream(X_mat, H_est, m0, nt, eps=1e-8, max_iters=20000):
    """下游全量干净 SDP 复算。

    算法后续为 verify_random_pilot.py -> plan_step4.py -> plan_step4b.py -> plan_step5.py。
    下游要求 step1 输出同时具备：
      1) lambda_dual (nt,) — 32 个分量全部非零，用于构造对偶多项式 Q(ν)
      2) Toep_z (nt, nt) — 校验原子范数 Toeplitz 矩阵的秩
      3) y (nt,) — 干净观测 y = diag(X^H · H_est)，喂给 plan_step4 的 LSQ
      4) H_est (m0, nt) — 最终信道估计

    由于鲁棒算法（HOMT/SDH）的迭代 SDP 仅在 valid_idx 上施加约束、dual_var 在异常
    观测上为 0、y 仍含人为异常，故在保存前用 H_est 反推干净 y、再做一次全量硬约束
    SDP，提取完整的 lambda_dual 与 Toep_z，对齐 test_random_pilot.py 的输出契约。

    此处硬约束 y_clean = diag(X^H · H) 已唯一确定 H，故目标函数的形式不影响解。

    参数:
        X_mat:    导频托普利茨矩阵 (nt, m0)
        H_est:    鲁棒算法得到的信道估计 (m0, nt)
        m0:       最大时延抽头数
        nt:       观测点数
        eps:      SCS 求解器精度
        max_iters:SCS 最大迭代次数

    返回:
        (H_refined, Toep_z_clean, y_clean, lambda_dual) or None（求解失败时）
    """
    y_clean = np.diag(X_mat.conj() @ H_est)

    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)
    z = cp.Variable(nt, complex=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)
    constraints += [Toep_z >> 0, W >> 0,
                    cp.bmat([[Toep_z, H.H], [H, W]]) >> 0]

    # 全量硬约束：32 个干净观测全部参与，保证 lambda_dual 完整
    y_con = (y_clean == cp.diag(X_mat.conj() @ H))
    constraints.append(y_con)

    prob = cp.Problem(cp.Minimize(cp.real(z[0]) / 2 + cp.trace(W) / 2), constraints)
    prob.solve(solver='SCS', eps=eps, max_iters=max_iters, verbose=False)

    if H.value is None or y_con.dual_value is None \
            or prob.status not in ('optimal', 'optimal_inaccurate'):
        return None

    lambda_dual = np.array(y_con.dual_value).flatten().astype(complex)
    return H.value, Toep_z.value, y_clean, lambda_dual
