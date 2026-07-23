"""
对比 test_random_pilot.py / siluD01.py / siluD03.py 三个脚本生成的 H 估计结果。
1) 以 3x5 子矩阵形式并列显示（取每张 H 的前 5 列）
2) 打印 siluD01 与 siluD03 输出矩阵的数值秩
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import fs, T, Ts, nt, m0, paths, H_true

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# ==================== 载入三份已保存的结果 ====================
d_random = np.load(os.path.join(DATA_DIR, 'step1_output_random.npy'), allow_pickle=True).item()
d_homt = np.load(os.path.join(DATA_DIR, 'step1_output_homt.npy'), allow_pickle=True).item()
d_sdh = np.load(os.path.join(DATA_DIR, 'step1_output_sdh.npy'), allow_pickle=True).item()

H_random = d_random['H_est']
H_homt = d_homt['H_est']
H_sdh = d_sdh['H_est']

# ==================== 格式化 3x5 子矩阵为字符串 ====================
def fmt_mat(M, n_cols=5):
    """将 3xN 复数矩阵前 n_cols 列格式化为表格字符串。"""
    lines = []
    for i in range(M.shape[0]):
        cells = []
        for j in range(n_cols):
            v = M[i, j]
            cells.append(f"{v.real:+.4f}{v.imag:+.4f}j")
        lines.append("  [" + ", ".join(cells) + "]")
    return "\n".join(lines)


# ==================== 数值秩（基于 SVD，阈值 1e-6） ====================
def numerical_rank(M, tol=1e-6):
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > tol)), s


# ==================== 打印结果 ====================
if __name__ == '__main__':
    print("=" * 78)
    print("                test_random_pilot / siluD01 / siluD03  对比报告")
    print("=" * 78)

    print("\n[公共参数] fs={}, T={}, Ts={}, nt={}, m0={}, p0={}".format(fs, T, Ts, nt, m0, len(paths)))
    print("  paths = [eta=1+0j,tau=0,nu=1.8],  [eta=0.6+0.1j,tau=0.5,nu=-1.8]")

    print("\n[各脚本输出矩阵规模] 均为 (m0={}, nt={}) = (3, 32) 的复数矩阵".format(m0, nt))

    # ====== 1) 3x5 子矩阵对比（H_true 与三种估计的前 5 列） ======
    print("\n" + "-" * 78)
    print("【1】 3x5 子矩阵对比（取各 H_est 的前 5 列，对应观测时刻 n=0..4）")
    print("-" * 78)

    print("\nH_true           (基准):")
    print(fmt_mat(H_true))

    print("\nH_est_random     [test_random_pilot.py, pilot={},  无异常]   err={:.3e}".format(
        d_random.get('pilot_name', '?'), d_random['error_H']))
    print(fmt_mat(H_random))

    print("\nH_est_homt       [siluD01.py,           pilot={}, idx 5,15 注入]  err={:.3e}".format(
        d_homt.get('pilot_name', '?'), d_homt['error_H']))
    print(fmt_mat(H_homt))

    print("\nH_est_sdh        [siluD03.py,           pilot={}, idx 5,15 注入]  err={:.3e}".format(
        d_sdh.get('pilot_name', '?'), d_sdh['error_H']))
    print(fmt_mat(H_sdh))

    # ====== 2) 数值秩 ======
    print("\n" + "-" * 78)
    print("【2】 siluD01 / siluD03 输出 H_est 的数值秩 (SVD, 阈值 1e-6)")
    print("-" * 78)

    for label, M in [("siluD01 (PLAN+HOMT)", H_homt), ("siluD03 (SDH)", H_sdh)]:
        r, s = numerical_rank(M, tol=1e-6)
        r_strict, _ = numerical_rank(M, tol=1e-9)
        r_phys = len(paths)
        print(f"\n{label}:")
        print(f"  H_est.shape        = {M.shape}")
        print(f"  singular values    = {np.array2string(s, precision=4, separator=', ')}")
        print(f"  rank(tol=1e-6)     = {r}    (理论: p0={r_phys})")
        print(f"  rank(tol=1e-9)     = {r_strict}    (更严格阈值)")
        print(f"  秩是否符合物理预期 (={r_phys}): {r == r_phys}")

    # ====== 3) 误差与异常处理信息汇总 ======
    print("\n" + "-" * 78)
    print("【3】 关键指标汇总")
    print("-" * 78)

    print(f"{'脚本':<22}{'H_err':<14}{'#有效观测':<12}{'#异常':<8}{'备注'}")
    print(f"{'-'*22}{'-'*14}{'-'*12}{'-'*8}{'-'*20}")
    print(f"{'test_random_pilot':<22}{d_random['error_H']:<14.3e}{nt:<12}{0:<8}{'无异常基线'}")
    print(f"{'siluD01 (HOMT)':<22}{d_homt['error_H']:<14.3e}"
          f"{len(d_homt['info']['final_valid_idx']):<12}{nt-len(d_homt['info']['final_valid_idx']):<8}"
          f"{'迭代式 MAD'}")
    print(f"{'siluD03 (SDH)':<22}{d_sdh['error_H']:<14.3e}"
          f"{nt-int(d_sdh['n_outliers']):<12}{int(d_sdh['n_outliers']):<8}"
          f"{'残差 MAD, 一次检测'}")

    print("=" * 78)
