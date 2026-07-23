"""
展示完整流水线所有 .npy 输出的内容，含详细注释

覆盖文件（按流水线顺序）：
  [1] data/step1_output_random.npy   test_random_pilot.py     基线 H 估计
  [2] data/step1_output_homt.npy     siluD01.py              鲁棒 H 估计 (HOMT)
  [3] data/step1_output_sdh.npy      siluD03.py              鲁棒 H 估计 (SDH)
  [4] data/validation_results.npy    verify_random_pilot.py  对偶条件 + 频率估计
  [5] data/step4_output.npy          plan_step4.py           最小二乘估 α_k
  [6] data/step4b_output.npy         plan_step4b.py          拆 α → (τ, g, η̃)
  [7] data/step5_output.npy          plan_step5.py           H 矩阵重构 + 终验

调用：python core/展示流程输出.py
"""
import os
import numpy as np
from numpy.linalg import svd
from channel import leakage_vector

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


# ==================== 格式化工具 ====================
def fmt_complex_scalar(x, prec=4):
    """单复数 → 'a+bi' 字符串"""
    x = complex(x)
    return f"{x.real:+.{prec}f}{x.imag:+.{prec}f}j"


def show_scalar(name, value, unit='', note=''):
    """显示标量值 + 注释"""
    line = f"  {name:<22} = {value}"
    if unit:
        line += f"  {unit}"
    if note:
        line += f"   # {note}"
    print(line)


def show_array(name, arr, max_rows=8, max_cols=8, note=''):
    """显示数组：自动截断大数组"""
    arr = np.asarray(arr)
    head = f"  {name:<22}  shape={str(arr.shape):<14} dtype={str(arr.dtype):<10}"
    if note:
        head += f"  # {note}"
    print(head)
    if arr.ndim == 0:
        print(f"      value = {arr.item()}")
    elif arr.ndim == 1:
        # 长数组：前 4 + ... + 后 4，避免硬切字符导致复数显示断裂
        if len(arr) > 8:
            head = np.array2string(arr[:4], precision=4, suppress_small=True,
                                   separator=', ')
            tail = np.array2string(arr[-4:], precision=4, suppress_small=True,
                                   separator=', ')
            print(f"      {head}  ...  ({len(arr) - 8} more)  ...  {tail}")
        else:
            s = np.array2string(arr, precision=4, suppress_small=True, separator=', ')
            print(f"      {s}")
    elif arr.ndim == 2:
        r = min(arr.shape[0], max_rows)
        c = min(arr.shape[1], max_cols)
        is_complex = np.iscomplexobj(arr)
        for i in range(r):
            row_strs = []
            for j in range(c):
                if is_complex:
                    row_strs.append(fmt_complex_scalar(arr[i, j]))
                else:
                    row_strs.append(f"{arr[i, j]:+.4f}")
            s = ", ".join(row_strs)
            suffix = f"  ... ({arr.shape[1] - c} more cols)" if c < arr.shape[1] else ""
            print(f"      [{s}]{suffix}")
        if r < arr.shape[0]:
            print(f"      ... ({arr.shape[0] - r} more rows)")


def show_list(name, lst, max_show=6, note=''):
    """显示列表（截断）"""
    head = f"  {name:<22}  len={len(lst):<6}  type={type(lst).__name__}"
    if note:
        head += f"  # {note}"
    print(head)
    if len(lst) == 0:
        print("      []")
    elif len(lst) <= max_show:
        print(f"      {lst}")
    else:
        head_str = np.array2string(np.array(lst[:max_show // 2]),
                                   precision=4, suppress_small=True, separator=', ')
        tail_str = np.array2string(np.array(lst[-max_show // 2:]),
                                   precision=4, suppress_small=True, separator=', ')
        print(f"      first {max_show // 2}: {head_str}")
        print(f"      last  {max_show // 2}: {tail_str}")


def section(title):
    print()
    print("=" * 80)
    print("  " + title)
    print("=" * 80)


def subsection(title):
    print()
    print("-" * 80)
    print("  " + title)
    print("-" * 80)


def show_step1_output(name, label, algo_note):
    """统一显示 step1 三份输出"""
    path = os.path.join(DATA_DIR, f'{name}.npy')
    if not os.path.exists(path):
        print(f"[跳过] {path} 不存在")
        return
    section(f"[Step 1] {name}.npy  -  {label}")
    print(f"  注释：{algo_note}")

    try:
        d = np.load(path, allow_pickle=True).item()
    except Exception as e:
        print(f"  [错误] {path} 加载失败: {e}")
        return

    subsection("H 估计矩阵（H_est）——  m0×nt = 3×32 复数低秩矩阵")
    if 'H_est' in d:
        H = d['H_est']
        show_array("H_est", H, max_rows=3, max_cols=5,
                   note="SDP 估出的信道矩阵 (3 行=3 个延迟抽头, 32 列=32 个观测时刻)")
        s = svd(H, compute_uv=False)
        show_scalar("H_est 奇异值", np.array2string(s, precision=4, separator=', '),
                    note=f"前 2 个应为 O(1)、第 3 个 ~1e-9 噪声级 → rank=2={len(d.get('paths', []))}")
        show_scalar("H_err", d.get('error_H', 'N/A'),
                    note="相对 Frobenius 误差，<1e-6 表示与 H_true 几乎一致")

    if 'lambda_dual' in d:
        subsection("对偶变量（lambda_dual）——  形状 (32,)  全部 32 项应非零")
        show_array("lambda_dual", d['lambda_dual'],
                   note="SDP 拉格朗日乘子，下游构造对偶多项式 Q(ν) 的关键输入")
        nz = np.sum(np.abs(d['lambda_dual']) > 1e-10)
        show_scalar("非零个数", f"{nz}/{len(d['lambda_dual'])}")

    if 'Toep_z' in d:
        try:
            subsection("Toeplitz 矩阵（Toep_z）——  形状 (32, 32)  Hermitian 矩阵")
            T = d['Toep_z']
            show_array("Toep_z", T, max_rows=3, max_cols=3, note="前 3×3 块（完整块过大）")
            eigs = np.linalg.eigvalsh(T)
            rank_est = int(np.sum(eigs > 1e-6))
            show_scalar("Toep_z 特征值",
                        np.array2string(eigs[:5], precision=4, separator=', ') + ", ...",
                        note=f"正特征值个数={rank_est}，应 ≤ p0={len(d.get('paths', []))}")
        except Exception as e:
            print(f"  [警告] Toep_z 解析失败: {type(e).__name__}: {e}")

    subsection("导频与观测")
    if 'X_mat' in d:
        show_array("X_mat", d['X_mat'], max_rows=5, max_cols=3,
                   note="导频 Toeplitz 矩阵 (32×3)：第 n 行是 [x[n], x[n-1], x[n-2]]")
    if 'y' in d:
        y = d['y']
        show_array("y", y, note="干净观测 y[n] = diag(X_mat^H · H_true)[n]，下游 LSQ 输入")
        if 'X_mat' in d and 'H_est' in d:
            y_check = np.diag(d['X_mat'].conj() @ d['H_est'])
            err = np.linalg.norm(y - y_check)
            show_scalar("||y - diag(X^H H_est)||", f"{err:.2e}",
                        note="应 ~1e-11（y 与 H_est 严格自洽）")

    subsection("元数据")
    for k in ['pilot_name', 'pilot_type', 'algorithm', 'fs', 'Ts', 'nt', 'm0', 'p0']:
        # error_H 已在 H_est 小节以 "H_err" 名字打印，跳过避免重复
        if k in d:
            v = d[k]
            if isinstance(v, (int, float, str)):
                show_scalar(k, v)
    if 'paths' in d:
        print(f"  paths 列表 (共 {len(d['paths'])} 条路径):")
        for i, p in enumerate(d['paths']):
            print(f"    [{i}] eta={p['eta']}, tau={p['tau']}, nu={p['nu']}")

    # SDH 把 n_outliers / outlier_mask 放在顶层，HOMT 放在 info 字典里。两边都支持。
    info = d.get('info', d)
    subsection("鲁棒算法追溯信息（info / 顶层）")
    if 'n_outliers' in info:
        no = info['n_outliers']
        if isinstance(no, (list, tuple, np.ndarray)):
            show_list("n_outliers (每轮异常数)", list(no),
                      note="每轮新检测到的异常观测数")
        else:
            show_scalar("n_outliers (总异常数)", no,
                        note="SDH 一次性检测出的异常总数")
    if 'outlier_mask' in info:
        om = np.asarray(info['outlier_mask'])
        detected = np.where(om)[0].tolist()
        show_list("outlier_mask=True 索引", detected, max_show=10,
                  note="被判为异常的观测位置")
    for k in ['errors', 'best_error', 'n_outer', 'mad', 'threshold',
              'residual_soft', 'err_soft', 'rho', 'fallback',
              'fallback_stage2', 'best_stage', 'final_valid_idx',
              'changes']:
        if k in info:
            v = info[k]
            if isinstance(v, np.ndarray):
                show_array(k, v)
            elif isinstance(v, (list, tuple)):
                show_list(k, list(v), note=f"鲁棒算法过程记录")
            else:
                show_scalar(k, v)


def show_validation_results():
    path = os.path.join(DATA_DIR, 'validation_results.npy')
    if not os.path.exists(path):
        print(f"[跳过] {path} 不存在")
        return
    section("[Step 2-3] validation_results.npy  -  对偶条件 + 频率估计")
    d = np.load(path, allow_pickle=True).item()
    print("  注释：来自 verify_random_pilot.py 的完整结果")

    subsection("step1: H 矩阵验证")
    if 'step1' in d:
        s1 = d['step1']
        show_scalar("H_error", s1.get('H_error', 'N/A'))
        show_scalar("num_pos_eig (Toep_z 秩)", s1.get('num_pos_eig', 'N/A'))
        show_scalar("rank_H (H_est 秩)", s1.get('rank_H', 'N/A'))
        if 'lambda_dual' in s1:
            show_array("lambda_dual (前 8 项)", s1['lambda_dual'][:8])
        if 'Toep_z' in s1:
            eigs = np.linalg.eigvalsh(s1['Toep_z'])
            show_scalar("Toep_z 特征值(前5)", np.array2string(eigs[:5], precision=4))

    subsection("step2: 对偶多项式 + C-1/C-2 验证")
    if 'step2' in d:
        s2 = d['step2']
        show_scalar("C-1 max||mu||", s2.get('C1_max_mu', 'N/A'),
                    note="对偶多项式最大范数，应 ≤ 1")
        if 'Q_values' in s2:
            q = s2['Q_values']
            show_scalar("Q(ν) 范围", f"[{q.min():.4f}, {q.max():.4f}], mean={q.mean():.4f}",
                        note="Q(ν) = 1 - ||μ(ν)||²；最小值点对应真实 ν_k")
            show_scalar("Q(ν) 前 5 个值", np.array2string(q[:5], precision=4))
        if 'nu_grid' in s2:
            print(f"  nu_grid: {len(s2['nu_grid'])} 个频点，范围 [{s2['nu_grid'].min():.2f}, {s2['nu_grid'].max():.2f}]")

    subsection("step3: 多普勒频率 ν_k 估计")
    if 'step3' in d:
        s3 = d['step3']
        show_array("nu_est (估出)", s3.get('nu_est', np.array([])),
                   note="从 Q(ν) 最小值点估出的多普勒频率")
        show_array("nu_true (真值)", s3.get('nu_true', np.array([])),
                   note="真实路径的 ν·Ts")
        show_scalar("avg_error (平均估 err)", s3.get('avg_error', 'N/A'),
                    note="应 < 0.01")

    subsection("params: 元数据")
    if 'params' in d:
        p = d['params']
        for k, v in p.items():
            if not isinstance(v, (list, np.ndarray)):
                show_scalar(k, v)
            elif k == 'paths' and isinstance(v, list):
                print(f"  paths: 共 {len(v)} 条")
                for i, pp in enumerate(v):
                    print(f"    [{i}] eta={pp['eta']}, tau={pp['tau']}, nu={pp['nu']}")


def show_step4_output():
    path = os.path.join(DATA_DIR, 'step4_output.npy')
    if not os.path.exists(path):
        print(f"[跳过] {path} 不存在")
        return
    section("[Step 4] step4_output.npy  -  最小二乘估 α_k")
    d = np.load(path, allow_pickle=True).item()
    print("  注释：来自 plan_step4.py，通过 LSQ 解出复增益向量 α_k (p0×m0)")

    if 'alpha_est' in d:
        alpha = d['alpha_est']
        show_array("alpha_est", alpha, max_rows=alpha.shape[0], max_cols=alpha.shape[1],
                   note="α_k[m] = η̃_k · g_k[m]，p0=2 行=2 条路径，m0=3 列=3 个延迟抽头")

        # 对比真值
        if 'paths' in d:
            Ts = d['Ts']
            m0 = d['m0']
            alpha_true = np.array([
                p['eta'] * np.exp(-1j * 2 * np.pi * p['nu'] * p['tau'])
                * leakage_vector(p['tau'], p['nu'] * Ts, m0, Ts)
                for p in d['paths']
            ])
            show_array("alpha_true (真值)", alpha_true, max_rows=alpha_true.shape[0],
                       max_cols=alpha_true.shape[1], note="α_k 真值，用于对比")
            err = np.linalg.norm(alpha - alpha_true, axis=1) / np.linalg.norm(alpha_true, axis=1)
            show_scalar("alpha_err (每条路径)", np.array2string(err, precision=4),
                        note="<0.01 即 OK")

    if 'nu_est' in d:
        show_array("nu_est (复述)", d['nu_est'],
                   note="从 step3 传入的 ν_k 估计")

    subsection("复用 + 元数据")
    for k in ['X_mat', 'y', 'fs', 'Ts', 'nt', 'm0', 'p0', 'paths']:
        if k in d:
            v = d[k]
            if isinstance(v, np.ndarray):
                if v.ndim == 1 and len(v) <= 32:
                    show_array(k, v[:8] if len(v) > 8 else v,
                               note=f"前 8 项（总长 {len(v)}）")
                elif v.ndim == 2 and v.shape[0] > 5:
                    show_array(k, v, max_rows=3, max_cols=v.shape[1],
                               note=f"前 3 行（总 {v.shape}）")
                else:
                    show_array(k, v)
            elif k == 'paths':
                print(f"  paths: 共 {len(v)} 条")
            else:
                show_scalar(k, v)


def show_step4b_output():
    path = os.path.join(DATA_DIR, 'step4b_output.npy')
    if not os.path.exists(path):
        print(f"[跳过] {path} 不存在")
        return
    section("[Step 4b] step4b_output.npy  -  拆 α_k → (τ, g, η̃)")
    d = np.load(path, allow_pickle=True).item()
    print("  注释：来自 plan_step4b.py，把 α_k 拆为 3 个直观的物理量")

    subsection("估出的物理量")
    for k in ['tau_est', 'eta_tilde_est', 'g_est']:
        if k in d:
            v = d[k]
            note = {
                'tau_est': '时延 (s)',
                'eta_tilde_est': '等效复增益',
                'g_est': '泄漏向量 (长度 m0=3)',
            }[k]
            show_array(k, v, note=note)

    subsection("真值（仅测试用）")
    for k in ['tau_true', 'eta_tilde_true', 'g_true']:
        if k in d:
            v = d[k]
            show_array(k, v, note=f"真实 {k}")

    subsection("误差")
    if all(k in d for k in ['tau_est', 'tau_true']):
        tau_err = np.abs(d['tau_est'] - d['tau_true'])
        show_scalar("tau_err", np.array2string(tau_err, precision=6),
                    note="时延估计误差")
    if all(k in d for k in ['eta_tilde_est', 'eta_tilde_true']):
        eta_err = np.abs(d['eta_tilde_est'] - d['eta_tilde_true']) / np.abs(d['eta_tilde_true'])
        show_scalar("eta_tilde_err", np.array2string(eta_err, precision=6),
                    note="增益相对误差")
    if all(k in d for k in ['g_est', 'g_true']):
        ge = d['g_est'] / np.linalg.norm(d['g_est'], axis=1, keepdims=True)
        gt = d['g_true'] / np.linalg.norm(d['g_true'], axis=1, keepdims=True)
        g_err = np.linalg.norm(ge - gt, axis=1) / np.linalg.norm(gt, axis=1)
        show_scalar("g_err (每条路径)", np.array2string(g_err, precision=6),
                    note="<0.1 即 OK")


def show_step5_output():
    path = os.path.join(DATA_DIR, 'step5_output.npy')
    if not os.path.exists(path):
        print(f"[跳过] {path} 不存在")
        return
    section("[Step 5] step5_output.npy  -  H 矩阵重构 + 终验")
    d = np.load(path, allow_pickle=True).item()
    print("  注释：来自 plan_step5.py，用 (α_k, ν_k) 重构完整 H 与 H_true 对比")

    if 'H_l_est' in d:
        show_array("H_l_est (重构 H)", d['H_l_est'], max_rows=3, max_cols=5,
                   note="H_l_est = α.T @ d(ν)，与 H_true 应几乎一致")
        s = svd(d['H_l_est'], compute_uv=False)
        show_scalar("H_l_est 奇异值", np.array2string(s, precision=4, separator=', '),
                    note="前 2 个 ~O(1)，第 3 个 ~1e-3")
    show_scalar("error_H (整体相对误差)", d.get('error_H', 'N/A'),
                note="||H_l_est - H_true||_F / ||H_true||_F，应 < 0.01")
    show_scalar("error_y (观测拟合偏差)", d.get('error_y', 'N/A'),
                note="max|y - diag(X^H H_l_est)|，应 ~1e-3 量级")


# ==================== 主流程 ====================
if __name__ == '__main__':
    print("=" * 80)
    print("  完整流水线 .npy 输出展示（带注释）")
    print("=" * 80)
    print(f"  数据目录: {os.path.abspath(DATA_DIR)}")

    # Step 1: 三个 H 估计文件
    show_step1_output('step1_output_random',
                      'test_random_pilot.py  基线',
                      '无异常注入的标准 SDP 估计，作为下游契约的标杆')
    show_step1_output('step1_output_homt',
                      'siluD01.py  PLAN+HOMT 鲁棒',
                      '对偶变量 + MAD 迭代剔除异常，再 SDP 精修')
    show_step1_output('step1_output_sdh',
                      'siluD03.py  SDH 三阶段',
                      '软约束 SDP → 残差 MAD → 硬约束 SDP 精修')

    # Step 2-3: verify_random_pilot
    show_validation_results()

    # Step 4-5: 估参 + 终验
    show_step4_output()
    show_step4b_output()
    show_step5_output()

    print()
    print("=" * 80)
    print("  展示完毕。配套讲解见 完整流程讲解.md")
    print("=" * 80)
