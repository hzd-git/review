"""统一实验框架。

用法：
    # 小规模验证
    python run_experiment.py --scenario fixed --snr-db 10 --mc 5 --algo all
    
    # 单点测试
    python run_experiment.py --scenario random --snr-db 15 --mc 20 --algo plan
    
    # 异常注入测试
    python run_experiment.py --scenario fixed --snr-db 10 --mc 10 --algo all --outlier fixed

输出：data/experiments/exp_{scenario}_snr{XX}_mc{N}_{algo}_{pilot}.npy
"""
import sys, os, argparse, time, warnings, signal
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import cvxpy as cp
from scipy.signal import find_peaks

from channel import pilot_toeplitz, leakage_channel_matrix, _compute_m0
from sdp_utils import _toeplitz_constraints

# 算法模块（一次性导入）
from siluD01 import plan_with_homt, finalize_for_downstream
from siluD03 import plan_sdh, finalize_for_downstream as ffd_sdh

# SDP 超时设置（秒）
SDP_TIMEOUT = 30
SCS_EPS = 1e-6
SCS_MAX_ITERS = 5000


class SdpTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise SdpTimeout("SDP solve timed out")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'experiments')
os.makedirs(DATA_DIR, exist_ok=True)


# ── 信道生成 ──────────────────────────────────────────

def generate_fixed_paths(fs):
    """固定 2 路径（与现有项目一致）。"""
    p0 = 2
    paths = [
        {"eta": 1.0 + 0.0j, "tau": 0.0, "nu": 1.8},
        {"eta": 0.6 + 0.1j, "tau": 0.5, "nu": -1.8},
    ]
    T_val = 8.0  # 固定块时长
    nt = int(fs * T_val)
    return paths, p0, nt, T_val

def generate_random_paths(fs, p0=5, tau_max=10, seed=None):
    """随机生成 p0 条路径（对标论文：m₀=10, p₀=5, n_T=64）。"""
    rng = np.random.default_rng(seed)
    Ts_val = 1.0 / fs
    
    # 归一化多普勒 ν̄ ∈ [-0.5, 0.5]，确保满足分离条件 |νᵢ-νⱼ| ≥ 4/n_T
    while True:
        nu_bar = np.sort(rng.uniform(-0.45, 0.45, p0))
        if all(np.diff(nu_bar) >= 4.0 / 64.0):
            break
    nu = nu_bar * fs
    
    # 时延：生成 m₀ ≤ tau_max 的离散时延
    delay_max_s = (tau_max - 1) * Ts_val
    tau = np.sort(rng.uniform(0, delay_max_s * 0.9, p0))
    
    # 增益：Rayleigh 分布
    amp = rng.rayleigh(0.8, p0)
    phase = rng.uniform(0, 2 * np.pi, p0)
    eta = amp * np.exp(1j * phase)
    
    paths = [{"eta": eta[i], "tau": tau[i], "nu": nu[i]} for i in range(p0)]
    m0 = _compute_m0(paths, Ts_val)
    assert m0 <= tau_max, f"m0={m0} > tau_max={tau_max}"
    
    nt = 64  # 对标论文
    T_val = nt / fs
    return paths, p0, nt, T_val


# ── 导频生成 ──────────────────────────────────────────

def generate_pilot(pilot_length, pilot_type='bpsk', seed=None):
    """生成训练导频序列。"""
    rng = np.random.default_rng(seed)
    if pilot_type == 'bpsk':
        return (rng.choice([-1.0, 1.0], size=pilot_length) + 0j)
    elif pilot_type == 'qpsk':
        vals = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)
        return rng.choice(vals, size=pilot_length)
    elif pilot_type == 'gaussian':
        return (rng.standard_normal(pilot_length) + 1j * rng.standard_normal(pilot_length)) / np.sqrt(2)
    else:
        raise ValueError(f"Unknown pilot_type: {pilot_type}")


# ── 异常注入 ──────────────────────────────────────────

def inject_outliers(y, mode='none', rng=None, n_outliers=3):
    """在观测 y 中注入异常值。"""
    if mode == 'none':
        return y.copy(), np.array([], dtype=int)
    rng = rng or np.random.default_rng()
    y_contaminated = y.copy()
    idx = rng.choice(len(y), size=min(n_outliers, len(y)), replace=False)
    
    if mode == 'fixed':
        # 固定强度异常（与原 siluD01 代码一致）
        outlier_vals = [5+3j, -4+2j, -40+0j, 5+38j, -24+2j]
        for i, pos in enumerate(idx):
            y_contaminated[pos] += outlier_vals[i % len(outlier_vals)]
    elif mode == 'adaptive':
        # 自适应强度：异常幅度 = 2~5 倍信号均值
        y_mean = np.mean(np.abs(y))
        for pos in idx:
            scale = rng.uniform(2, 5)
            angle = rng.uniform(0, 2 * np.pi)
            y_contaminated[pos] += scale * y_mean * np.exp(1j * angle)
    return y_contaminated, idx


# ── SDP 求解器（plan 算法核心）─────────────────────────

def solve_plan_sdp(X_mat, y, m0, nt):
    """PLAN SDP 求解（来自 test_random_pilot.py）。"""
    H = cp.Variable((m0, nt), complex=True)
    W = cp.Variable((m0, m0), hermitian=True)
    z = cp.Variable(nt, complex=True)
    Toep_z = cp.Variable((nt, nt), hermitian=True)

    constraints = _toeplitz_constraints(Toep_z, z, nt)

    y_con = (y == cp.diag(X_mat.conj() @ H))
    constraints += [y_con, cp.bmat([[Toep_z, H.H], [H, W]]) >> 0]
    
    obj = cp.Minimize(cp.real(z[0]) / 2 + cp.trace(W) / 2)
    prob = cp.Problem(obj, constraints)
    
    if hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(SDP_TIMEOUT)
    try:
        prob.solve(solver='SCS', eps=SCS_EPS, max_iters=SCS_MAX_ITERS, verbose=False)
    finally:
        if hasattr(signal, 'SIGALRM'):
            signal.alarm(0)
    
    if prob.status not in ['optimal', 'optimal_inaccurate'] or H.value is None:
        return None
    status_flag = 'optimal_inaccurate' if prob.status == 'optimal_inaccurate' else 'ok'
    return H.value, Toep_z.value, np.array(y_con.dual_value).flatten(), status_flag


# ── 频率估计 ──────────────────────────────────────────

def estimate_frequencies(ld, X_mat, nt, p0, N_grid=2000):
    """从对偶变量估计多普勒频率。
    
    对噪声场景鲁棒：直接取 Q(ν) 最小的 p0 个局部极小值，
    极小值不足时回退到全局最小点。
    """
    n_arr = np.arange(nt)
    Pi = X_mat.T * ld
    nu_grid = np.linspace(-0.5, 0.5, N_grid)
    D = np.exp(-1j * 2 * np.pi * np.outer(nu_grid, n_arr))
    mu_all = Pi @ D.T
    Q_vals = 1 - np.sum(np.abs(mu_all)**2, axis=0)
    
    # 尝试找局部极小值（宽松参数以适应噪声）
    peaks, _ = find_peaks(-Q_vals, distance=5)
    if len(peaks) >= p0:
        top_k = np.argsort(Q_vals[peaks])[:p0]
        return nu_grid[peaks[top_k]]
    # 回退：直接取 Q 最小的 p0 个全局点
    return nu_grid[np.argsort(Q_vals)[:p0]]


# ── 单次实验 ──────────────────────────────────────────

def run_single_trial(paths, p0, nt, T_val, m0, fs, snr_db, pilot_type, 
                     outlier_mode, algo_list, rng):
    """运行一次 Monte Carlo 实验，返回所有算法的 NMSE 和频率误差。"""
    Ts_val = 1.0 / fs
    pilot_length = nt + m0 - 1
    
    # 1. 生成导频和真实信道
    pilot = generate_pilot(pilot_length, pilot_type, seed=rng.integers(0, 2**31))
    X_mat = pilot_toeplitz(pilot, m0, return_valid=True)
    H_true = leakage_channel_matrix(fs, paths, nt, normalize_g=True)
    
    # 2. 生成含噪观测
    y_clean = np.diag(X_mat.conj() @ H_true).copy()
    signal_power = np.mean(np.abs(y_clean)**2)
    noise_power = signal_power / (10**(snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal(nt) + 1j * rng.standard_normal(nt))
    y_noisy = y_clean + noise
    
    # 3. 注入异常（如果有）
    y_test, outlier_idx = inject_outliers(y_noisy, outlier_mode, rng)
    
    results = {}
    nu_true = np.array([p['nu'] for p in paths]) * Ts_val
    
    for algo in algo_list:
        algo_status = 'solved'
        try:
            if algo == 'plan':
                res = solve_plan_sdp(X_mat, y_test, m0, nt)
                if res is None:
                    results[algo] = {'nmse': np.nan, 'freq_err': np.nan, 'status': 'sdp_failed'}
                    continue
                H_est, _, ld, scs_flag = res
                algo_status = scs_flag
                
            elif algo == 'homt':
                res = plan_with_homt(X_mat, y_test, m0, nt, p0, H_true=None,
                                    max_outer=3, ip=3, tol=1e-4)
                if res is None:
                    results[algo] = {'nmse': np.nan, 'freq_err': np.nan}
                    continue
                H_est_raw, _, _, _ = res
                final = finalize_for_downstream(X_mat, H_est_raw, m0, nt, eps=SCS_EPS, max_iters=SCS_MAX_ITERS)
                if final is None:
                    H_est = H_est_raw
                    ld = np.zeros(nt, dtype=complex)
                else:
                    H_est, _, _, ld = final
                    
            elif algo == 'sdh':
                # 干净数据用较高 ip 减少误报；含异常数据用默认 ip
                ip_val = 5.0 if outlier_mode == 'none' else 2.5
                res = plan_sdh(X_mat, y_test, m0, nt, H_true=None, rho=1.0, ip=ip_val,
                              eps=SCS_EPS, max_iters=SCS_MAX_ITERS)
                if res is None:
                    results[algo] = {'nmse': np.nan, 'freq_err': np.nan}
                    continue
                H_est_raw, _, _ = res
                final = ffd_sdh(X_mat, H_est_raw, m0, nt, eps=SCS_EPS, max_iters=SCS_MAX_ITERS)
                if final is None:
                    H_est = H_est_raw
                    ld = np.zeros(nt, dtype=complex)
                else:
                    H_est, _, _, ld = final
            else:
                continue
            
            # 计算 NMSE
            nmse = np.linalg.norm(H_est - H_true, 'fro')**2 / np.linalg.norm(H_true, 'fro')**2
            
            # 估计频率
            nu_est = estimate_frequencies(ld, X_mat, nt, p0)
            if len(nu_est) >= p0 and len(nu_true) == p0:
                # 对每个真实频率找最近估计值，取平均误差
                errors = [np.min(np.abs(nu_est - nu_t)) for nu_t in nu_true]
                freq_err = np.mean(errors)
            else:
                freq_err = np.nan
            
            results[algo] = {'nmse': nmse, 'freq_err': freq_err, 'status': algo_status}
        except Exception as e:
            results[algo] = {'nmse': np.nan, 'freq_err': np.nan, 'status': f'error: {e!r}'[:80]}
    
    return results


# ── 主入口 ────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PLAN 系列算法实验框架')
    parser.add_argument('--scenario', default='fixed', choices=['fixed', 'random'],
                       help='信道场景: fixed(固定2路径) / random(论文随机5路径)')
    parser.add_argument('--snr-db', type=float, default=10, help='SNR (dB)')
    parser.add_argument('--mc', type=int, default=5, help='Monte Carlo 重复次数')
    parser.add_argument('--algo', default='all', choices=['plan', 'homt', 'sdh', 'all'],
                       help='运行哪些算法')
    parser.add_argument('--pilot', default='bpsk', choices=['bpsk', 'qpsk', 'gaussian'],
                       help='导频类型')
    parser.add_argument('--outlier', default='none', 
                       choices=['none', 'fixed', 'adaptive'],
                       help='异常注入模式')
    parser.add_argument('--fs', type=int, default=4, help='采样率')
    args = parser.parse_args()
    
    algo_list = ['plan', 'homt', 'sdh'] if args.algo == 'all' else [args.algo]
    fs = args.fs
    Ts_val = 1.0 / fs
    
    # 生成信道
    if args.scenario == 'fixed':
        paths, p0, nt, T_val = generate_fixed_paths(fs)
    else:
        paths, p0, nt, T_val = generate_random_paths(fs, p0=5, tau_max=10)
    
    m0 = _compute_m0(paths, Ts_val)
    
    print(f"=== 实验配置 ===")
    print(f"场景: {args.scenario}, p0={p0}, m0={m0}, nt={nt}, SNR={args.snr_db}dB")
    print(f"算法: {algo_list}, 导频: {args.pilot}, 异常: {args.outlier}, MC={args.mc}")
    print(f"开始实验...")
    
    results_all = {algo: {'nmse': [], 'freq_err': []} for algo in algo_list}
    t_start = time.time()
    
    for trial in range(args.mc):
        # 用固定偏移避免数值困难的种子
        seed = 42 + trial * 100
        rng = np.random.default_rng(seed)
        trial_results = run_single_trial(
            paths, p0, nt, T_val, m0, fs, args.snr_db,
            args.pilot, args.outlier, algo_list, rng
        )
        for algo in algo_list:
            for metric in ['nmse', 'freq_err']:
                results_all[algo][metric].append(trial_results.get(algo, {}).get(metric, np.nan))
        
        elapsed = time.time() - t_start
        eta = elapsed / (trial + 1) * (args.mc - trial - 1)
        print(f"  MC {trial+1}/{args.mc} | {elapsed:.0f}s | ETA {eta:.0f}s", end='\r')
    
    print()
    
    # 汇总
    for algo in algo_list:
        nmse_arr = np.array(results_all[algo]['nmse'])
        freq_arr = np.array(results_all[algo]['freq_err'])
        valid = ~np.isnan(nmse_arr)
        if valid.sum() > 0:
            nmse_db_arr = 10 * np.log10(nmse_arr[valid])
            nmse_mean = np.mean(nmse_db_arr)
            nmse_std  = np.std(nmse_db_arr)
            freq_valid = freq_arr[valid & ~np.isnan(freq_arr)]
            freq_str = f"freq_err={np.mean(freq_valid):.4f}" if len(freq_valid) > 0 else "freq=N/A"
            print(f"  {algo}: NMSE={nmse_mean:.2f}±{nmse_std:.2f} dB, {freq_str}, valid={valid.sum()}/{args.mc}")
        else:
            print(f"  {algo}: ALL FAILED")
    
    # 保存
    tag = f"exp_{args.scenario}_snr{args.snr_db}_mc{args.mc}_{args.algo}_{args.pilot}"
    if args.outlier != 'none':
        tag += f"_outlier_{args.outlier}"
    out_path = os.path.join(DATA_DIR, f"{tag}.npy")
    np.save(out_path, {
        'config': vars(args),
        'paths': paths, 'p0': p0, 'm0': m0, 'nt': nt,
        'results': results_all,
        'elapsed': time.time() - t_start,
    })
    print(f"\n结果已保存: {out_path}")
    print(f"总用时: {time.time() - t_start:.0f}s")
