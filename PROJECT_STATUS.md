# 项目状态总结 — 2026-07-22

## 项目概述

复现论文 "Bilinear Matrix Factorization Methods for Time-Varying Narrowband Channel Estimation Exploiting Sparsity and Rank" (Beygi et al., IEEE TSP 2018) 中的 PLAN 算法实验，使用 3 种算法：

| 算法 | 脚本 | 特点 |
|------|------|------|
| **PLAN** | `test_random_pilot.py` | 基线原子范数 SDP |
| **PLAN+HOMT** | `siluD01.py` | 迭代 MAD 异常检测 + 去异常后补全 |
| **SDH** | `siluD03.py` | Soft-then-Hard 三阶段（软约束 → 残差 MAD → 硬约束精修） |

## 文件结构

```
review/
├── requirements.txt              # 新建：numpy, scipy, cvxpy, matplotlib, etc.
├── .gitignore                    # 新建
├── 项目增强版全面审查报告_v2.md    # 原始审查报告
├── Robust_Channel_Estimation/
│   ├── channel.py                # 修改：删除冗余 import（L309-310），函数定义
│   ├── config.py                 # 新建：共享系统参数（fs, T, paths, m0, H_true 等）
│   ├── sdp_utils.py              # 新建：_toeplitz_constraints + finalize_for_downstream
│   ├── test_random_pilot.py      # 修改：import config，__main__守卫，支持 --inject-outliers
│   ├── siluD01.py                # 修改：import config + sdp_utils，去重
│   ├── siluD03.py                # 修改：同上
│   ├── verify_random_pilot.py    # 修改：命令行参数 + 输出名自动匹配来源
│   ├── compare_results.py        # 修改：动态导频名 + __main__守卫
│   ├── plan_step4.py             # 修改：命令行参数 + 动态文件名 + 验证文件自动匹配
│   ├── plan_step4b.py            # 修改：命令行参数 + 动态文件名
│   ├── plan_step5.py             # 修改：命令行参数 + 动态文件名
│   ├── 展示流程输出.py            # 未修改
│   ├── yichangzhitest_randompilot.py  # 重写为 DEPRECATED 占位
│   └── run_experiment.py         # 新建：统一实验框架 ★核心脚本★
├── Robust_Low-Rank_Matrix_Recover/
│   ├── hoat.py                   # 修改：删除未使用 import
│   ├── homt.py                   # 修改：删除未使用 import
│   └── (lp_f.py, utils.py 等)    # 未修改
└── data/
    ├── experiments/              # 新建：实验输出目录
    │   └── exp_fixed_snr10.0_mc3_all_bpsk.npy  # 验证结果
    └── (旧的 step1_output_*.npy 等仍在 data/ 根目录，不动)
```

## 6 轮代码审查修正汇总（共 16+ 项）

### 第 1 轮：代码卫生
1. 删除 `channel.py` L309-310 冗余 `import`
2. 删除 `hoat.py`/`homt.py` 未使用的 `from lp_f import lp_f`
3. `yichangzhitest_randompilot.py` 功能合并到 `test_random_pilot.py`（`--inject-outliers` 参数）
4. 提取 `finalize_for_downstream` → `sdp_utils.py`
5. 提取 Toeplitz 约束 → `sdp_utils._toeplitz_constraints`
6. 创建 `config.py` 统一参数管理
7. `compare_results.py` 硬编码导频名 → 动态获取
8. `plan_step4.py` 硬编码输入 → 命令行参数

### 第 2 轮：import + 编号
9. `test_random_pilot.py` 4 个未使用 import 清理 + 章节重编号
10. `siluD01.py`/`siluD03.py` 各 2 个未使用 import 清理
11. `config.py` docstring 修正

### 第 3 轮：基础设施 + 流水线
12. 创建 `requirements.txt`（numpy, scipy, cvxpy, matplotlib, opencv, scikit-image, pandas）
13. 创建 `.gitignore`
14. `verify_random_pilot.py`/`plan_step4/4b/5.py` 支持命令行参数 + 输出名自动命名

### 第 4 轮：运行时 bug
15. 7 个脚本缺少 `if __name__ == '__main__':` 守卫（导入即执行 SDP）→ 全部添加
16. `plan_step4b.py`/`plan_step5.py` 默认文件名生成畸形名称 → 修复

### 第 5 轮（实验框架）：run_experiment.py 修正
17. `solve_plan_sdp` 重复实现 Toeplitz → 改用 `_toeplitz_constraints`
18. 频率估计手写 peak → `scipy.signal.find_peaks`（N_grid=2000）
19. SDH ip=2.5 在干净数据误报 4-12 个 → 干净数据 ip=5，异常数据 ip=2.5
20. `import siluD01/siluD03` 放在 per-trial 内部 → 移到模块顶部
21. 随机信道 `nt` 不固定（论文 n_T=64）→ 固定 nt=64 + 多普勒分离条件
22. NMSE std 计算 `10*log10(std(linear))` → `std(dB_array)`

### 第 6 轮：路径 + 频率估计 + 状态追踪
23. `__file__` 相对路径 → `os.path.abspath(__file__)`（输出写到错误目录）
24. 实验汇总不显示频率误差 → 添加 `freq_err` 输出
25. SCS 收敛状态未追踪 → 每个 trial 记录 `status` 字段
26. 异常静默吞掉 → 错误写入 `status` 字段

## 实验框架核心：run_experiment.py

### 用法
```bash
# 单点验证
python run_experiment.py --scenario fixed --snr-db 10 --mc 3 --algo all

# 异常注入测试
python run_experiment.py --scenario fixed --snr-db 10 --mc 20 --algo all --outlier fixed

# 随机信道
python run_experiment.py --scenario random --snr-db 15 --mc 20 --algo plan
```

### 参数
| 参数 | 选项 | 默认 | 说明 |
|------|------|------|------|
| `--scenario` | fixed/random | fixed | 固定2路径 / 论文随机5路径(m₀=10, p₀=5, n_T=64) |
| `--snr-db` | float | 10 | SNR (dB) |
| `--mc` | int | 5 | Monte Carlo 重复 |
| `--algo` | plan/homt/sdh/all | all | 算法选择 |
| `--pilot` | bpsk/qpsk/gaussian | bpsk | 导频类型 |
| `--outlier` | none/fixed/adaptive | none | 异常注入模式 |
| `--fs` | int | 4 | 采样率 |

### SDP 参数（模块级常量）
- `SCS_EPS = 1e-6`（精度）
- `SCS_MAX_ITERS = 5000`（最大迭代）
- `SDP_TIMEOUT = 30`（Unix 超时，Windows 无效）

### 输出
保存到 `data/experiments/exp_{scenario}_snr{XX}_mc{N}_{algo}_{pilot}.npy`
- 包含：config, paths, p0, m0, nt, results (per-algo NMSE + freq_err + status), elapsed

## 小规模验证结果（fixed/10dB/3MC/BPSK/干净）

```
plan:  NMSE=-10.49±1.46 dB, freq_err=0.3686, valid=3/3
homt:  NMSE=-10.49±1.46 dB, freq_err=0.4065, valid=3/3
sdh:   NMSE=-10.97±1.71 dB, freq_err=0.3351, valid=3/3
```

- **HOMT** 干净数据下与 PLAN 一致（0 异常检测 + 即时收敛）
- **SDH** ip=5 降低误报到 1/96（之前 ip=2.5 为 4-12/96）
- **频率误差** 在 n_T=32/SNR=10dB 下本质不可靠（Q(ν) 被噪声淹没），n_T=64 随机场景将显著改善
- **单 trial 耗时** ~55s（全部 3 算法）

## 已确认的实验方案（10 问结果）
| # | 决策 | 选�� |
|---|------|------|
| 1 | 实验范围 | 4 组全做（NMSE vs SNR + 多普勒精度 + Q(ν) 可视化 + BER） |
| 2 | 信道参数 | 固定 2 路径 + 论文随机 5 路径(m₀=10,p₀=5,n_T=64) |
| 3 | SNR 范围 | 0:2:30 dB（16 点） |
| 4 | MC 重复 | 20 次 |
| 5 | 算法对比 | 干净: 3 算法全跑；异常: 3 算法全跑（含 PLAN 展示退化） |
| 6 | 异常注入 | 固定 + 自适应双模式，3 个随机位置 |
| 7 | 输出产物 | Python 绘图脚本 + PNG 图 |
| 8 | 导频 | 默认 BPSK，框架预留参数 |
| 9 | 旧数据 | 不动，新数据 → data/experiments/ |
| 10 | 策略 | 先小规模验证（✅）→ 并行 multiprocessing 按 SNR 分进程 |

## 已知限制

1. **HOMT 内部 SDP 参数不可控**：`plan_with_homt` 内部 `solve_sdp_with_missing_obs` 使用硬编码 eps=1e-8/max_iters=20000，不受 run_experiment.py 的 SCS_EPS/SCS_MAX_ITERS 控制
2. **SIGALRM 超时**：Windows 无效（已有 `hasattr` 保护），某些 seed 产��困难的 SDP（如 seed=242 耗时 ~40s）
3. **频率估计在低 SNR/短 n_T 下不准确**：SNR=10dB + n_T=32 时 Q(ν) 被噪声淹没 → 估计值接近随机，n_T≥64 时改善
4. **stdout 缓冲**：后台运行时需 `PYTHONUNBUFFERED=1`

## 下一步：全量实验

1. 创建 `run_full_experiment.py`，使用 `multiprocessing.Pool` 按 SNR 并行
2. 运行干净场景：fixed + random, 0:2:30dB × 20MC × 3 algorithms
3. 运行异常场景：同参数 + `--outlier fixed` + `--outlier adaptive`
4. 创建 `plot_experiments.py` 生成 NMSE/频率/图表
5. 额外实现 MMSE 均衡器用于 BER 实验（论文 Fig.6）

## 关键注意事项

- 所有 Python 文件须从 `Robust_Channel_Estimation/` 目录运行
- `sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))` 用于模块导入
- `config.py` 在模块级调用 `leakage_channel_matrix`，导入时即计算 H_true（快速）
- 所有脚本都有 `if __name__ == '__main__':` 守卫，可安全导入
- 旧的 `data/` 下 .npy 文件不应删除（流水线历史依赖）
- 新实验数据全部写入 `data/experiments/`
