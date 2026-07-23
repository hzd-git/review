# core 文件夹整体讲解

> **本目录的作用**：PLAN 算法的 5 个核心 Python 文件，按"先建模型、再估参数、最后验证"的流程组织。

---

## 0. 什么是 PLAN 算法？

**PLAN** = **P**roblem with **L**ow-rank **A**nd **N**oise detection
（低秩噪声检测问题）

### 通俗解释

你发出一个"哔——"的声音，经过水下传播后被麦克风收到。问题是：
- 声音走了几条路径？
- 每条路径延迟多少？
- 每条路径响度多大？
- 每条路径的多普勒频移是多少？

**PLAN 算法**就是用来回答这些问题的数学工具。

### 数学本质

把"找稀疏信道"变成"凸优化"问题——凸优化的好处是：**局部最优 = 全局最优**。

---

## 1. 文件结构与流程

```
core/
├── channel.py              ← 基础工具（信道仿真）
├── test_random_pilot.py    ← Step 1：SDP 求解
├── verify_random_pilot.py  ← Step 2-3：对偶 + 频率
├── plan_step4.py           ← Step 4：增益估计
├── plan_step4b.py          ← Step 4 扩展：拆分 tau、g、eta
└── plan_step5.py           ← Step 5：信道重建
```

**运行顺序**：
```
channel.py (无依赖)
    ↓
test_random_pilot.py → step1_output_random.npy
    ↓
verify_random_pilot.py → validation_results.npy
    ↓
plan_step4.py → step4_output.npy
    ↓
plan_step4b.py → step4b_output.npy (可选)
    ↓
plan_step5.py → step5_output.npy
```

---

## 2. 每个文件的作用

### 2.1 channel.py —— "造积木"

**作用**：水声信道仿真的基础工具。

**提供的"积木"**：
- `generate_lfm`：生成 LFM 信号
- `_compute_m0`：计算抽头数
- `leakage_vector`：单条路径的形状
- `leakage_channel_matrix`：整个信道矩阵 ⭐
- `pilot_toeplitz`：导频 Toep­litz 矩阵

**为什么重要**：所有后续步骤都依赖这个文件提供的函数。

**类比**：做菜的"调料盒"，后面所有菜都要从这里取调料。

---

### 2.2 test_random_pilot.py —— "找信道"

**作用**：通过凸优化（SDP）求解信道矩阵 H_l。

**核心数学**：
```
目标：minimize  real(z[0])/2 + trace(W)/2
约束：
  1. Toep_z 是半正定 Toeplitz 矩阵（原子范数）
  2. W 是半正定矩阵
  3. [[Toep_z, H^H], [H, W]] 是半正定（秩约束）
  4. y = diag(X · H)（观测约束）
```

**关键发现**：必须用**随机导频**，LFM 导频会让 H 误差达到 0.52！

**输出**：
- `H_est`：估计的信道矩阵
- `lambda_dual`：对偶变量（Step 2-3 用）

**类比**：知道起点（发送的信号）和终点（接收的信号），用数学方法"反推"中间的"路"长什么样。

---

### 2.3 verify_random_pilot.py —— "找频率"

**作用**：从 SDP 的对偶变量里提取多普勒频率。

**核心数学**：

$$\mu(\nu) = \Pi^*(\lambda) \cdot d(\nu)$$

$$Q(\nu) = 1 - \|\mu(\nu)\|^2$$

**$Q(\nu)$ 的零点 = 真实频率**

**关键步骤**：
1. 构造对偶多项式 μ(ν)
2. 验证 C-1 条件（max ||μ|| ≤ 1）
3. 验证 C-2 条件（||μ(ν̄_k)|| = 1）
4. 网格搜索 Q(ν) 的零值

**输出**：
- 估计的频率 ν̂_k
- 验证图片（Q 曲线 + ||μ|| 曲线 + 频率柱状图）

**类比**：对偶多项式像一个"探测器"，它在真实频率处会"响铃"（Q=0）。

---

### 2.4 plan_step4.py —— "算增益"

**作用**：在已知频率 ν̂_k 的情况下，估计每条路径的"增益" α_k。

**核心数学**：

$$\alpha = \arg\min \|y - A \cdot \alpha\|^2$$

$$A[n, k \cdot m_0 + m] = \overline{X}[n,m] \cdot e^{j 2\pi \bar{\nu}_k (m_0-1+n)}$$

**关键步骤**：
1. 匹配频率到路径（保证顺序一致）
2. 构造观测矩阵 A
3. 求解最小二乘
4. 计算误差

**输出**：
- 估计的增益 α̂_k（每条路径一个复数向量）

**类比**：知道每条路径的"频率"（何时到）和"形状"（持续多久），求每条路径"多响"。

---

### 2.4b plan_step4b.py —— "拆分子结构"（可选扩展）

**作用**：把 α_k 拆分为延迟 τ_k、延迟向量 g_k、复合增益 η̃_k。

**核心数学**：

$$\alpha_k = \tilde{\eta}_k \cdot g_k, \quad g_k[m] = \frac{\text{sinc}(m T_s - \tau_k)}{T_s} \cdot e^{-j 2\pi \bar{\nu}_k m}$$

**三步法**：
1. **τ 估计**：`argmax |alpha_k|` + 抛物线插值
2. **g 构造**：调用 `leakage_vector(tau_k, nu_k, m0, Ts)`
3. **η̃ 求解**：`eta_tilde_k = g_k^H · alpha_k / g_k^H · g_k`

**输出**：τ̂_k、ĝ_k、η̃_k（每个都有清晰的物理意义）

**类比**：把"一袋米"拆成"重量"和"米的分布"。

---

### 2.5 plan_step5.py —— "重建验证"

**作用**：用估计的参数重建信道矩阵，验证整体算法。

**核心数学**：
```
Ĥ_l = Σ_k α̂_k · d(ν̂_k)^H
```

**关键步骤**：
1. 加载 α̂_k 和 ν̂_k
2. 按公式重建 H_l
3. 与真实 H_l 对比
4. 验证观测信号能否还原

**输出**：
- 重建的信道矩阵 Ĥ_l
- 误差指标

**类比**：用所有"零件"（频率、增益、形状）拼回完整的"机器"（信道），看拼得对不对。

---

## 3. 5 步之间的关系

```
       导频 Xn
          ↓
       真实信道 H_true
          ↓
       接收信号 y
          ↓
   ┌──────┴──────┐
   ↓             ↓
Step 1         Step 1'
SDP 求解      求解对偶
   ↓             ↓
  H_est      lambda_dual
   ↓             ↓
   └──────┬──────┘
          ↓
       Step 2-3
    构造对偶多项式
          ↓
    验证 C-1/C-2
          ↓
    网格搜索 Q(ν)
          ↓
       频率 ν̂_k
          ↓
       Step 4
   构造观测矩阵 A
          ↓
    最小二乘求解
          ↓
       增益 α̂_k
          ↓
       Step 5
   H_l = Σ α̂_k · d(ν̂_k)^H
          ↓
    与 H_true 对比
```

---

## 4. 关键数学概念速查

| 概念 | 英文 | 一句话解释 |
|------|------|------------|
| 凸优化 | Convex Optimization | 局部最优 = 全局最优的优化 |
| 半正定 | PSD | 所有特征值 ≥ 0 的矩阵 |
| Toeplitz | Toeplitz | 每条对角线元素相同的矩阵 |
| 原子范数 | Atomic Norm | 用最少原子表示信号 |
| 秩 | Rank | 矩阵"独立信息"的个数 |
| 对偶变量 | Dual Variable | 凸优化的"影子价格" |
| 最小二乘 | Least Squares | 让总误差最小的方法 |
| 范德蒙德 | Vandermonde | 形如 [1, x, x², ...] 的向量 |
| RIP | Restricted Isometry | 随机信号的好性质 |

---

## 5. 项目的核心发现

### ❌ 失败方案：LFM 导频

```python
Xn = generate_lfm(...)  # 频率递增的"啾啾"信号
```

**问题**：H 误差 = 0.52，频率估计完全错误。

**原因**：LFM 是**确定性**信号，破坏理论保证（受限等距性质 RIP）。

---

### ✅ 成功方案：随机导频

```python
Xn = np.random.choice([1+1j, 1-1j, -1+1j, -1-1j], size=nt)
```

**效果**：H 误差 = 0.00，所有步骤完美运行。

**原因**：随机信号天然满足 RIP 性质。

---

### 📊 精度对比

| 指标 | 数值 | 评价 |
|------|------|------|
| H 估计误差 | 0.000000 | 完美 |
| 频率估计误差 | 0.000025 | 极高精度 |
| 增益估计误差 | 0.002663 | 极小 |
| H 重建误差 | 0.001542 | 优秀 |

---

## 6. 5 个文件的数据流

```
[numpy 数组]
   ↓
channel.py ──────────────────────┐
   ↓                            │
test_random_pilot.py            │
   ↓                            │
step1_output_random.npy         │
   ├── H_est                    │
   ├── lambda_dual              │
   ├── X_mat, y                 │
   └── Toep_z                   │
                                 │
verify_random_pilot.py          │
   ↓                            │
validation_results.npy          │
   ├── step3.nu_est             │
   └── params                   │
                                 │
plan_step4.py                   │
   ↓                            │
step4_output.npy                │
   ├── alpha_est                │
   ├── nu_est                   │
   └── X_mat, y                 │
                                 │
plan_step4b.py (可选)            │
   ↓                            │
step4b_output.npy               │
   ├── tau_est                  │
   ├── g_est                    │
   └── eta_tilde_est            │
                                 │
plan_step5.py                   │
   ↓                            │
step5_output.npy                │
   ├── H_l_est                  │
   └── errors                   │
                                 │
[验证 H_l_est ≈ H_true] ◄───────┘
```

---

## 7. 如何运行整个流程

打开终端，进入项目目录：

```bash
cd d:\keyan\tongxindizhi\plan\core
python test_random_pilot.py
python verify_random_pilot.py
python plan_step4.py
python plan_step4b.py    # 可选：拆分 alpha 为 tau, g, eta
python plan_step5.py
```

**预期输出**：
```
Best: Gaussian, H error=0.0000
Step 1: H_err=0.000000, Toep_z rank=2, H rank=2
Step 2: C-1 max||mu||=0.999999
Step 3: avg_err=0.000025
alpha error: 0.002663 OK
H error: 0.001542 OK
```

---

## 8. 进一步学习资源

| 资源 | 说明 |
|------|------|
| `channel.py` 详细讲解 | 见 `channel讲解.md` |
| `test_random_pilot.py` 详细讲解 | 见 `test_random_pilot讲解.md` |
| `verify_random_pilot.py` 详细讲解 | 见 `verify_random_pilot讲解.md` |
| `plan_step4.py` 详细讲解 | 见 `plan_step4讲解.md` |
| `plan_step4b.py` 详细讲解 | 见 `plan_step4b讲解.md` |
| `plan_step5.py` 详细讲解 | 见 `plan_step5讲解.md` |
| 项目根目录的 `plan.md` | 原始方案文档 |
| 项目根目录的 `plan算法.md` | 算法详细方案 |

---

## 9. 一句话总结整个项目

**用凸优化和随机信号，从接收信号中"反推"水声信道的多径结构（频率、延迟、增益）**——理论保证完整、精度极高、实现简洁。
