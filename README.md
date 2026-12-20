# Ledgered Attention — reproducibility artifact (Draft v0.2, December 20, 2026)

This repository is the reproducibility artifact for **Ledgered Attention: A Formalized Wedge-Product Law and an Exact Expressivity Boundary for Nonnegative Gated Writes**, Draft v0.2, December 20, 2026. The manuscript source is [`paper/main_v0.2.tex`](paper/main_v0.2.tex). The compiled PDF is not included in this export.

## Rebuild the Lean development

Requires [elan](https://github.com/leanprover/elan). The pinned toolchain is `leanprover/lean4:v4.34.1`; Mathlib is pinned in `lakefile.toml` to revision `d13f23b723b8a846827a245b89c10fc7d3f11612`.

```bash
lake exe cache get   # optional: download prebuilt Mathlib oleans
lake build
lake env lean LedgeredAttention/Audit.lean   # axiom audit (#print axioms for each theorem)
```

On Windows, `scripts/verify.ps1` runs the recorded source scan, build and axiom audit. Its default build directory is a local Windows path; pass `-BuildDir` to use another directory. See section 4 below for the recorded output.

## Check the four-transition certificates

Pure standard library; PyTorch is not required.

```bash
python experiments/transition_certificate.py --verify-json
python -S experiments/transition_certificate.py --verify-json
```

The exact-rational checks are `python reference/numeric_check.py`. Other experiment scripts that need PyTorch are listed in `requirements.txt`.

## Independent replication

[`replication/grokbot/`](replication/grokbot/) holds the logs and environment record (`ENVIRONMENT.txt`) of an independent replication run on a separate Linux virtual machine (Debian 13, Lean 4.34.1, Python 3.13.5): clean Lean rebuild, axiom audit, per-module `leanchecker` kernel replay, exact-rational checks, expressivity counterexample search, certificate verification (including `python -S`), and section 4.6 reruns under `section46/`.

## Notes on this export

- Paths named in the paper's "Reproducibility and artifact map" are kept unchanged.
- Local absolute paths in a few logs were replaced by placeholders: `<local-project-dir>` in `experiments/logs/verify_*.log`, `<home>` in `replication/grokbot/toolchain_install.log`, and `<workspace>` in `replication/grokbot/section46/*.log`. Nothing else in those logs was changed. Original line endings (CRLF in several recorded logs) are preserved.
- `revision.diff` (a working diff of an earlier revision) is not included.

---

# LedgeredAttention — 账本注意力的 Lean 4 形式化工程

> 一句话：把一层「静态只读注意力 + 动态可写账本」线性化成 2×2 通道耦合后，有效耦合的
> 非互易（定向）缺陷被一个**楔积定律**定价：
> `defect(A + c bᵀ/(1−d)) = wedge(q,k) + wedge(c,b)/(1−d)`；
> 两寄存器账本在读写互易（`C = Bᵀ`）时：`defect = det(B)·(D12 − D21)/det(I − D)`。
> 对称读写的账本不产生定向性（no-go）——定向状态更新必须来自读写楔积或账本自身的时间箭头。

- Lean 工具链：`leanprover/lean4:v4.34.1`（Mathlib v4.34.1，rev `d13f23b723b8a846827a245b89c10fc7d3f11612`）
- 状态：**全部构建通过（clean rebuild，见 §4），41 条 theorem，0 `sorry`，无自定义 `axiom`**；
  `#print axioms` 显示 41/41 只依赖 `propext, Classical.choice, Quot.sound`。
- `leanchecker` 内核重放：**未完成**（本轮 `verify.ps1` 用 `-SkipChecker`；单独尝试无参数 `lake env leanchecker` 会扫描全部依赖，>5 分钟仍未完成已中止；建议后续定向检查本库模块）。
- 实验侧：**本机已装 `torch 2.16.0+cpu`（无 CUDA），四个实验脚本的 ledger 路径与 exp1/2/4 的 transformer 基线均完成了 CPU smoke test（默认结构 1–2 步，以及正式结构 `--layers 3 --registers 8` 的 2 步 smoke），均只证明形状/dtype/前向/反向/审计返回不报错；loss/acc 均为随机水平，不是实验结果**。全仓库无 numpy 依赖。正式训练尚未开始（见 §5.3）。
- 表达力定理：第一轮纸面草图 + 反例搜索已完成（`docs/expressivity_sketch.md`、`experiments/expressivity_counterexamples.py`）；C1（线性化模型不能模拟 2 状态 toggle）与 C2 探针单步障碍（非负 one-hot + 有界 gate/candidate 的凸组合写不能翻转 argmax，含 shared 标量在无 `Σa=1` 下的加强版）均已形式化进 Lean（`Expressivity.lean`，共 5 条 theorem）。exp0 toy toggle 实测（`experiments/exp0_toggle.py`）只支持 L3 方向：`post_read + mlp` toy 外推到 T=256，但 L3 仍是**构造草图 + toy 数值支持（未证）**；`post_read + linear` 在训练长度 T=8 也能拟合到 ~100%，原草图 §3.3「线性头仍不能」的强主张已被数值反例推翻，详见 §5.3。强制 one-hot 的两个 linear 解已补四转移穷举证书 + 归纳（`experiments/transition_certificate.py`，§5.3）。
- 同名前作：`ledgered-transport`（物理侧账本输运）。
- 本次修订（2026-12-20）：只改文档、Lean 注释并新增四转移证书脚本，未改任何 theorem；未重跑 Lean clean rebuild（41/41 引自前次日志 `experiments/logs/verify_clean_41.log`）与 Torch 对齐脚本。

## 1. 目录与模块依赖

```
ledgered-attention/
├── lean-toolchain
├── lakefile.toml / lake-manifest.json
├── LedgeredAttention.lean            # 根：导入 Basic / Attention / Ledger / MatrixLedger / NChannel / Expressivity / Conjectures
├── LedgeredAttention/
│   ├── Basic.lean                    # 定义：Vec2、wedge、dot、Coupling、defect、IsReciprocal、
│   │                                 #   addC/transposeC/mulC/identC/detC/detI、attn、ledgerScalar、
│   │                                 #   effScalar、ledgerStep、oneMinus、ledgerInv、ledgerBlock、effFull
│   ├── Attention.lean                # 静态注意力项的楔积：defect(attn q k) = wedge q k 及推论
│   ├── Ledger.lean                   # 主定理 v1（标量账本，显式前提 1−d≠0）+ no-go 推论 + 稳态 + 数值见证
│   ├── MatrixLedger.lean             # 主定理 v2（两寄存器账本，Schur 消去）+ no-go + 数值见证
│   ├── NChannel.lean                 # n 通道推广：Matrix (Fin n) (Fin n) ℝ 上的矩阵楔积定律 + 两层 no-go + 2×2 夹心恒等式
│   ├── Expressivity.lean             # 表达力边界：C1 线性化 toggle 不可能 + C2 非负 one-hot 单步写障碍（5 条 theorem）
│   ├── Conjectures.lean              # 开问题陈述（只定义 Prop：LedgerWriteCapBound）
│   └── Audit.lean                    # 41 条 #print axioms 逐条审计
├── scripts/
│   ├── verify.ps1                    # 一键验收：源码扫描 → lake build → 审计 → 集合比对
│   └── audit_output.txt              # 实际审计输出存档
├── reference/
│   ├── model.py                      # PyTorch 参照实现（双账本模型 + Transformer 基线）【需 torch】
│   ├── numeric_check.py              # 纯标准库精确有理数核对（已跑通）
│   └── __init__.py
├── experiments/
│   ├── exp1_state_tracking.py        # S5 词问题 / 长度外推（【需 torch】）
│   ├── exp2_mqar.py                  # MQAR 精确召回
│   ├── exp3_audit_provenance.py      # 反事实干预审计
│   ├── exp4_scaling.py               # 缩放骨架（隐状态合成语言 LM）
│   ├── exp0_toggle.py                # toy toggle/cycle3：write_input × write_controller × norm 消融 + 地址诊断
│   ├── l2b_onehot_probe.py           # 受约束 one-hot K=2 探针：shared/per_register × linear/mlp × dense/onehot 读
│   ├── expressivity_counterexamples.py  # 表达力反例搜索（纯 stdlib；C1 线性化反例 + C2 单层参考实现数值证据）
│   └── logs/                         # 本轮 exp0 与 verify 的运行日志（原始输出存档）
├── docs/
│   └── expressivity_sketch.md        # 表达力定理：纸面证明草图与反例搜索（第一轮，2026-12-19；含 exp0 回填）
└── requirements.txt
```

依赖 DAG：`Basic → {Attention, Conjectures}`，`Attention + Basic → {Ledger, MatrixLedger}`；
`NChannel.lean` 与 `Expressivity.lean` 只依赖 `Basic` 与 Mathlib 矩阵库；`Audit.lean` 独立读取全部 theorem。

## 2. 蓝图表（41 条 theorem，全部 proved）

**28 → 36 的增量来源**（上一轮审阅要求的对照）：前 28 条**定理名全部保留**（其中 `Ledger.lean` 的 5 条 v1 主定理/推论 `ledgerScalar_defect`、`wedge_law_ledgered_attention`、`effScalar_reciprocal_of_wedge_zero`、`effScalar_nonrecip_imp`、`ledgerScalar_no_wedge_of_reciprocal` 按审阅意见**新增显式前提 `hd : 1 − d ≠ 0`**，陈述因此收紧；其余 23 条陈述不变），本轮新增 `NChannel.lean` 8 条：
* 一般 n 通道结构定理 3 条：`skewDefect_symm_plus`、`ledger_inv_diff`、`skewDefect_with_inverse`；
* 一般 n 通道 no-go 相关 4 条：`symm_of_symmetric_ledger_matrix`（no-go 1）、`outer_sandwich_eq`（逐元素证明引理）、`outer_transpose_mul_outer_symm`（no-go 2 核心）、`symm_effFull_of_outer_B`（no-go 2 主陈述）；
* 2×2 特化恒等式 1 条：`sandwich_skew2`。

分组计数：Basic/Attention 6 + Ledger 11 + MatrixLedger 11 + NChannel 8 = 36；再加 `Expressivity.lean` 5 条（C1 两条 + C2 探针三条）= **41**。

### 2.1 Basic / Attention（静态账本项）

| Lean 名称 | 陈述 | 状态 |
|---|---|---|
| `defect_eq_zero_iff` | `defect T = 0 ↔ IsReciprocal T`（`defect T = T12 − T21`） | ✅ proved |
| `defect_attn` | 线性化注意力耦合 `A_ij = q_i k_j` 的缺陷 = 查询—键楔积 `wedge q k` | ✅ proved |
| `attn_reciprocal_iff` | 注意力耦合互易 ⇔ `wedge q k = 0` | ✅ proved |
| `attn_self_reciprocal` | `q = k`（自耦合）⇒ 注意力必互易 | ✅ proved |
| `attn_reciprocal_of_key_smul` | `k = t·q`（共线）⇒ 注意力必互易 | ✅ proved |
| `defect_addC` | 缺陷对逐项加法可加：`defect(A+B) = defect A + defect B` | ✅ proved |

### 2.2 Ledger（主定理 v1：标量账本）

| Lean 名称 | 陈述 | 状态 |
|---|---|---|
| `ledgerScalar_defect` | 标量账本项缺陷 = `wedge c b / (1 − d)`（显式前提 `hd : 1 − d ≠ 0`） | ✅ proved |
| `wedge_law_ledgered_attention` | **主定理 v1**：`defect(effScalar q k b c d) = wedge q k + wedge c b/(1−d)`（显式前提 `hd : 1 − d ≠ 0`） | ✅ proved |
| `effScalar_reciprocal_of_wedge_zero` | 两端楔积为零 ⇒ 有效耦合互易（no-go；显式前提 `hd : 1 − d ≠ 0`） | ✅ proved |
| `effScalar_nonrecip_imp` | 有效耦合非互易 ⇒ `wedge q k ≠ 0 ∨ wedge c b ≠ 0`（显式前提 `hd : 1 − d ≠ 0`） | ✅ proved |
| `ledgerScalar_no_wedge_of_reciprocal` | 读写互易（`c = b`）的标量账本零定向性（显式前提 `hd : 1 − d ≠ 0`） | ✅ proved |
| `ledgerFixedPoint` | 账本稳态：`s = d·s + ⟨b,x⟩`、`1−d ≠ 0` ⇒ `s = ⟨b,x⟩/(1−d)`（Schur 消去） | ✅ proved |
| `witness_qk_wedge` | 数值见证：`q=(1,0), k=(0,1)` ⇒ `wedge q k = 1` | ✅ proved (`norm_num`) |
| `witness_cb_wedge` | 数值见证：`c=(2,0), b=(0,1)` ⇒ `wedge c b = 2` | ✅ proved |
| `witness_defect` | 数值见证：`d=1/2`，直接展开 `defect(effScalar …) = 5`（= 1 + 2/(1/2)） | ✅ proved |
| `witness_via_law` | 把同一组参数 `(q,k,b,c,d)` 显式代入主定理（含 `hd` 证明） | ✅ proved |
| `witness_from_law` | 由主定理 + 楔积数值得到 5，与直接计算交叉一致 | ✅ proved |

> 数值见证 `5` 的完整参数：`q=(1,0), k=(0,1), b=(0,1), c=(2,0), d=1/2`（`wedge q k = 1`，`wedge c b = 2`，`2/(1−1/2)=4`，总 `5`）。
> 前作 `ledgered-transport` 上一轮的见证 `1/2` 是另一组对象：3 通道输运矩阵取 `λ=(1,0), γ=(0,1/2), a_II=2` 得 `2·((1/2)·1 − 0)/2 = 1/2`；它对应的是前作的 `wedge`/Schur 公式，不是本工程主定理 v1 的见证。

### 2.3 MatrixLedger（主定理 v2：两寄存器账本 / Schur 消去）

| Lean 名称 | 陈述 | 状态 |
|---|---|---|
| `oneMinus_mul_ledgerInv` | `(I − D)(I − D)⁻¹ = I`（`detI D ≠ 0`） | ✅ proved |
| `ledgerBlock_defect_of_transpose` | **账本楔积律**：`C = Bᵀ` 时 `defect(C(I−D)⁻¹B) = det(B)·(D12−D21)/det(I−D)` | ✅ proved |
| `effFull_defect_of_transpose` | **主定理 v2**：`A` 互易且 `C = Bᵀ` 时全耦合缺陷同上 | ✅ proved |
| `effFull_reciprocal_of_symmetric_ledger` | **对账账本 no-go**：`A` 互易、`C=Bᵀ`、`D12=D21` ⇒ `effFull` 互易 | ✅ proved |
| `effFull_reciprocal_of_detC_zero` | 写矩阵降秩（`det B = 0`）⇒ 同样无定向性 | ✅ proved |
| `effFull_nonrecip_imp` | 非互易 ⇔ 逆否：必须 `D12 ≠ D21` 且 `det B ≠ 0` | ✅ proved |
| `witness2_detI` / `witness2_detB` | 见证 `D=[[0,1],[0,0]], B=I`，`A=0`：`det(I−D)=1`, `det B=1` | ✅ proved |
| `witness2_defect` | 直接计算 `defect(effFull zeroC B Bᵀ D) = 1`（`= det B·(D12−D21)/det(I−D) = 1·1/1`） | ✅ proved |
| `witness2_via_law` | 把见证显式代入主定理 v2 | ✅ proved |
| `witness2_from_law` | 由主定理 v2 + 数值得到 1，与直接计算交叉一致 | ✅ proved |

### 2.4 NChannel（一般 n 通道推广，`Matrix (Fin n) (Fin n) ℝ`）

设定：`A, B, D, M : Matrix (Fin n) (Fin n) ℝ`，`T := A + Bᵀ * M * B`（读写互易 `C = Bᵀ`），
`skewDefect T := T − Tᵀ`，`outer u v := u vᵀ`，`skew2 s := [[0,s],[−s,0]]`，`det2 X := X₀₀X₁₁ − X₀₁X₁₀`。

| Lean 名称 | 陈述 | 状态 |
|---|---|---|
| `skewDefect_symm_plus` | `A = Aᵀ` ⇒ `skewDefect (A + Bᵀ M B) = Bᵀ (M − Mᵀ) B` | ✅ proved |
| `ledger_inv_diff` | `(I−D)M = 1`、`M(I−D) = 1` ⇒ `M − Mᵀ = M (D − Dᵀ) Mᵀ`（证明实际只用右逆 + 转置） | ✅ proved |
| `skewDefect_with_inverse` | **主定理（n 通道）**：`A = Aᵀ` 且 `M` 为 `I−D` 双边逆 ⇒ `skewDefect T = Bᵀ M (D − Dᵀ) Mᵀ B` | ✅ proved |
| `symm_of_symmetric_ledger_matrix` | **no-go 1（n 通道）**：`A = Aᵀ`、`M` 双边逆、`D = Dᵀ` ⇒ `T = Tᵀ` | ✅ proved |
| `outer_sandwich_eq` | 引理：`((outer u v)ᵀ M (outer u v)) i j = (∑ k, ∑ l, u k * M k l * u l) * v i * v j` | ✅ proved |
| `outer_transpose_mul_outer_symm` | 秩一核心：`(outer u v)ᵀ M (outer u v)` 对任意 `M`（不要求可逆、不要求 `D` 对称）对称 | ✅ proved |
| `symm_effFull_of_outer_B` | **no-go 2（n 通道）**：`B = outer u v`（秩 ≤ 1）且 `A = Aᵀ` ⇒ `A + Bᵀ M B` 对任意 `M` 对称 | ✅ proved |
| `sandwich_skew2` | 2×2 恒等式：`(Xᵀ (skew2 s) X) i j = det2 X * skew2 s i j`（即 `Xᵀ N X = det(X) • N`） | ✅ proved |

> 前提核对（审阅要求）：`skewDefect_with_inverse` 的签名带 `(hA : A = Aᵀ)`，`symm_effFull_of_outer_B` 的签名也带 `(hA : A = Aᵀ)`；没有 `A = Aᵀ` 时公式会多出 `skewDefect A` 项（见 `skewDefect_symm_plus`），所以两条定理的陈述都不是「无条件对任意 A」。
>
> 注：`skewDefect_with_inverse` 的 RHS 因子顺序是证明的自然产物。`ledger_inv_diff` 说明
> `M − Mᵀ = M(D−Dᵀ)Mᵀ`，故 `T = Tᵀ ⇔ Bᵀ M (D−Dᵀ) Mᵀ B = 0`：`D = Dᵀ` 时立得 no-go 1。
> no-go 2 另有一条更短的路径：`B = u vᵀ` 时 `Bᵀ M (D−Dᵀ) Mᵀ B = (uᵀ M (D−Dᵀ) Mᵀ u) v vᵀ`，
> 而 `M(D−Dᵀ)Mᵀ` 反对称故该标量为 0；本模块的 `symm_effFull_of_outer_B` 走的是逐元素直接证明，
> 不需要 `M` 可逆或 `M` 是 `(I−D)⁻¹`，因此还覆盖「`B = u vᵀ` 且 `M` 任意」。

### 2.5 Expressivity（表达力边界：C1 + C2 探针单步障碍，5 条）

**C1（线性化模型）** 设定：`D : Matrix (Fin n) (Fin n) ℝ`，`b0 b1 q0 q1 : Fin n → ℝ`，四式分别为「符号 0 保持」`D q0 + b0 = q0`、`D q1 + b0 = q1` 与「符号 1 翻转」`D q0 + b1 = q1`、`D q1 + b1 = q0`。

| Lean 名称 | 陈述 | 状态 |
|---|---|---|
| `linear_toggle_impossible` | 若线性化递推 `D *ᵥ · + b_a` 实现 2 状态 toggle，则 `q0 = q1`（任意维数 `n`、任意输入编码、任意状态编码） | ✅ proved |
| `linear_toggle_no_encoding` | 若 `q0 ≠ q1`，则不存在 `D, b0, b1` 实现 2 状态 toggle（即 `False`） | ✅ proved |

> 证明：前两式相减得 `D (q1 − q0) = q1 − q0`，后两式相减得 `D (q1 − q0) = q0 − q1`，于是 `2(q1 − q0) = 0`，在 ℝ 上 `q0 = q1`。
> 与正面定理互补：非互易性（楔积定价）由线性化模型承担；C1 排除的是「同一符号依赖当前状态产生不同置换」的线性递推（如 toggle），**不是**说线性模型全无表达能力（计数、累加等不在 C1 否定范围内）；toggle 这类状态依赖置换任务需要非线性门控写。

**C2（受约束 one-hot 探针写更新）** 定义：
`oneHotState q : Fin n → ℝ` 为第 `q` 位等于 1、其余为 0 的状态；
`gatedWrite a g c s k = (1 − a_k g_k) s_k + a_k g_k c_k`。

- **一般 per-register 形式**：地址 `a ≥ 0` 且 `∑ a = 1`（softmax 地址）、gate `0 < g_k < 1`、candidate `0 ≤ c_k < 1`（非负有界 candidate，覆盖 sigmoid、截断/有界 ReLU 等；普通无界 ReLU 不满足上界）。
- **shared 标量加强形式**：gate/candidate 为共享标量 `0 < g < 1`、`0 ≤ c ≤ 1`，且仅要求各地址权重有上界 `a_k ≤ 1`（**不需要** `∑ a = 1`，也不需要 `a ≥ 0`）。

| Lean 名称 | 陈述 | 状态 |
|---|---|---|
| `onehot_nonneg_write_preserves_argmax` | 从 `oneHotState q` 出发，在 `a ≥ 0, ∑ a = 1, 0 < g < 1, 0 ≤ c < 1` 下，写后任意 `k ≠ q` 都满足 `gatedWrite … k < gatedWrite … q`；旧活动寄存器仍是严格最大 | ✅ proved |
| `onehot_nonneg_flip_impossible` | 对任意目标 `q' ≠ q`，写后 `gatedWrite … q' < gatedWrite … q`，故单步内不可能翻转到 `q'` | ✅ proved |
| `onehot_shared_scalar_no_sum_no_flip` | 即使去掉 `∑ a = 1`（地址解耦），只要 `a_k ≤ 1` 且 gate/candidate 是共享标量 `0 < g < 1, 0 ≤ c ≤ 1`，对任意 `k ≠ q` 仍有 `gatedWrite … k < gatedWrite … q`，单步翻转仍不可能 | ✅ proved |

> 证明即不等式链：非活动座 `s'_k = a_k g_k c_k < a_k`（当 `a_k > 0`；`a_k = 0` 时 `s'_k = 0 < s'_q`）；活动座 `s'_q = 1 − a_q g_q (1 − c_q) ≥ 1 − a_q`；任意 `k ≠ q` 有 `a_k ≤ 1 − a_q`（`∑ a = 1` 且 `a ≥ 0`），故 `s'_k < s'_q`。
> shared 加强版：`s'_k = a_k g c ≤ g c < 1 − g(1−c) ≤ 1 − a_q g(1−c) = s'_q`（用 `a_k ≤ 1, g < 1, c ≤ 1`），因此 shared 模式下障碍不只来自 `Σa=1`，还来自「地址权重 `a_k ≤ 1` + 共享标量 gate/candidate」。
> **范围（已对齐完整 `LedgeredLayer`）**：C2 定理本身针对 `oneHotState` + `gatedWrite` 的单步写更新；`reference/model.py` 的 `LedgeredLayer` 逐坐标 `d` 恰好是 K 寄存器 shared-scalar 写 `s'_{k,d}=(1-a_k g_d)s_{k,d}+a_k g_d c_d`（`addr=softmax∈[0,1]` 跨寄存器、跨坐标共享；`gate=sigmoid` 与 `cand` 按坐标、跨寄存器共享）。因此**仅当 `cand_bounds="sigmoid"`**（`0<c_d<1`）时，每个坐标的 one-hot 切片满足 `onehot_shared_scalar_no_sum_no_flip` 的全部前提，单步 argmax 不能翻转；**默认 `cand_bounds="tanh"` 允许 `c_d<0`，不在定理覆盖范围内**，且存在真实单步翻转反例（§5.3 对齐记录）。**多步分模型**：无强制投影的完整层写后状态软化，单步定理不能直接迭代；强制 one-hot 探针每步硬投影重建 `oneHotState` 前提，单步定理可归纳到任意多步（硬投影改变前向状态机，ST 只近似反向梯度）。与 C1 互补：C1 排除线性化递推对状态依赖置换的模拟，C2 排除非负凸组合写下的单步 one-hot 翻转。

### 2.6 开问题（仅陈述，不被任何 theorem 引用）

| 名称 | 陈述 | 状态 |
|---|---|---|
| `LedgerWriteCapBound` | **账本写入容量界（物理/学习动力学输入）**：`|wedge c b| ≤ κ·writeFlux`。`writeFlux → 0` ⇒ 账本定向项消失 | ⬜ open（`Conjectures.lean` 的 `def … : Prop`） |

## 3. 两条主定理 → 架构设计含义

1. **静态项**（`defect_attn`）：线性化注意力的定向性恰好是查询—键楔积 `q ∧ k`；`q = k` 或共线 ⇒ 互易。
2. **动态账本项**（`wedge_law_ledgered_attention`）：单寄存器账本贡献 `c ∧ b /(1 − d)`——读向量 `c` 与写向量 `b` 的楔积除以记忆时间常数。读写同源（`c = b`）⇒ 零贡献。
3. **两寄存器账本**（`effFull_defect_of_transpose`）：即便 `C = Bᵀ`（读写互易），只要账本自映射有时间箭头（`D12 ≠ D21`，写一次/擦除不可逆）且写矩阵满秩，就仍有定向性 `det(B)·(D12 − D21)/det(I − D)`；`D` 对称或 `det B = 0` 时归零（`effFull_reciprocal_of_symmetric_ledger` / `effFull_reciprocal_of_detC_zero`）。

**可证伪的消融预测**（对应前一条回答）：把账本的 `C` 强制为 `Bᵀ` 且 `D` 对称（对称化读写），模型的状态追踪成绩应显著下降，而普通语言建模损失几乎不变。若实验没有出现这个分离，这套定价就是错的。

**设计清单**（由定理反推）：
- 写与读不能互为转置（`C ≠ Bᵀ`，即写入的映射/门控与读出不同源）；
- 账本自映射必须带时间箭头（写一次 / erase-before-write，使 `D` 非对称）；
- 写矩阵须满秩（`det B ≠ 0`），否则账本退化为标量（rank-1）对称项；
- 记忆不能无限长（`1 − d ≠ 0`，见 §6 的边界说明）。

## 4. 构建与复现

```powershell
# 需要 Lean 4 v4.34.1（elan）+ Mathlib v4.34.1 预编译 oleans
# 物理构建目录 D:\lean-pkgs\ledgered-attention\build，
# 其中 .lake\packages 是指向 D:\lean-pkgs\ledgered-transport\build\.lake\packages 的 Junction（复用 6.6 GB 预编译 Mathlib）
pwsh -NoProfile -File scripts\verify.ps1 -SkipChecker
```

本机备注（沿用前作踩坑）：工程源文件住在 C 盘项目目录，`.olean` 写到
`D:\lean-pkgs\ledgered-attention\build\`（C 盘项目目录里写 `.olean` 会被文件过滤拖到 >5 min/文件）。

`verify.ps1` 实测输出（2026-12-20，**删掉 `build\.lake\build` 后的全量 clean rebuild**，`-SkipChecker`；完整日志 `experiments/logs/verify_clean_41.log`）：

```
== 1. 源码扫描 (9 个 .lean 文件) ==
  [PASS] 无 "sorry" 出现 (hits=0)
  [PASS] 无 axiom/opaque 声明 (hits=0)
  [PASS] LedgerWriteCapBound 未被 Conjectures.lean 之外的文件引用 (hits=2, bad=0)
  源码中的 theorem/lemma 数: 41
== 3. lake build ==
  [PASS] lake build exit=0 time=49.1s : Build completed successfully (1266 jobs).
== 4. #print axioms 审计输出 ==
  审计输出条目数: 41
  [PASS] 审计条目数 = 源码 theorem 数 (41 vs 41)
  [PASS] 没有漏审的 theorem (missing=0)
  [PASS] 审计输出里没有多余条目 (extra=0)
  [PASS] 所有 theorem 的 axiom ⊆ {propext, Classical.choice, Quot.sound}
== ALL CHECKS PASSED ==
```

完整 41 条审计输出见 `scripts/audit_output.txt`（41/41 只依赖三条标准公理）。

> **job 数口径说明**：`886 jobs`（28 条、7 个 .lean 文件的 clean rebuild，38.9 s）→ `1265 jobs`（36 条、8 个 .lean 文件 + `NChannel.lean` 新导入的 Mathlib 模块的 clean rebuild，49.7 s）→ `1266 jobs`（38 条、9 个 .lean 文件，加入 `Expressivity.lean` 后的 clean rebuild，48.6 s）→ `1266 jobs`（40 条 / 41 条，同一 9 个 .lean 文件内追加 C2 系列 theorem，无新模块/新导入，clean rebuild 45.1 s / 49.1 s）。**均为全量 clean rebuild**；job 数是 `lake build` 的构建任务/依赖闭包计数，不是定理数（定理数 28 → 36 → 38 → 40 → 41），二者不要混读。

## 5. 参照实现与四个实验

### 5.1 已跑通（纯标准库，无 torch）

`reference/numeric_check.py` 用 `fractions.Fraction` 做精确有理数随机核对：

```
== 0. 标量账本数值见证 ==        defect(effScalar) = 5；wedge(q,k)+wedge(c,b)/(1-d) = 5
== 1. 标量楔积定律 ==            500/500
== 2. 两寄存器账本楔积定律 ==    500/500
== 3. 对账账本 no-go ==          200/200
== 4. 账本稳态方程 ==            200/200
ALL NUMERIC CHECKS PASSED
```

### 5.2 参照实现（PyTorch，`reference/model.py`）

- `LedgeredLayer`：静态只读账本（因果 KV attention）+ 动态账本（K 个寄存器，content-addressed 读、门控替换写 `s ← (1−g)⊙s + g⊙Δ`、寄存器 owner token id 记录）；
- `LedgeredAttentionLM`：深度固定（`n_layers`），沿序列时间逐 token 递推（参考实现用循环便于核对语义；正式训练可改 chunk-parallel）；
- `TransformerLM`：同 d_model/层数位置编码对照基线；
- 与 Lean 定义的映射写在 `reference/model.py` 的文档字符串里。
- 表达力探针开关（`LAConfig`）：`write_input ∈ {"pre_read", "post_read"}`（默认 `pre_read`，即原实现；`post_read` 让写控制器看到读出后的 `LN1(x + read)`）、`write_controller ∈ {"linear", "mlp"}`（默认 `linear`，即原实现；`mlp` 为 `GELU(D → mlp_mult·D)` 隐层 + 三头）与 `norm ∈ {"layernorm", "rms", "none"}`（默认 `layernorm`；`rms` 为无参数 RMSNorm，`none` 为恒等，用于 LayerNorm 消融）；以及 `cand_bounds ∈ {"tanh", "sigmoid"}`（默认 `tanh`，保持原实现；`sigmoid` 即 `cand=σ(·)∈(0,1)` 非负，用于对齐 C2 单步障碍定理；参数数量不变）。默认配置的参数与行为不变。

> 本机现状（2026-12-19 晚）：已装 `torch 2.16.0+cpu`（Python 3.13.16，无 CUDA，无 numpy；torch 启动有 NumPy 警告但不影响 CPU 运行）。
> 安装备注：`pip install torch --index-url https://download.pytorch.org/whl/cpu` 在本机卡在元数据下载阶段（>10 分钟 0 字节），改为 `curl` 直接下载 132 MB 的 `torch-2.16.0+cpu-cp313-cp313-win_amd64.whl`（约 7 分钟）再用清华 PyPI 镜像装依赖（`sympy/fsspec/networkx/jinja2/filelock/typing-extensions`），成功安装。
> 四个实验脚本（ledger + transformer 两条路径）均已通过 CPU smoke test；**smoke 只证明代码能跑通（无形状/dtype/反向传播错误），1–2 步的 loss/acc 是随机水平，不构成实验结果**。

### 5.3 四个实验（最小脚本，均需 torch）

| 脚本 | 测什么 | 对照 | Kill criterion |
|---|---|---|---|
| `exp1_state_tracking.py` | S5 词问题（120 类），32 训练 → 96 外推 | 同 d_model 的 deeper Transformer | ledger 模型不能在更浅深度、更少 token（无 CoT）下达到对照，或不能长度外推 |
| `exp2_mqar.py` | MQAR（16 pairs / 8 queries） | 全 attention Transformer | 相对对照掉点 → 静态账本没保住精确召回 |
| `exp3_audit_provenance.py` | last-write-wins 任务 + 反事实干预；sensitivity argmax / 模型 owner 命中率 vs `1/(T−1)` | 随机基线 | provenance 只有随机水平 → 「审计一等公民」失效 |
| `exp4_scaling.py` | 隐状态合成语言 next-token LM，同参数量/同 token 预算 | Transformer | 1.2× FLOPs 内追不平 Transformer → 放弃主方向 |

**CPU smoke test 记录（2026-12-19，`torch 2.16.0+cpu`，仅运行验证，非实验结果）：**

| 脚本 | 命令（缩略） | 退出码 | 输出（约 2 步，随机水平） |
|---|---|---|---|
| `exp3_audit_provenance.py` | `--steps 2 --batch 2 --T 16 --d_model 8 --layers 2` | 0 | `[exp3] layers=2 params=2512`；step 2 loss=2.367 acc=0.152；任务 acc=0.117；sens-argmax hit=0.312；model-owner hit=0.016；random 0.067 |
| `exp1_state_tracking.py` | `--steps 2 --batch 2 --d_model 8 --layers 2 --T_train 8 --T_eval 8 16` | 0 | `[exp1] params=3432`；step 2 loss=5.211；final T=8 acc=0.001，T=16 acc=0.006 |
| `exp2_mqar.py` | `--steps 2 --batch 2 --d_model 8 --layers 2 --n_pairs 4 --n_queries 2 --n_keys 8 --n_vals 8` | 0 | `[exp2] params=2608`；step 2 loss=2.961 acc=0.074；final acc=0.055 |
| `exp4_scaling.py` | `--steps 2 --batch 2 --d_model 8 --layers 2 --T 16` | 0 | `[exp4] params=2489`；step 2 loss=2.362 ppl=10.62；final eval loss=2.313 ppl=10.10 |
| 三个 transformer 基线 | `--model transformer --steps 1`（同尺寸） | 0 | exp1 params=35624 loss=4.886；exp2 params=34800 loss=3.168 acc=0.066；exp4 params=34681 loss=2.661 ppl=14.31 |

> 说明：四个脚本（含 4 个实验文件）只 `import torch` / `torch.nn.functional`，**不依赖 numpy**（全仓库 grep 无 `numpy`/`np.` 引用）；torch 启动时的 NumPy 警告不影响运行。
>
> 结论：**代码路径通了，实验本身还没做**。下一步是选一台有 GPU 的机器按默认超参跑 exp3（`--steps 800 --batch 64 --d_model 64 --layers 3 --registers 8 --T 24`），再跑 exp1/exp2/exp4。

**结构性 smoke（对齐正式配置的 registers=8、layers=3，仍为 2 步随机水平，非实验结果）：**

| 脚本 | 命令（缩略） | 退出码 | 输出（约 2 步） |
|---|---|---|---|
| `exp3_audit_provenance.py` | `--steps 2 --batch 2 --T 16 --d_model 8 --layers 3 --registers 8` | 0 | params=3672；loss=2.854 acc=0.105；task acc=0.109；sens hit=0.141；model-owner hit=0.016；random 0.067 |
| `exp1_state_tracking.py` | `--steps 2 --batch 2 --d_model 8 --layers 3 --registers 8 --T_train 8 --T_eval 8` | 0 | params=4592；loss=5.504；final T=8 acc=0.017 |
| `exp2_mqar.py` | `--steps 2 --batch 2 --d_model 8 --layers 3 --registers 8 --n_pairs 4 --n_queries 2 --n_keys 8 --n_vals 8` | 0 | params=3768；loss=2.406 acc=0.090；final acc=0.102 |
| `exp4_scaling.py` | `--steps 2 --batch 2 --d_model 8 --layers 3 --registers 8 --T 16` | 0 | params=3649；loss=2.514 ppl=12.36；final eval loss=2.436 ppl=11.43 |

> 注：`--layers 3 --registers 8` 与正式 exp3 的结构一致，`d_model=8 / T=16 / batch=2 / steps=2` 仍为 smoke 规模；正式超参（d_model=64, T=24, batch=64, steps=800）尚未跑。

**表达力探针 `exp0_toggle.py`（toy toggle/parity，非正式实验；2026-12-19）：**

任务：token ∈ {0,1}，0 保持、1 翻转；逐位置预测前缀奇偶性（`y_t = y_{t−1} XOR x_t`）。配置：1 层、1 寄存器、`d_model=16`、2 头、`steps=400`、`batch=64`、`T_train=8`、AdamW lr=2e-3；表内是 token 准确率（seed=0，除注明外），`T=8` 是训练长度。

| `write_input` | `write_controller` | params | T=8 | T=16 | T=32 | T=64 | T=128 | T=256 |
|---|---|---|---|---|---|---|---|---|
| `pre_read` | `linear`（原默认） | 4211 | 0.864 | 0.682 | 0.590 | 0.544 | — | — |
| `pre_read` | `mlp` | 6883 | 0.799 | 0.657 | 0.579 | 0.540 | — | — |
| `post_read` | `linear` | 4211 | 1.000 | 0.995 | 0.830 | 0.662 | — | — |
| `post_read` | `mlp`（L3 方向 toy） | 6883 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- `post_read + mlp` 3 个种子（0/1/2）在 T=8 都到 1.000；seed 0 外推到 T=256 仍 1.000（`experiments/logs/exp0_post_read_mlp*.log`）。
- `post_read + linear` 3 个种子 T=8 为 1.000 / 0.996 / 1.000；但长度外推不稳定且随长度衰减：seed 0 在 T=32/64 降至 0.830/0.662；seed 2 在 T=32/64/128/256 为 0.990/0.936/0.851/0.715（`exp0_post_read_linear*.log`）。
- **诚实更正**：草图 §3.3 原先声称「`post_read` + 单线性头仍不能表示 toggle（线性不可分 + 秩一写权重）」。数值结果**推翻了这个强主张**：`post_read + linear` 至少能在有限长度上拟合到 ~100%。可能原因：单寄存器（K=1）时地址恒为 1，不存在秩一写权重的跨寄存器干扰；`sigmoid/tanh` 作用在「token 嵌入 + 读出状态 + 经 LayerNorm」的线性组合上，对状态向量本身已是非线性映射，加上 LayerNorm/注意力分支，二维平面上的 XOR 不可分论证不足以排除高维/归一化后的可分性。目前能站得住的表述只能是较弱的现象陈述：**线性头可以拟合训练长度，但长度外推会随 T 退化；2 层 MLP 在 toy 上稳定外推到 256**。更强的分离命题仍待纸面证明或更大规模反例搜索。
- 局限：只测了 1 层/1 寄存器/d=16 的 toy；无正则、单次 400 步；不是正式实验结果，也不构成对 L3 命题的证明（只说明该结构在 toy 上可学）。

**追加探针（2026-12-19，`exp0_toggle.py` 扩展 `--task cycle3 --norm ... --diag`）：**

- **3 状态 cycle**（token 0 保持、1 前进 mod 3；其余同 exp0，seed 0）：

| 配置 | T=8 | T=16 | T=32 | T=64 |
|---|---|---|---|---|
| `pre_read + linear`（layernorm） | 0.907 | 0.642 | 0.492 | 0.412 |
| `post_read + linear`（layernorm） | 1.000 | 0.979 | 0.747 | 0.547 |
| `post_read + linear`（`norm=rms`） | 0.995 | 0.767 | 0.552 | 0.446 |
| `post_read + linear`（`norm=none`） | 1.000 | 0.971 | 0.582 | 0.404 |
| `post_read + mlp`（layernorm） | 1.000 | 1.000 | 1.000 | 1.000 |

  LayerNorm 消融：去掉 LN / 换无参数 RMS 没有让线性头更强，说明线性头拟合训练长度的能力并非来自 LN（`sigmoid/tanh` 本身对状态非线性），瓶颈在长度外推的误差累积。
- **受约束 one-hot K=2 探针**（`experiments/l2b_onehot_probe.py`，独立脚本，600 步，T_train=8，seed 0；成功判据：argmax(s)=target ∧ max(s)≥0.95 ∧ |Σs−1|≤0.05，日志 `experiments/logs/l2b_probe_*.log`）：
  - `linear+shared+dense`：T=8 任务 acc=1.000，但 exact one-hot=0（state 非 one-hot，sum_err=0.812），靠软状态绕开约束；
  - `mlp+shared+dense`：退化为恒定 one-hot q0（q0=1.000, q1=0.000, state1_frac=0），任务 acc=0.483（随机）；
  - `linear/mlp+per_register+dense`：任务 acc=0.692/0.702，exact=0，状态漂出 [0,1]（mean_max 为负）；per-register 也没能实现精确 one-hot；
  - `read=onehot` 四组全部停在随机或恒定态：hard argmax 读出切断 loss 对状态的梯度，属于优化/可微性问题，不能用来判断 one-hot 读下的表达力。
  - 结论：共享标量 gate/cand 的障碍方向成立，但当前探针下 per-register 未救回精确 one-hot（还受 softmax 写地址归一化 + sigmoid/tanh 上界 + 凸组合更新的限制）；`exact_onehot` 必须与 q0/q1 分项 exact、state1_frac、任务 acc 联读，否则会被恒定 q0 误导。
- **强制 one-hot（straight-through，tanh 候选）复核**（`--force_onehot --read_st`，600 步，seed 0，日志 `l2b_probe_forced_*.log`）：`linear+shared` 在 read=dense 与 read=onehot(+st) 下 T=8 acc=exact=1.000 且外推到 T=64 仍 1.000；10 seeds 中 dense 3/10、onehot 1/10 成功。诊断显示翻转步 raw 两坐标均为负（q0→q1 raw=[−0.812, −0.065]，argmax 选中 q1）——负 raw + argmax 相对序绕开共享标量同号约束；但依赖 raw 越界为负，SGD 非稳定可学。
- **非负 candidate 复核**（`--cand_bounds sigmoid --force_onehot --read_st`，600 步，seed 0，日志 `l2b_probe_nonneg_*.log`）：8/8 配置（linear/mlp × shared/per_register × dense/onehot）全部塌缩到恒定 q0（acc=exact=0.483，state1_frac=0）。且有单步不可能证明，并已形式化进 Lean（`Expressivity.lean` 的 `onehot_nonneg_write_preserves_argmax`、`onehot_nonneg_flip_impossible`，以及 shared 标量加强版 `onehot_shared_scalar_no_sum_no_flip`）：对 one-hot 状态 `e_q`，非活动座 `s'_k=a_k g_k c_k < a_k`，活动座 `s'_q=1-a_q g_q(1-c_q) ≥ 1-a_q`，而 `a_{q'} ≤ 1-a_q`（`∑a=1`），故 `s'_{q'}<s'_q`，无法翻转（shared/per-register 均成立；前提 `a≥0, ∑a=1, 0<g<1, 0≤c<1`）。**更长预算**（3000 步，tanh，强制 one-hot）也没救回 MLP/per-register：mlp+shared 0.640，其余 ≤0.551。
- **写地址解耦复核（去掉 `Σa=1`）**（`--addr_mode decoupled --cand_bounds sigmoid --force_onehot --read_st`，`addr=sigmoid(W_addr z)` 每寄存器独立 ∈(0,1)，600 步，seed 0，日志 `l2b_probe_decoupled_nonneg_*.log`）：
  - **shared 4/4 仍恒为 q0**（acc=exact=0.483，state1_frac=0）；3000 步同样不变。原因不是 `Σa=1`，而是更强的共享标量障碍：`s'_k=a_k g c ≤ g c < 1−g(1−c) ≤ s'_q`（用 `a_k≤1, g<1, c≤1`），已形式化为 `onehot_shared_scalar_no_sum_no_flip`。
  - **per_register 可翻转但 SGD 非稳健**：5 seeds × 600 步、T=8 解出比例：`linear+dense` 2/5（seed 2,4）、`linear+onehot` 0/5（5 个 seed 均恒定 q0）、`mlp+dense` 3/5（seed 2,3,4）、`mlp+onehot` 2/5（seed 3,4）；解出的 seed 外推到 T=64 仍 acc=exact=1.000（`l2b_probe_decoupled_nonneg_per_register_*_seed*.log`；5-seed 汇总 `l2b_probe_decoupled_nonneg_multiseed.log`）。单 seed 0 的 3000 步长预算也未解出（≤0.551）。
  - 机制诊断（`linear+per_register+dense` seed 2，`l2b_probe_decoupled_nonneg_per_register_linear_dense_seed2_diag.log`）：q0→q1 翻转步 raw=[0.2574,0.7850]，两个写地址 `[0.9495, 0.9655]`（都接近 1，在 softmax 下不可能同时出现），旧寄存器被压低、新寄存器被抬高——地址解耦确实打开了 per-register 的翻转自由度。shared 无此自由度，解释了为何解耦只救 per_register。
- **K=2 地址诊断**：训练后的 `post_read + linear`（K=2, seed 0）write_addr 按 token 分流（token0 `[0.735, 0.265]`、token1 `[0.132, 0.868]`），read_addr 平均 `[0.350, 0.650]`、mean_max 0.742——两个寄存器都在使用，并未塌缩到单寄存器。因此 K=2 比 K=1 略稳不是退化解，可能来自 token 路由的两寄存器分工/额外容量。日志见 `experiments/logs/exp0b_K2_post_read_linear_diag.log`、`exp0_cycle3_*.log`。

#### 完整 `LedgeredLayer` 对齐检查（`experiments/align_full_layer.py`，2026-12-20）

实际 `LedgeredLayer.step` 的写更新为：
`addr = softmax(W_addr z)`（`(B,K)`，`a_k∈[0,1]`，`Σ_k a_k=1`，同一地址向量跨坐标 `D` 共享）；`gate = σ(W_gate z)`（`(B,D)`，按坐标 `d`、跨 `K` 寄存器共享）；`cand = tanh(·)` 或 `σ(·)`（`(B,D)`，同样按坐标、跨 `K` 共享）；`w = addr[:,:,None] * gate[:,None,:]`；`s' = (1-w)s + w cand[:,None,:]`。因此对每个坐标 `d`，K 个寄存器切片恰好是 shared-scalar 探针写：
`s'_{k,d} = (1 - a_k g_d) s_{k,d} + a_k g_d c_d`。

脚本用 `LAConfig(norm="none", write_controller="linear", d_model=2, n_heads=1, n_registers=2, ...)` 构造真实 `LedgeredLayer`，把 `w_addr/w_gate/w_val` 权重置零、用 bias 指定 `a,g,c`，手设 `cache["regs"]` 为 one-hot 后执行 `layer.step`。日志 `experiments/logs/full_layer_alignment.log`：

- **公式对齐**：实际写后状态与逐坐标 shared 公式最大误差 `5.960e-08`；`addr=[0.4,0.3,0.2,0.1]`、`gate=[0.8,0.5,0.2]`、`cand=[0.1,0.7,0.9]` 全部复现。
- **`cand_bounds="sigmoid"`**：200 次随机试验（`K=4,D=4,B=8`，one-hot 切片随机寄存器）中 argmax 翻转 `0/200`，公式误差 `≤5.960e-08`；但精确 one-hot 保持 `0/200`（例：`[1,0] → [0.775,0.225]`，argmax 仍在旧寄存器，但状态已软化）。所以定理给出的是**单步 argmax 不回退**，不是精确 one-hot 保持；对**无强制投影的完整层**不能直接链式推多步，而**强制 one-hot 探针**每步硬投影重建前提，单步定理可归纳到任意多步（硬投影改变前向状态机，ST 只近似反向梯度）。
- **默认 `cand_bounds="tanh"` 反例**：`K=2,D=2`，`addr≈[0.9999999,1e-7]`、`gate=0.952574`、`cand=-0.995055`，`regs` 从 `[[1,1],[0,0]]` 写后变为 `≈[[-0.9004,-0.9004],[-9.5e-8,-9.5e-8]]`，argmax 从 `[0,0]` 翻到 `[1,1]`。默认 `tanh` 不满足 `c_d≥0`，**不被 C2 定理覆盖**。
- **层间/输入说明**：`LayerNorm`、token 加法、注意力读出只改变 `a/g/c` 的取值，不改变 `a_k≤1, g_d∈(0,1), c_d∈(0,1)` 的界；`LedgeredAttentionLM` 每层有独立的 `cache["regs"]`，层与层之间不共享寄存器状态。但无强制投影的完整层层内多步后状态已非 one-hot，定理不直接迭代；强制 one-hot 探针的多步不可翻转则由归纳成立（见 §2.5）。
- **默认值决定（保持 `tanh`，不切换）**：`cand_bounds` 默认仍为 `tanh`，原因：① 既有 exp0/cycle3/K=2/解耦等结果都是在 `tanh` 下跑的，切默认会让基线失效或需重跑；② `tanh` 的负 raw 绕开方式本身是有信息量的发现（解存在但 SGD 不稳），比“默认不可能”更丰富；③ `sigmoid` 通过 `--cand_bounds sigmoid` 显式选择即可，论文并列报告两种模式：默认 `tanh` 有真实单步翻转反例（绕开定理的情形），非负 `sigmoid` 有单步不可能性定理。**Lean 定理只适用于 `sigmoid` 变体，不覆盖默认 `tanh`。** 本轮未新增 Lean theorem，审计仍为 **41/41**。

#### 单标量 ±1 对照（`experiments/scalar_pm1_control.py`，2026-12-20）

状态压成单个标量 `s∈{−1,+1}`、固定读出 `logits=[s,−s]`、线性写控制器看到 `[one_hot(token,2), s]`，写后强制 `sign(raw)`（straight-through）。5 seeds × 600 步（`lr=3e-3`，日志 `scalar_pm1_tanh_control.log`、`scalar_pm1_sigmoid_control.log`）：
- `cand=tanh`：5/5 seeds 在 `T=8/16/32/64` 全部 `acc=1.000`，状态 ±1 均衡（`plus≈0.500`）；最终 loss=0.1269 是固定读出 margin=1 的 `log(1+e^{-2})` 下界，不是训练失败。
- `cand=sigmoid`：5/5 seeds 永久锁在 `s=+1`（`plus=1.000`），`acc≈0.500–0.502`；因为 `s=+1` 时 `raw=1−g(1−c)>1−g>0`，一步内 `+1→−1` 不可能，`+1` 吸收。
- 结论：两点域在允许负 candidate 时非常容易插值（5/5 外推到 T=64），作为「任务/线性头并非瓶颈」的对照；同时非负 candidate 在最小标量域也挡住一个翻转方向，与 §2.5 定理一致。这是不同编码的对照，不是同一探针消融。

#### 额外优化预算（`experiments/probe_budget_scan.py`，2026-12-20）

`per_register + decoupled + sigmoid + force_onehot + read_st`，只重跑 600 步时失败的 seed：
- 加步数（`steps=2000, lr=3e-3`，13 个先前失败 seed：linear+onehot 0–4、linear+dense 0/1/3、mlp+dense 0/1、mlp+onehot 0/1/2）：救回 **0/13**；损失均停在 ≈0.68–0.69，T=8 acc≤0.551（日志 `probe_budget_long.log`）。
- 改学习率（`steps=1200, lr∈{1e-3,1e-2}`，`linear/mlp+onehot` seeds 0–2 共 12 组）：救回 **0/12**（日志 `probe_budget_lr.log`）。
- 口径：不证明这些 seed 无解，只说明单纯加步数或调 lr 未打破失败盆地；「存在解」的证据已由下面的四转移穷举证书 + 归纳给出（针对两个具体解出权重配置），不再只依赖随机评估。

#### 强制 one-hot 解的四转移穷举证书（`experiments/transition_certificate.py`，2026-12-20）

随机评估到 1.000 只说明测试分布上找到数值解；脚本把两个解出配置确定重训、导出全部权重到 `experiments/certificates/*.json`，并穷举验证 `q∈{0,1}×token∈{0,1}` 四个转移：
- `probe_linear_shared_tanh_seed0`（`linear+shared+dense`，tanh、softmax 地址、强制 one-hot、ST，27 参数）：4/4 转移正确（含 q=0,token=1 的负 raw `[-0.811533,-0.064716]` 翻转），穷举 T=1..8 共 3586 个位置错误 0，状态精确 one-hot 误差 0。
- `probe_linear_per_register_decoupled_sigmoid_seed2`（`linear+per_register+dense`，sigmoid、decoupled 地址、强制 one-hot、ST）：4/4 转移正确，穷举 T=1..8 错误 0，状态误差 0。
- 由于强制 one-hot 前向每步输出精确 `e_{argmax(raw)}`，四转移覆盖全部 `(q,token)` 且同时验证分类 logits 正确，故对序列长度归纳可得任意长度任意序列均正确。这只证明这两个具体权重配置存在全序列解；随机评估的 seed 成功率与 SGD 不稳定性仍按原口径记录。日志 `transition_certificate.log`。
- **离线核验（无需 Torch/重训）**：`python experiments/transition_certificate.py --verify-json`（可跟 JSON 路径；不带路径默认核验两份证书）只依赖标准库，直接按权重 JSON 重算四转移、穷举 T=1..8 并比对参数量与记录数值。已用 `python -S`（禁用 site-packages）跑通：两份证书均 4/4、3586 位置 0 错、与记录值最大偏差 `<5e-7`；日志 `experiments/logs/transition_certificate_verify.log`。

#### 表达力边界总表（按模型标签拆分）

| 设定（模型标签） | 结论 | 证据 |
|---|---|---|
| 强制 one-hot 探针 + 非负 candidate + shared 标量（softmax 地址） | 任意多步不可翻转（单步定理归纳） | Lean 定理（不需 `Σa=1`）+ 8/8 恒定 q0 |
| 强制 one-hot 探针 + 非负 candidate + per-register + softmax 地址 | 任意多步不可翻转 | Lean 定理（需 `Σa=1`） |
| 强制 one-hot 探针 + linear 写控制器 + 非负 candidate + per-register + 解耦地址（`addr=sigmoid`） | 存在全序列数值解（四转移证书），SGD 不稳 | linear+dense 证书 seed 2 4/4；linear+dense 2/5、linear+onehot 0/5；增预算（linear/mlp 合计）0/13、0/12 |
| 强制 one-hot 探针 + mlp 写控制器 + 非负 candidate + per-register + 解耦地址（`addr=sigmoid`） | 测试分布上找到数值解（**尚无四转移证书**），SGD 不稳 | mlp+dense 3/5、mlp+onehot 2/5（解出 seed 外推 T=64 1.000）；增预算（linear/mlp 合计）0/13、0/12 |
| 强制 one-hot 探针（硬 argmax 投影；ST 仅反向）+ linear 写控制器 + tanh + shared 标量（softmax 地址） | 存在全序列数值解（四转移证书），SGD 不稳 | 证书 seed 0 4/4；linear+shared 3/10、1/10 |
| 完整 `LedgeredLayer` + `cand_bounds="sigmoid"`（无强制投影） | 单步 one-hot 切片 argmax 不回退；多步 open | Lean 定理（逐坐标 shared 标量形式）+ 真实层 200 次 argmax 0/200 |
| 完整 `LedgeredLayer` + 默认 `cand_bounds="tanh"`（无强制投影） | 定理不适用；存在真实单步翻转反例 | 真实层构造反例：负 raw 使 argmax 0→1 |
| 单标量 ±1（固定读出 `logits=[s,−s]`） | tanh 5/5 解；sigmoid 5/5 锁在 +1 | 吸收态论证 `raw=1−g(1−c)>1−g>0` |

**多步与硬投影口径**：无强制投影的完整层写后状态软化，单步定理不能直接迭代；强制 one-hot 探针每步硬投影重新建立 `oneHotState` 前提，单步定理归纳到任意多步。硬 one-hot 投影确实改变前向状态机，straight-through 只是反向梯度近似，不能笼统说成“只影响反向”。

## 6. 边界：Lean 保证什么、不保证什么

Lean 保证的是：**按 `Basic.lean` / `NChannel.lean` 里的定义**（`Coupling := ℝ⁴`、`attn q k := q_i k_j`、`ledgerScalar := c_i b_j/(1−d)`、`ledgerInv :=` 显式 2×2 逆、`effFull := A + C(I−D)⁻¹B`、`skewDefect T := T − Tᵀ`、`outer u v := u vᵀ`、`skew2 s := [[0,s],[−s,0]]`、`det2 X := X₀₀X₁₁ − X₀₁X₁₀`；以及 `Expressivity.lean` 的 `D *ᵥ · + b` 线性递推与 `oneHotState`/`gatedWrite` 探针写更新）写出的 41 条命题无证明缺口、无隐藏公理、无漏审 theorem。它**不**保证：

- **线性化 / 稳态等价是建模假设**：`T = A + C(I−D)⁻¹B` 是「常输入下的稳态消去」（Schur 补），对单 token 的在线更新是 `s_t = D s_{t−1} + B x_t` 的长期近似；非线性 softmax、LayerNorm、门控网络不在形式化范围内。
- **通道抽象的覆盖范围**：2×2 的 `Coupling` 与两寄存器是通道维为 2 的抽象；`NChannel.lean` 已把主定理与两层 no-go 证到**任意有限维 `n`**（`Matrix (Fin n) (Fin n) ℝ`），但只针对读写互易 `C = Bᵀ` 的 `T = A + Bᵀ M B`；`C ≠ Bᵀ` 的一般矩阵缺陷分解未在 `NChannel` 里陈述（2×2 的 `effFull` 对任意 `C` 已在 `MatrixLedger.lean` 覆盖）。
- **`d = 1` 处**：v1 的主定理与推论（`ledgerScalar_defect`、`wedge_law_ledgered_attention`、`effScalar_reciprocal_of_wedge_zero`、`effScalar_nonrecip_imp`、`ledgerScalar_no_wedge_of_reciprocal`）与 v2 的 `ledgerBlock_defect_of_transpose` / `effFull_defect_of_transpose` 等现在都带**显式分母非零前提**（`hd : 1 − d ≠ 0` 或 `hΔ : detI D ≠ 0`）；`d = 1` 被排除在陈述之外，不再存在「靠 `x / 0 = 0` 空洞成立」的边界。
- **`LedgerWriteCapBound` 是开问题**，未被任何 theorem 当作前提使用（`verify.ps1` 机械检查）。
- **表达力结论只覆盖 C1 线性化模型与 C2 探针写更新**：`Expressivity.lean` 的 C1 证明的是 `s_t = D s_{t−1} + b(x_t)`（`D` 常矩阵）不能模拟 2 状态 toggle，不涉及 `reference/model.py` 的非线性门控/softmax/LayerNorm 实现；它也不否定线性系统做计数、累加等计算；C2 证明的是探针写更新 `gatedWrite`（one-hot 状态、单步）在不同前提组合下不能翻转 argmax（一般 per-register 版：`a≥0, ∑a=1, 0<g<1, 0≤c<1`；shared 标量加强版：`a_k≤1, 0<g<1, 0≤c≤1`，无需 `∑a=1`）。C2 已按写更新形式对齐到完整 `LedgeredLayer`：逐坐标是 shared-scalar 写，`cand_bounds="sigmoid"` 时 `0≤c_d<1` 满足前提，单步 one-hot 切片 argmax 不翻转（`experiments/align_full_layer.py`，`0/200` 翻转）；默认 `cand_bounds="tanh"` 允许负 candidate，存在真实单步翻转反例（§5.3）。多步分模型：无强制投影的完整层写后不保持精确 one-hot，单步定理不能直接迭代到多步；强制 one-hot 探针每步硬投影重建前提，单步定理归纳到任意多步（硬投影改变前向状态机，ST 只近似反向梯度）。多层每层寄存器独立，不构成跨层状态变换；也不构成「线性头 vs MLP」的分离定理（见 §5.3 的数值更正）。

## 7. 形式化里的一次概念修正（诚实记录）

设计 v1 时写的是「读写互易（`C = Bᵀ`）的账本零定向性」。形式化 `effFull_defect_of_transpose` 后发现这不成立：`C = Bᵀ` 时账本仍有定向性 `det(B)·(D12 − D21)/det(I − D)`。真正成立的是**两层 no-go**：

1. `C = Bᵀ` ∧ `D` 对称 ⇒ 零定向性（`effFull_reciprocal_of_symmetric_ledger`）；
2. `C = Bᵀ` ∧ `det B = 0` ⇒ 零定向性（`effFull_reciprocal_of_detC_zero`）。

也就是说，**定向状态更新有两个独立来源**：读写楔积 `C ∧ B`，或账本自映射的时间箭头 `D ≠ Dᵀ`（配合满秩 `B`）。这直接改写了 §3 的设计清单（「写一次 / erase-before-write」从可选项升为必需项）。

## 8. 路线图

1. ~~**一般 n 通道**~~ ✅ 已完成（2026-12-19，`NChannel.lean` 8 条）：`T = A + Bᵀ M B` 上 `skewDefect T = Bᵀ M (D−Dᵀ) Mᵀ B`、两层 no-go、2×2 夹心恒等式。**剩余**：`C ≠ Bᵀ` 的一般矩阵公式 `A + C(I−D)⁻¹B` 的缺陷分解（`C − Bᵀ` 项）。
2. **状态追踪的表达力**：按审阅意见**先做纸面证明草图 + 反例搜索**（不直接上 Lean）。第一轮已完成，见 `docs/expressivity_sketch.md` 与 `experiments/expressivity_counterexamples.py`：
   - 反例 C1：线性化 `s_t = D s_{t−1} + B x_t`（常数 `D,B`）不能模拟 2 状态 toggle（任意维数/任意编码的代数证明）——**已形式化进 Lean**（`Expressivity.lean`，2 条 theorem）；
   - 障碍 C2（探针）：非负 one-hot + softmax 地址 + 有界 gate/candidate 凸组合写单步不能翻转 argmax——**已形式化进 Lean**（`Expressivity.lean`，3 条 theorem，含 shared 标量去 `Σa=1` 加强版；`Expressivity.lean` 合计 5 条，已入 41 条全量审计）；**已对齐完整 `LedgeredLayer`**（`cand_bounds="sigmoid"` 时逐坐标适用，`0/200` 翻转；默认 `tanh` 有单步翻转反例；`experiments/align_full_layer.py`）；四转移穷举证书完成（`experiments/transition_certificate.py`，两个解出配置 4/4 转移 + 归纳 + T≤8 穷举全对）；单标量 ±1 对照完成（tanh 5/5 全对至 T=64；sigmoid 5/5 卡在 +1、acc≈0.5；`experiments/scalar_pm1_control.py`）；追加优化预算完成（先前失败 seed 加步数 0/13、改 lr 0/12 救回；`experiments/probe_budget_scan.py`）；
   - 反例 C2：当前 `reference/model.py` 的 1 层 `LedgeredAttentionLM`（`pre_read`，写只依赖 `h=LN(embed(token))`）不能精确模拟 toggle：同 token 重复时寄存器逐坐标单调收敛 + **静态因果 KV attention 恒定引理**（历史 K/V 全同、softmax 均匀、ctx 不变） + 残差/MLP/输出头连续 ⇒ 完整输出收敛，不能无限交替（§3.1 已补完整证明链）；
   - 正面草图 L3：写控制器改为「看读出后状态 + 2 层 MLP」——目前只是**构造草图 + toy 数值支持**（LayerNorm 处理、GELU 插值、误差递推尚未严格闭合，未逐行验证权重）；`exp0_toggle.py` 的 toy toggle 外推到 T=256 仍 1.000 只是支持证据，不是 L3 定理；
   - **已修正**：原草图 §3.3「`post_read` + 单线性头仍不能」的强主张被 `exp0_toggle.py` 数值推翻（`post_read + linear` 可拟合训练长度，但长度外推退化）；目前只保留弱现象陈述，强分离命题待证或等待更大规模反例搜索；
   - 结论：原路线图「1 层 K 寄存器模拟 K 状态 DFA」按当前默认实现不成立，需要先修写控制器；纯前馈 Transformer 的下界对照仍 open（§5 of sketch）。
3. **审计不变量**：「无静默覆写」形式化：owner 函数 `K → Option TokenId` 的良定义 + 写更新的归纳不变式（`owner` 只在对应寄存器被有效写入时改变）。
4. **实验落地**：先跑 exp3 CPU smoke test（`batch=2, d_model=8, seq=16`），通过后再按 §5.3 跑四组实验；在 exp3 真正跑出第一组数之前，任何对外材料都不写「实验已备好」。
5. **连续时间版**：把 `ledgerFixedPoint` 的离散稳态换成 ODE `ṡ = −γ s + b·x`，连到前作 `ledgered-transport` 的 `a_II` 分母（`1 − d` ↔ `γ`）。