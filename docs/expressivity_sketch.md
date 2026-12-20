# 表达力定理：纸面证明草图与反例搜索（第一轮，2026-12-19）

> 状态：**纸面草图 + 可执行反例搜索 + 部分 Lean 形式化**。其中 C1（线性化 toggle 不可能）与 C2（非负 one-hot 探针单步写障碍，含 shared 标量去 `Σa=1` 加强版）已形式化进 `LedgeredAttention/Expressivity.lean`；当前 41 条 theorem 全部 clean rebuild + 41/41 审计通过（2026-12-20）。C2 已对齐完整 `LedgeredLayer`（`cand_bounds="sigmoid"` 逐坐标适用；默认 `tanh` 不适用且有单步翻转反例；见 §6.2.4）。
> **2026-12-20 修订口径**：按审阅意见校正证据等级与模型标签——L2a 补静态 attention 恒定引理后才声称完整单层前向不能（§3.1）；L3 从“能”降为“构造草图 + toy 数值支持”（§4）；强制 one-hot 探针的两个 linear 解存在性升级为四转移穷举证书 + 归纳，并加纯标准库 `--verify-json` 核验（§6.2.3.1/§6.2.7）；总表拆分完整层与探针两种模型（§6.2.7）；多步结论按模型区分（§6.2.2/§6.2.4）。
> 配套脚本：`experiments/expressivity_counterexamples.py`（纯标准库 + 可选 torch 数值证据，已跑通）、`experiments/transition_certificate.py`（四转移穷举证书）。
> 证据等级说明：本次修订只改文档、Lean 注释并新增证书脚本（不动任何 theorem 语句），未重跑 Lean clean rebuild；上面的 41/41 引自前次 clean rebuild/审计日志（`experiments/logs/verify_clean_41.log`、`scripts/audit_output.txt`）。审阅者已亲自复现精确有理数检查 500/500、500/500、200/200、200/200 与 C1 625 矩阵穷举；本轮未重跑 Torch 对齐脚本。

## 0. 结论先行

原来那句路线图「1 层、K 寄存器的账本递推可模拟 K 状态 DFA」按字面理解**不成立**：L1（线性化）与 L2a（当前默认 `pre_read` 单层实现）分别有独立的代数/数值反例；L2b 的「线性头仍不能」强断言已被 `exp0_toggle.py` 数值推翻，降级为「长度外推退化」的弱现象陈述（§3.3）。

| 层次 | 模型 | 能否模拟 2 状态 toggle（符号 0 保持、符号 1 翻转） | 依据 |
|---|---|---|---|
| L1 线性化 | `s_t = D s_{t−1} + B x_t`（`D, B` 常数） | **不能**（任意维数、任意状态编码） | 代数反例，§2 |
| L2a 参考实现单层 | 1 层 `LedgeredAttentionLM`（`pre_read`）：静态 attention + 动态寄存器 + 残差/MLP/输出头 | **不能精确模拟**（重复 token 时：静态 attention 输出恒定 + 寄存器通道收敛到不动点 + 残差/MLP/输出头连续 ⇒ 完整输出收敛，不能无限交替） | §3.1（含静态 attention 补引理）；torch 数值证据 |
| L2b 参考实现单层 +「写改看读后状态」 | 写头仍是单个线性层 + sigmoid/tanh/softmax | **待定（原「仍不能」断言已被数值推翻）**：`post_read + linear` 在 toy toggle 上 T=8 可达 ~100%，但长度外推随 T 退化 | §3.3 更正；§6.1 exp0 结果 |
| L3 修正模型 | 写控制器改为对 `[token, read state]` 的 2 层 MLP（或更深账本），状态用单寄存器标量/向量编码 | **构造草图 + toy 数值支持（未证）**：LayerNorm 处理、GELU 插值、误差递推尚未闭合，不能写成有限 T 的 ε-近似定理；toy 实测 `post_read + mlp` 外推到 T=256 仍 1.000 仅为支持证据 | 正面草图 §4；§6.1 |
| L0 纯前馈 softmax 对照 | 深度 L、无动态账本 | 未证；见 §5 的候选命题与攻击路线 | **open** |

**对项目叙事的直接影响**：

1. 线性化模型（`T = A + C(I−D)⁻¹B`，Schur 消去）承担**非互易定价**；C1 排除的是「同一符号依赖当前状态产生不同置换」的线性递推（如 toggle），**不是**说线性模型全无表达能力（计数、累加等线性可表达的计算不在 C1 否定范围内）。toggle 这类状态依赖置换任务需要非线性门控写——这与「erase-before-write 是设计必需项」方向一致，但机制不同：线性化丢掉了状态依赖的写。
2. 「1 层」不是免费的：当前 `reference/model.py` 的 layer0 写映射看不到自身寄存器，默认 `pre_read + linear` 连 2 状态 toggle 都不能精确拟合（exp0 T=8 仅 0.864 且不外推）；让写看到读出后的状态是必要条件，再叠加 MLP 能显著改善长度外推（§6.1）。**但「线性头仍不能」的强断言已被 exp0 数值推翻**，目前不能写成定理；L3 本身也只是构造草图 + toy 支持，严格 ε-近似证明尚未闭合。
3. 因此 `exp1_state_tracking.py` 用默认 3 层 ledger 去比 3 层 transformer，**并不是**在检验「1 层账本模拟 K 状态 DFA」这个命题；在给出修正模型之前，论文里不应把表达力主张写成已成立。

---

## 1. 模型分层

记 `x_t` 为第 t 个 token 的嵌入（或 layer0 输入），`s_t` 为寄存器账本状态（K 个寄存器，每个在 ℝ^D 中）。

### L1 线性化（`Basic.lean` / `MatrixLedger.lean` 的物理模型）

```
s_t = D s_{t−1} + B x_t,      y_t = C s_t + A x_t          (D, B, C, A 为常数)
```

稳态消去得 `T = A + C(I−D)⁻¹B`。这是**线性时不变系统**，状态转移矩阵 D 与输入 token 无关，token 只通过加性项 `B x_t` 进入。

### L2a 参考实现的单层账本（`reference/model.py::LedgeredLayer.step`）

```
h_t = LN1(x_t)                                  # layer0: x_t = embed(token_t)
qkv = Linear(h_t); 静态 attention 上下文 → x_t ← x_t + proj(ctx)
read:  rq = W_read h_t;  rscore_k = <rq, regs_k>/√D;  raddr = softmax(rscore)
       read = Σ_k raddr_k regs_k;  x_t ← x_t + read
write: addr = softmax(W_addr h_t);  gate = σ(W_gate h_t);  cand = tanh(W_val h_t)
       w = addr ⊗ gate;  regs ← (1 − w) ⊙ regs + w ⊙ cand
```

关键观察：**写映射（addr、gate、cand）用的是读出之前的 `h_t`，看不到 `regs` 本身**；对 layer0，`h_t` 只由当前 token 的嵌入决定。

### L2b 最小修正

把写映射的输入从 `h_t` 换成读出后的表示 `h_t' = LN(x_t + read)`：

```
read 同上；x_t ← x_t + read；h_t' = LN(x_t)
write: addr/gate/cand = heads(h_t')
```

此时写能依赖「当前状态 + 当前 token」的加性表示，但 head 仍是单层线性 + 逐元素 sigmoid/tanh/softmax。

### L3 修正模型（正面构造用）

在 L2b 基础上，把写控制器换成 2 层 MLP：

```
(z_addr, z_gate, z_cand) = MLP([token_onehot, read_state])      # 隐层宽度 O(K·|Σ|)
addr = softmax(z_addr);  gate = σ(z_gate);  cand = tanh(z_cand)
```

（或等价地：允许每个寄存器有独立门控与候选值；见 §4 备注。）

---

## 2. C1 反例：线性化模型连 2 状态 toggle 都不能精确模拟

**命题（反例）**：设 `n ≥ 1`，`D : Matrix n n ℝ`，`B : Matrix n m ℝ`，`x_0, x_1 : Vec m`，状态编码 `q_0, q_1 : Vec n` 且 `q_0 ≠ q_1`。不存在这样的 `D, B, x_0, x_1` 使得：

```
D q_0 + B x_0 = q_0      (状态 q_0 遇符号 0 保持)
D q_1 + B x_0 = q_1      (状态 q_1 遇符号 0 保持)
D q_0 + B x_1 = q_1      (状态 q_0 遇符号 1 翻转到 q_1)
D q_1 + B x_1 = q_0      (状态 q_1 遇符号 1 翻转到 q_0)
```

**证明**：令 `v = q_1 − q_0 ≠ 0`，`b_0 = B x_0`，`b_1 = B x_1`。

- 前两式相减：`D(q_1 − q_0) = q_1 − q_0`，即 `D v = v`；
- 后两式相减：`D(q_1 − q_0) = q_0 − q_1`，即 `D v = −v`。

于是 `v = D v = −v`，即 `2 v = 0`。在 ℝ（更一般地任意特征 ≠ 2 的域/环）上 `v = 0`，与 `q_0 ≠ q_1` 矛盾。∎

**备注**：
- 证明对任意维数 `n`、任意 `m`、任意 `B`、任意状态编码成立；不依赖 `x_0, x_1` 的 one-hot 形式。
- 同样的论证说明：固定常数 `D` 的线性递推无法实现任何「同一个符号在不同状态上有不同置换行为」的自动机，toggle 只是最小的反例。
- 这解释了为什么 `skewDefect` 的非互易性可以线性定价，但不能把它推广成“线性模型没有任何表达力”：C1 只排除同一符号依赖当前状态产生不同置换的递推（如 toggle）；线性系统仍可做计数、累加等计算，不在 C1 的否定范围内。
- 脚本验证：`expressivity_counterexamples.py` 穷举 `D ∈ {−2..2}^{2×2}` 共 625 个矩阵，同时满足 `D v = v` 与 `D v = −v` 的个数为 0；随机有理 `D` 的残差差恒为 `−2v = (2, −2) ≠ 0`。
- Lean 可形式化难度：低。若需要，可把命题写成 `∀ n, D B x0 x1 q0 q1, ... → q0 = q1`，用 `Matrix` 线性组合数行即可。

---

## 3. C2 反例：参考实现的单层账本也不能模拟 toggle

### 3.1 L2a（当前代码）：同一 token 重复时寄存器收敛

在 `LedgeredLayer.step` 中，layer0 的写参数 `addr, gate, cand` 只依赖 `h = LN(embed(token))`，与 `regs` 无关。设固定 token 的写参数为 `w_k = addr_k · gate_k ∈ (0, 1)`、`c_k ∈ (−1, 1)`（softmax 与 sigmoid 严格在开区间内）。对每个寄存器 k 的每个坐标 d：

```
s_{t,k,d} = (1 − w_{k,d}) · s_{t−1,k,d} + w_{k,d} · c_{k,d}
```

固定 `α_{k,d} = 1 − w_{k,d} ∈ (0,1)`、`β_{k,d} = w_{k,d} c_{k,d}`。这是压缩仿射映射 `f(x) = α x + β`，不动点 `x* = β/(1−α)`，且

```
s_{t,k,d} − x* = α_{k,d} · (s_{t−1,k,d} − x*)
```

因此同一 token 反复输入时，每个坐标**单调收敛到不动点**（符号不翻转、步差几何衰减）。

**静态 attention 恒定引理（补上完整单层前向）**：上面只证明了动态寄存器通道收敛。考虑默认 1 层 `LedgeredAttentionLM`（`embed` 无位置嵌入、`dropout=0`、`write_input="pre_read"`），输入为同一 token `a` 重复（对 toggle 取全 1：符号 1 反复输入要求状态在 `q0, q1` 间永远交替）。记 `e = embed(a)`，则 layer0 的 `x_t = e` 与 t 无关，`h_t = LN1(e) =: h` 恒定，故每步 `q_t = q(h)`、`k_t = k(h)`、`v_t = v(h)` 均为常量 `q, k, v`。时刻 t 的因果 attention 对历史 `k_0, …, k_t`（全等于 k）打分相同，softmax 权重全为 `1/(t+1)`，因此 `ctx_t = Σ_{i=0}^t (1/(t+1)) v = v` 与 t 无关；`e + proj(ctx_t)` 为常数 `x^att`。动态读 `read_t` 只通过 `regs_t` 依赖 t；由上面的逐坐标压缩仿射收敛 `regs_t → s*`，而 softmax 与线性读出连续，故 `read_t → read*`。写输入为 `pre_read` 时写参数只依赖常量 `h`，所以上面的收敛结论对线性或 MLP 写头都成立（`post_read` 不满足此前提，因为写输入含 `read_t`）。于是 `x_t^{after read} = x^att + read_t → x^att + read*`；`LN2`、MLP、`ln_f` 与输出头都是固定连续映射，故最终隐状态与 logits 也收敛。精确模拟 toggle 要求重复符号 1 时输出状态/向量在互异的 `q0, q1` 间无限交替；收敛序列不可能在两个不同固定值间无限交替（极限唯一，若都收敛则 `q0 = q1`，矛盾）。因此 **1 层完整前向（静态 attention + 残差 + 动态账本 + MLP + 输出头）不能精确模拟 2 状态 toggle**。

> 边界注：若只要求二分类 `argmax` 而不要求精确输出向量，logits 收敛到决策边界时理论上仍可能围绕边界做幅度趋零的渐近交替；这是退化的边界情形，需要非零 margin 或有限精度/精确向量读出假设排除。两层及以上时高层输入包含低层随 t 变化的读出，历史 K/V 不再全同，多层能否补回仍未证（§3.2）。

**脚本数值证据**（torch，随机初始化、同一输入重复 80 步）：
- 坐标步差符号翻转次数 `0`（单调）；
- `max|Δs|` 从第 1 步 `9.03e−2` 降到第 79 步 `1.71e−3`（几何衰减 ⇒ 收敛）；
- 两组不同初始寄存器、同一 token：写地址差 `0.0e+00`；新/旧寄存器坐标差比值 `∈ [0.788, 0.981] ⊂ (0,1)`（逐坐标收缩，与公式 `α = 1 − w` 一致）。

**Lean 可形式化难度**：中低。核心引理是标量仿射压缩的单调性/收敛性，或直接证明「周期 2 轨道不存在于严格压缩仿射映射」：`f(f(x)) = x` 加上 `0 < α < 1` ⇒ `x` 为不动点。需要在 Lean 中写出 `LedgeredLayer` 的写更新公式（比现有 `Basic.lean` 的线性化定义工作量略大）。

### 3.2 注意：这不等于「所有层都不能」

layer `l ≥ 1` 的输入 `x` 包含前面层的读出（残差流），所以层 l 的写映射可以间接看到低层状态。但层 0 的寄存器只能做 token 驱动的压缩仿射更新；多层能否用「低层存历史摘要 + 高层做状态转移」补回来，目前**未证**。exp1 默认 3 层，不能拿它当作「1 层」命题的证据。

### 3.3 L2b（写看读后状态）：原「仍不能」论断的更正（2026-12-19 数值反例）

> **更正**：以下原纸面论证（线性不可分 + 秩一写权重）**不足以支撑「`post_read + linear` 仍不能表示 toggle」的结论**；`experiments/exp0_toggle.py` 的实测给出反例。

原论证：
1. 若把状态压成单标量 `q ∈ {±1}` 且把转移视为「先验固定编码上的阈值分类」，toggle 的 `(q, a) ↦ q ⊕ a` 在二维 `(q, a)` 上线性不可分；但这只排除了「以固定仿射阈值直接决策一个标量翻转」的极窄子类。
2. `addr ⊗ gate` 的秩一权重确实让跨寄存器的 one-hot 编码难以一步清零旧寄存器 + 置位新寄存器；但该障碍在单寄存器（K=1）编码下不存在，且 `gate` 是逐坐标向量（不是单标量），写权重的秩一限制被绕开。

实际 `post_read + linear` 的写映射是：

```
h' = LN(token_embed + read + attn_out)
g = σ(W_g h' + b_g),  c = tanh(W_v h' + b_v),  s' = (1 − g)⊙s + g⊙c
```

`sigmoid / tanh` 作用在 `h'` 上，使 `s ↦ s'` 对状态本身已经是非线性映射；`LayerNorm` 进一步把 `token + read` 非线性地投影到球面/超平面，高维（D=16）表示不必满足二维平面上的 XOR 不可分。因此：

- **不能声称**「线性头在 L2b 下不能做 toggle」；
- 可以保留的**弱现象陈述**：在 toy（K=1, D=16, 1 层, T_train=8）上，`post_read + linear` 能拟合训练长度到 ~100%，但长度外推随 T 退化（seed 0 在 T=64 降到 0.662），而 `post_read + mlp` 可稳定外推到 T=256 仍 1.000；这更像「近似精度/外推能力」的差异，而不是 0/1 可表示性差异；
- 若要恢复严格分离命题，需要限定编码方式（如单标量 ±1 + 固定读出）、或证明对任意线性头和固定 T 的误差下界，这仍是待做工作。

---

## 4. 正面构造草图（L3）：修正后的 1 层账本可 ε-近似模拟任意 K 状态 DFA（构造草图 + toy 支持，未证）

> **证据等级声明**：本节是构造草图，不是已证定理。LayerNorm 的精确处理、GELU/MLP 对有限点集转移的插值误差、以及误差随 T 的递推都尚未严格闭合，也**未逐行验证权重**；下面的 ε-近似命题应读作“待严格化的构造目标”，toy 上 `post_read + mlp` 的结果（§6.1）只是支持证据，不能当作有限 T 的 ε-近似定理。

**修正内容**（需要改 `reference/model.py` 与未来 Lean 定义，不是现有代码已具备的性质）：
- 写控制器看到**读出后的状态**（L2b）；
- 写控制器有**一个隐藏层**（MLP），或允许每寄存器独立 `addr/gate/cand`；
- 状态用**单寄存器标量/向量编码**（其余寄存器置零、读出权重固定在 register 1），避免 §3.3 的秩一写权重障碍。

**命题（ε-近似模拟，草图）**：对任意 K 状态 DFA `(Q, Σ, δ, q_init)`、任意有限序列长度 T、任意 ε > 0，存在 L3 的 1 层权重，使任意长度 ≤ T 的输入串 w 的读出状态与 DFA 真状态的距离 ≤ ε（以 one-hot 编码计）。

**构造步骤**：

1. **状态编码**：给每个状态 q ∈ Q 分配互异的标量 `v_q ∈ (−1/2, 1/2)`（或 one-hot 向量 `e_q ∈ ℝ^K ⊂ ℝ^D`）。只用寄存器 1 存 `v_q`（或在寄存器 1..K 中只激活对应寄存器；单寄存器标量版最简单）。寄存器其余坐标与其余寄存器固定为 0。
2. **读出**：`rq = W_read h` 取固定方向，使 `rscore_1` 比其它寄存器高 M；softmax 后 `raddr ≈ e_1`，`read = raddr_1 · regs_1 + O(K e^{−M}) ≈ v_q`。读出误差 ≤ ε_read = O(K e^{−M})。
3. **转移计算**：`h' = LN(x_token + read)` 线性地包含 token one-hot 与状态标量/one-hot。2 层 MLP 的隐层用阈值单元检测每个 `(q, a)` 对：`1[q = q'] + 1[a = a'] − 1.5 > 0` 当且仅当 `(q,a) = (q',a')`（有限点集上的精确插值，宽度 `O(K|Σ|)`；GELU 用大权重逼近阶跃，误差 ≤ ε_mlp）。输出层把目标状态的编码 `v_{δ(q,a)}`（或 `e_{δ(q,a)}`）放在 `z_cand`，并在 `z_gate` 上加大正偏置（目标寄存器 gate ≈ 1）。
4. **门控写**：`addr ≈ e_1`（寄存器 1），`gate ≈ 1`，`cand ≈ v_{δ(q,a)}`（tanh 值域 `(−1,1)` 足够容纳 `v_q ∈ (−1/2, 1/2)`），更新为
   ```
   regs_1 ← (1 − w) · regs_1 + w · cand ≈ v_{δ(q,a)}
   ```
   `w = addr_1 · gate ≈ 1`，旧值被覆盖；未用寄存器保持 0。
5. **误差累积**：单步误差 ≤ ε_step = ε_read + ε_mlp + O(e^{−M})。对长度 ≤ T，误差 ≤ T · ε_step + 初始读入误差。选 `M = O(log(T K / ε))` 可使总误差 ≤ ε。**注意**：权重固定时 `M` 固定，因此这是「对每个有限 T 存在权重」的陈述，不是「单组固定权重对所有 T 精确」；精确模拟需要 hard-attention / 无限 logit 理想化，或允许权重随 T 增长。
6. **实现备注（未闭合项）**：`tanh` 严格在 `(−1,1)`，选 `v_q` 有界即可；但 LayerNorm 的影响只给出了“固定 token 嵌入范数或把 LN 吸收进 MLP 第一层”的方向性说法，尚未逐行验证权重；GELU 用大权重逼近阶跃的误差界与 LayerNorm 的交互也未严格推导。因此第 5 步的 `ε_step`/误差递推目前只是草图估计，不是证明。

**可证伪/可检验预测**（供后续实验）：
- 按 §4 修改 `model.py`（写头 MLP + 写看读出后状态）后，极小模型（1 层、少量寄存器、几十维）在长度 ≤ 训练 T 的 toggle/小 DFA 上应能拟合到接近 100%，未修改的默认 `pre_read + linear` 模型做同样任务应卡在随机水平之上但无法外推。
- 若按 L2a 当前代码 1 层就能在 toggle 上显著超过随机，则说明本节的 §3.1 论证有漏洞（例如读出/输出的位置把状态绕过了寄存器），需要回头修正草图。

**§4 预测的实测结果（`experiments/exp0_toggle.py`，2026-12-19）：**

| `write_input` + `write_controller` | T=8 | T=16 | T=32 | T=64 | T=128 | T=256 |
|---|---|---|---|---|---|---|
| `pre_read + linear`（原默认） | 0.864 | 0.682 | 0.590 | 0.544 | — | — |
| `pre_read + mlp` | 0.799 | 0.657 | 0.579 | 0.540 | — | — |
| `post_read + linear`（seed 0） | 1.000 | 0.995 | 0.830 | 0.662 | — | — |
| `post_read + mlp`（seed 0） | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

（1 层、1 寄存器、d_model=16、400 步、T_train=8；seed 1/2 的 `post_read+mlp` 也全对，`post_read+linear` T=8 为 0.996/1.000 但外推衰减。完整日志在 `experiments/logs/exp0_*.log`。）
结论：默认 `pre_read` 两条都显著失败（≤0.864 且不外推），与 §3.1 的动态通道障碍方向一致；`post_read + mlp` 的 toy 结果与 L3 构造方向一致（支持证据，不是 L3 定理证明）；`post_read + linear` 也拟合到了训练长度，**不符合**原「线性头仍不能」的强主张，已在 §3.3 更正。

---

## 5. 纯前馈 Transformer 的对照下界：仍 open，下一步怎么攻

表达力故事的另一半是「深度 L、无动态账本的纯前馈 softmax 层，模拟 K 状态 DFA 需要多大的 L（或宽度）」。目前**没有我们的证明**，只有：
- DeepMind《The Topological Trouble With Transformers》（arXiv:2604.17121v4）主张状态追踪受深度限制、CoT 只是补丁；
- 经典结果（Hahn 2020 等）给的是特定语法构造/通信复杂度下界，不能直接套到 S5 或 toggle。

建议的 toy 攻击顺序（**先证伪/先简单**）：
1. **固定 d_model 的 1 层单头 softmax attention**，带唯一位置编码，能否拟合 2 状态 toggle 的长度 ≤ T 闭式解？先在 `T = 4, 8` 上做暴力/梯度对抗搜索；若找到小权重解，说明下界命题不成立，需要提高 L 或限定精度/宽度。
2. 若数值搜索找不到，再尝试证明弱化命题：例如「1 层、固定宽度、任意实数权重的 softmax attention 在 toggle 上准确率 ≥ 0.9 需要 T 超过某阈值」不成立之类——注意 softmax attention 是连续函数，可能逼近很多有限函数；下界必须对**所有 T** 或对宽度做限制，否则可能被大宽度插值绕开。
3. 相比之下，账本侧的正面构造（§4）对 T 是显式的（权重随 T 变化），如果把它与「纯前馈 Transformer 的 T 依赖」做对比，需要非常小心：不要用「宽度/权重随 T」的账本构造去比「固定宽度」的 Transformer，这是不对等比较。

---

## 6. 本轮反例搜索产物与运行记录

脚本：`experiments/expressivity_counterexamples.py`（stdlib + 可选 torch）

```
== 表达力反例搜索 ==
[C1] 代数证书: 保持/翻转两式相减得 -2v = 0，而 v = q1 - q0 = (-1, 1) ≠ 0。
[C1] 抽样有理 D=[['-1/7', '-89/5'], ['31/8', '4/5']] 残差差=['2', '-2'] ≠ 0
[C1] 网格穷举: 625 个 D 矩阵，同时满足 Dv=v 且 Dv=-v 的个数 = 0 (期望 0)
[C2] 同 token 重复 80 步: 坐标步差符号翻转次数 = 0 (期望 0 ⇒ 单调)
[C2] 步差 max|Δs|: 第1步 9.0347e-02 → 第79步 1.7063e-03 (几何衰减 ⇒ 收敛，无法交替)
[C2] 初始状态不同但同 token 的写地址差 = 0.0e+00
[C2] 新/旧寄存器坐标差比值范围 = [0.7876, 0.9810] ⊂ (0,1)（逐坐标收缩）
ALL COUNTEREXAMPLE CHECKS PASSED
```

### 6.1 exp0_toggle.py 输出摘要（2026-12-19，toy，非正式实验）

原始日志：`experiments/logs/exp0_*.log`（`pre_read_linear`、`pre_read_mlp`、`post_read_linear`、`post_read_mlp` 及 seed 1/2、长外推）。

- 共有配置：1 层、1 寄存器、`d_model=16`、2 头、400 步、`batch=64`、`T_train=8`、AdamW lr=2e-3。
- `pre_read + linear`（默认）：T=8 0.864，T=32 0.590，T=64 0.544；`pre_read + mlp`：T=8 0.799，T=64 0.540。
- `post_read + linear`：seed 0/1/2 在 T=8 为 1.000/0.996/1.000；seed 0 在 T=32/64 降至 0.830/0.662；seed 2 在 T=32/64/128/256 为 0.990/0.936/0.851/0.715。
- `post_read + mlp`：seed 0/1/2 在 T=8 均 1.000；seed 0 在 T=16/32/64/128/256 均 1.000；seed 1/2 在 T=8..64 均 1.000。
- 这组数只说明：**在该 toy 与这组超参下**，`post_read` 是必要条件（`pre_read` 两种控制器都失败），`mlp` 对长度外推有增益；它不是 L3 定理的证明，也不应被引用为正式实验结论。
- **K>1 复核与地址诊断（2026-12-19，补测）**：仅把 `--registers` 从 1 提到 2（其余同上，seed 0），`post_read + linear` 在 T=8/16/32/64 为 1.000/0.999/0.999/0.988，`post_read + mlp` 为 1.000/1.000/0.999/0.965（日志 `experiments/logs/exp0b_K2_*.log`）。**地址诊断**（`--diag`，`exp0b_K2_post_read_linear_diag.log`）：write_addr 按 token 明显分流（token0 平均 `[0.735, 0.265]`，token1 平均 `[0.132, 0.868]`；argmax 比例 `[0.383, 0.617]`），read_addr 平均 `[0.350, 0.650]`、`mean_max=0.742`——**两个寄存器都在用，没有塌缩到单寄存器**。因此 K=2 的提升不是简单退化解，而可能来自 token 路由的两寄存器分工/额外状态容量；单纯 K>1 不构成障碍的结论不变，但「必然塌缩」的解释被这次诊断修正为「可以塌缩，但实际训练未必塌缩」。
- **3 状态 cycle（2026-12-19，补测）**：任务 `token∈{0,1}`，0 保持、1 前进 mod 3；配置同 exp0（1 层、K=1、d=16、400 步、T_train=8、seed 0）。`post_read + linear` 在 T=8/16/32/64 为 1.000/0.979/0.747/0.547（`layernorm`）；`pre_read + linear` 为 0.907/0.642/0.492/0.412；`post_read + mlp` 为 1.000/1.000/1.000/1.000。**LayerNorm 消融**：`post_read + linear` 换 `norm=rms`（无参数 RMSNorm）为 0.995/0.767/0.552/0.446，换 `norm=none`（恒等）为 1.000/0.971/0.582/0.404（日志 `experiments/logs/exp0_cycle3_*.log`）。去掉 LN / 换成无参数归一化**没有**让线性头更强（反而略差），因此「LN 非线性是线性头障碍」不成立；线性头拟合训练长度的能力来自 `sigmoid/tanh` 对含状态的输入本身已非线性（以及向量状态），瓶颈在更长序列上的误差累积/外推稳定性。

### 6.2 受约束 one-hot K=2 探针（`experiments/l2b_onehot_probe.py`，2026-12-19）

独立脚本，固定 K=2 标量寄存器 `s∈R²`（不接 LedgeredAttention 自由模型）：状态 q 的目标编码为 one-hot `e_q`。
每步 `readout = dense softmax(query·s)` 或 `one_hot(argmax(s))`；写 `addr=softmax(W_addr·feat)`，
`gate=σ(...)`、`cand=tanh(...)` 分 `shared`（单标量，所有寄存器共用）与 `per_register`（K 维）两版；
更新沿用 `s_k'=(1-addr_k·gate_k)s_k + addr_k·gate_k·cand_k`；控制器分 `linear` 与 1 隐层 GELU `mlp`。
成功判据（事先定义）：`argmax(s)==target` 且 `max(s)≥1−ε` 且 `|Σs−1|≤ε`（ε=0.05），并同时报告任务准确率与写地址分布。
任务：toggle（0 保持、1 翻转），T_train=8，600 步，seed 0；日志 `experiments/logs/l2b_probe_*.log`。

| controller | mode | read | T=8 acc | exact one-hot | 备注（T=8） |
|---|---|---|---|---|---|
| linear | shared | dense | 1.000 | 0.000 | 用非 one-hot 软状态解题：mean_max=0.587, sum_err=0.812；write_addr mean=[0.29,0.71]，addr_max=0.866，onehot_frac=0.325 |
| linear | shared | onehot | 0.483 | 0.000 | 未学习（hard argmax 切断对状态的梯度） |
| linear | per_register | dense | 0.692 | 0.000 | state 漂到负值（mean_max=-0.168, sum_err=1.796） |
| linear | per_register | onehot | 0.483 | 0.000 | 未学习（硬读无梯度） |
| mlp | shared | dense | 0.483 | 0.483 | 退化为恒定 one-hot q0（q0 exact=1.000, q1=0.000, state1_frac=0）；acc 随机 |
| mlp | shared | onehot | 0.483 | 0.000 | 未学习（硬读无梯度） |
| mlp | per_register | dense | 0.702 | 0.000 | write_addr 近 one-hot（onehot_frac=0.908）但状态仍非 one-hot，且漂到负值（mean_max=-0.134） |
| mlp | per_register | onehot | 0.483 | 0.000 | 未学习（硬读无梯度） |

**怎么读这组结果（含两个必须写清的 caveat）**：

1. **共享标量版无法做到「清除旧寄存器 + 置位新寄存器」**：`linear+shared+dense` 能到任务 acc=1.000，但它的 state 完全不是 one-hot（exact=0，sum_err=0.812）——它绕开了 one-hot 约束，用软/分布式状态解题；`mlp+shared+dense` 只学到退化的恒定 q0 one-hot（q1 覆盖率 0），不是 toggle。这与「共享标量 gate/cand 的秩一同号约束」方向一致。
2. **per-register 版本也没有做到精确 one-hot**：`linear/mlp + per_register + dense` 任务 acc 只有 0.692/0.702，exact=0，且状态漂到负值（tanh 候选可为负，权重混合后可越出 [0,1]）。在「softmax 写地址（Σaddr=1）+ sigmoid gate∈(0,1) + tanh cand∈(−1,1) + 凸组合更新」下，要同时让新寄存器达到 ~1、旧寄存器清到 ~0，会受 `addr` 归一化与 gate/cand 上界共同限制：per-register 只解开了同号约束，没解开「地址和为一、单步乘子上界<1」的约束。因此 per-register 对照**不能**单独证明障碍只来自共享标量。
3. **`read=onehot` 四组全部失败在优化层面而非表达力层面**：硬 `argmax` 读出使 loss 对状态的梯度为 0（输出头只从离散 readout 学），写控制器没有学习信号；要测 hard read 需要 straight-through 或 REINFORCE/枚举搜索，当前结果不能用于判断 one-hot 读下的表达力。
4. **成功判据的陷阱**：`exact_onehot` 单独看会被「恒定 q0」骗（随机序列里约一半目标为 q0）；必须同时看 `q0/q1` 分项 exact、`state1_frac` 与任务 acc。已按此修正脚本输出。

#### 6.2.1 强制 one-hot（straight-through）结果：秩一写障碍不是绝对不可能（2026-12-19）

按审阅意见给探针加了 `--force_onehot`（每步写后 `s ← onehot(argmax(s_raw))`，反向 straight-through）与 `--read_st`（hard read 的直通梯度），600 步、T_train=8、seed 0 的 8 配置结果：

| controller | mode | read | T=8 acc | exact one-hot | 备注 |
|---|---|---|---|---|---|
| linear | shared | dense | **1.000** | **1.000** | 外推到 T=16/32/64 仍 1.000/1.000/1.000 |
| linear | shared | onehot (+st) | **1.000** | **1.000** | 外推到 T=64 仍 1.000 |
| linear | per_register | dense | 0.551 | 0.449 | 未解 |
| linear | per_register | onehot (+st) | 0.483 | 0.483 | 恒定 q0 |
| mlp | shared | dense | 0.483 | 0.483 | 恒定 q0 |
| mlp | shared | onehot (+st) | 0.640 | 0.640 | 偏向 q1（state1_frac=0.876），未解 |
| mlp | per_register | dense | 0.551 | 0.449 | 未解 |
| mlp | per_register | onehot (+st) | 0.483 | 0.483 | 恒定 q0 |

种子稳定性（linear + shared，10 seeds）：`dense` 下 3/10（seed 0,4,6）达到 acc=exact=1.000；`onehot` 下 1/10（seed 0）达到 1.000。失败种子多为恒定态或 ~0.55 部分解。

**机制诊断（seed 0, linear+shared+dense，`--diag`，`l2b_probe_forced_linear_shared_dense_diag.log`）**：

```
q=0 token=0: raw=[ 0.9553, -0.6202] -> [1,0]   addr=[0.0348, 0.9652]
q=0 token=1: raw=[-0.8115, -0.0647] -> [0,1]   addr=[0.9331, 0.0669]
q=1 token=0: raw=[-0.0,     0.7198] -> [0,1]   addr=[0.0002, 0.9998]
q=1 token=1: raw=[-0.0623, -0.4260] -> [1,0]   addr=[0.0805, 0.9195]   (注：addr 第1项=0.0805)
```

翻转步（token=1）中，`raw` 的两个寄存器坐标**都为负**：从 q0 翻到 q1 时旧寄存器被推得比新寄存器更负（−0.812 < −0.065），argmax 选中 q1；反向同理（−0.062 > −0.426）选中 q0。也就是说：

- 共享标量 `gate/cand` 的「同号」约束**不妨碍 argmax 意义下的 one-hot 状态转移**：候选取负、让旧寄存器下降得比新寄存器更多，就能让新寄存器成为 argmax；
- 之前「秩一写障碍使 one-hot 无法解 toggle」的强结论**被这个构造直接推翻**（存在解，且 linear+shared 在 2/4 个「模式×读」组合上 seed 0 可学、10 seed 中 3/10 或 1/10 可学）；
- 但仍然成立的是：**这不是 SGD 稳定能学到的解**（10 seeds 中仅 3/10 dense、1/10 onehot 成功；多数种子停在恒定态或 0.55 部分解；MLP/per-register 这次也没找到），而且它依赖「先算 raw、再取 argmax」的直通投影允许 raw 越界为负——如果没有投影、要求 `s∈[0,1]` 且 `Σs=1` 精确保持，则负值解不可用；
- 因此论文中可写的表述从「不可能」退为：「在凸组合 + 有界 gate/cand + softmax 地址下，精确 one-hot 转移存在（需负 raw 值 + argmax 相对序技巧），但非凸组合/非负 simplex 约束下该技巧不可用；SGD 也非稳定可发现」。若要恢复不可能性定理，需要明确加上 `s ∈ simplex` 的约束后再证。

#### 6.2.2 非负 candidate 强制 one-hot：8/8 塌缩到恒定态 + 单步不可能证明（2026-12-19；Lean 形式化 2026-12-20）

按审阅意见用 `--cand_bounds sigmoid`（cand=σ(·)∈(0,1)，堵住负 raw 技巧；注意不用 softmax 投影，因为 softmax 保序不挡 argmax 翻转）重跑 8 配置（`--force_onehot --read_st --cand_bounds sigmoid`，600 步，seed 0，日志 `experiments/logs/l2b_probe_nonneg_*.log`）：

| controller | mode | read | T=8 acc | exact one-hot | 备注 |
|---|---|---|---|---|---|
| linear | shared | dense | 0.483 | 0.483 | 恒定 q0（q0=1.000, q1=0.000, state1_frac=0） |
| linear | shared | onehot | 0.483 | 0.483 | 恒定 q0 |
| linear | per_register | dense | 0.483 | 0.483 | 恒定 q0 |
| linear | per_register | onehot | 0.483 | 0.483 | 恒定 q0 |
| mlp | shared | dense | 0.483 | 0.483 | 恒定 q0 |
| mlp | shared | onehot | 0.483 | 0.483 | 恒定 q0 |
| mlp | per_register | dense | 0.483 | 0.483 | 恒定 q0 |
| mlp | per_register | onehot | 0.483 | 0.483 | 恒定 q0 |

**单步翻转不可能的代数证明**（对探针模型，任意 `n`，状态 one-hot `s=e_q`，非负地址 `a≥0, Σa=1`，gate `g∈(0,1)`，候选 `c∈[0,1)`，凸组合更新 `s_k'=(1-a_k g_k)s_k + a_k g_k c_k`，shared/per-register 均适用）：

- 非活动寄存器：`s'_k = a_k g_k c_k < a_k`（`a_k>0` 时因 `g_k,c_k<1`；`a_k=0` 时 `s'_k=0 < s'_q`）；
- 活动寄存器：`s'_q = 1 - a_q g_q(1-c_q) ≥ 1 - a_q`（因 `0<g_q(1-c_q)<1`；若 `a_q=0` 取等号，仍不影响结论）；
- 任意 `k≠q` 由 `Σa=1, a≥0` 得 `a_k ≤ 1 - a_q`；若 `a_k>0`，则 `s'_k < a_k ≤ 1 - a_q ≤ s'_q`；若 `a_k=0`，直接有 `s'_k=0<s'_q`。故 `s'_k<s'_q`，翻转不可能。

因此在「非负 candidate + 有界 gate∈(0,1) + softmax 写地址 + one-hot 状态 + 凸组合更新」下，**任何单步翻转都不可能**（shared 与 per-register 都一样）。诊断也吻合（`l2b_probe_nonneg_linear_shared_dense_diag.log`）：token=1 从 q0 出发 raw=`[0.9999, 0.8100]`，argmax 仍为 0。

**Lean 形式化**（2026-12-20，`LedgeredAttention/Expressivity.lean`）：
- `onehot_nonneg_write_preserves_argmax`：直接陈述上述不等式结论，`n` 任意（`Fin n`），前提 `ha0 : ∀k, 0≤a k`、`ha1 : ∑k, a k = 1`、`hg0 : ∀k, 0<g k`、`hg1 : ∀k, g k<1`、`hc0 : ∀k, 0≤c k`、`hc1 : ∀k, c k<1`；对任意 `k≠q` 证 `gatedWrite a g c (oneHotState q) k < gatedWrite a g c (oneHotState q) q`；
- `onehot_nonneg_flip_impossible`：对任意 `q'≠q` 给出 `gatedWrite … q' < gatedWrite … q`，即单步翻转不可能；
- `onehot_shared_scalar_no_sum_no_flip`：shared 标量 gate/candidate 的加强版——不需要 `Σa=1` 或 `a≥0`，只要 `a k≤1`、`0<g<1`、`0≤c≤1`，就有 `gatedWrite a (fun _=>g) (fun _=>c) (oneHotState q) k < … q`（任意 `k≠q`）。证明链：`s'_k=a_k g c ≤ g c < 1−g(1−c) ≤ 1−a_q g(1−c)=s'_q`。
- 已加入 `Audit.lean`；删 `build\.lake\build` 后 clean rebuild 49.1 s / 1266 jobs，**41/41 theorem** 审计通过，audit 仅依赖 `{propext, Classical.choice, Quot.sound}`（日志 `experiments/logs/verify_clean_41.log`）。
- **多步推论分模型**：
  - **强制 one-hot 探针**：每步前向硬投影回 one-hot（`--force_onehot`；硬投影确实改变前向状态机，straight-through 只是反向梯度近似），因此每步都重新建立 `oneHotState q` 前提。单步定理说明本步 argmax 仍为 q，于是由归纳，任意多步后强制状态仍为初始 q，不能翻转。这是 8/8 探针塌缩到恒定 q0 的证明（对 softmax 地址 per-register 与 shared 标量版均成立）。
  - **完整 `LedgeredLayer`（无强制投影）**：`cand_bounds="sigmoid"` 时写后状态软化、不保持精确 one-hot，下一步不再满足 `oneHotState` 前提，单步定理**不能直接迭代到多步**；多步行为是开放的（§6.2.4）。

**更长优化预算（3000 步，tanh 候选，强制 one-hot，seed 0）** 没有救回 MLP/per-register（日志 `l2b_probe_forced_long_*.log`）：mlp+shared（dense/onehot）均 0.640（偏 q1，state1_frac=0.876）；mlp+per_register dense 0.551、onehot 0.483；linear+per_register dense 0.551、onehot 0.483。结合 10 seeds 中 linear+shared 仅 3/10 或 1/10 成功，说明「解存在但优化景观差」+「非负约束下解不存在」两层要分开记录。

#### 6.2.3 写地址解耦（去掉 `Σa=1`）：shared 仍被更强障碍锁住，per-register 可翻转但 SGD 不稳（2026-12-20）

脚本新增 `--addr_mode decoupled`：`addr = sigmoid(W_addr z)`，每个寄存器独立 `a_k∈(0,1)`，不再 `Σa=1`；其余保持 `--cand_bounds sigmoid --force_onehot --read_st`（非负 candidate、有界 gate、强制 one-hot）。跑 8 配置 600 步 seed 0（日志 `experiments/logs/l2b_probe_decoupled_nonneg_*.log`）与 3000 步 seed 0（`..._long_*.log`）：

- **shared 4/4 仍恒定 q0**（600 步与 3000 步均 acc≈0.483–0.517，exact≈0.483，state1_frac=0）。这不是 `Σa=1` 的作用，而是上面已 Lean 化的 shared 标量加强障碍：`a_k≤1`（sigmoid 给出）、`g<1`、`c≤1` 已足够使单步翻转不可能，**无需 `Σa=1`**。
- **per_register（地址/门控/候选均逐寄存器）在解耦后可翻转，但 SGD 非稳健**：5 seeds × 600 步、T=8 的成功率（acc=exact=1.000）：
  - `linear+dense`: **2/5**（seed 2,4；seed 0 恒定 q0，seed 1/3 q1 偏置 0.524）；
  - `linear+onehot`: **0/5**（5 个 seed 均恒定 q0）；
  - `mlp+dense`: **3/5**（seed 2,3,4）；
  - `mlp+onehot`: **2/5**（seed 3,4）。
  解出的 seed 外推到 T=16/32/64 仍 acc=exact=1.000（外推日志 `l2b_probe_decoupled_nonneg_per_register_*_seed*.log`，5-seed 汇总日志 `l2b_probe_decoupled_nonneg_multiseed.log`）。单 seed 0 的 3000 步长预算未解出（T=8 acc≤0.551）。
- **机制诊断**（`linear+per_register+dense` seed 2，`l2b_probe_decoupled_nonneg_per_register_linear_dense_seed2_diag.log`）：q0→q1 翻转步 raw=`[0.2574, 0.7850]`，写地址 `[0.9495, 0.9655]`——两个地址同时接近 1，在 softmax 下不可能；解耦后每寄存器独立的地址强度让“旧寄存器压低 + 新寄存器抬高”同时发生。`mlp+per_register+dense` seed 2 更极端：翻转步 raw=`[0.0021, 0.9974]`，addr=`[1.0, 1.0]`。

**结论收窄**：单步不可能性在一般 per-register 形式下依赖 `Σa=1`（解耦后存在可学解：`linear+dense` 2/5，其中 seed 2 已有四转移证书；`mlp+dense` 3/5，目前只有随机评估，尚无四转移证书）；在 shared 标量形式下依赖更弱的 `a_k≤1`（解耦也无效）。因此“地址归一化是障碍”只对 per-register 成立；“有界 gate/candidate 是障碍”在 shared 模式下要加上有界地址 `a_k≤1` 一起说，才是准确的表述。

#### 6.2.3.1 证据补强：强制 one-hot 解的四转移穷举证书（2026-12-20）

随机评估到 1.000 只能说明“在测试分布上找到数值解”。为把两个已解出的强制 one-hot 探针升级为**全序列存在性证书**，`experiments/transition_certificate.py` 按原配置确定性重训、把训练后全部权重存入 JSON（`experiments/certificates/*.json`），并穷举验证 `q∈{0,1} × token∈{0,1}` 四个转移：

1. **`probe_linear_shared_tanh_seed0`**（`linear + shared + dense`，`cand_bounds=tanh`，`addr_mode=softmax`，`force_onehot=True, read_st=True`，seed 0，600 步，27 参数）：
   - q=0, token=0 → target 0：raw=`[0.955279,-0.620218]`，强制状态 `[1,0]`，pred=0 ✓
   - q=0, token=1 → target 1：raw=`[-0.811533,-0.064716]`，强制状态 `[0,1]`，pred=1 ✓
   - q=1, token=0 → target 1：raw=`[-3.2e-05,0.719754]`，强制状态 `[0,1]`，pred=1 ✓
   - q=1, token=1 → target 0：raw=`[-0.062307,-0.425968]`，强制状态 `[1,0]`，pred=0 ✓
   - 4/4 转移正确；另穷举 T=1..8 全部序列共 3586 个位置，错误 0，状态精确 one-hot 误差 0。
2. **`probe_linear_per_register_decoupled_sigmoid_seed2`**（`linear + per_register + dense`，`cand_bounds=sigmoid`，`addr_mode=decoupled`，`force_onehot=True, read_st=True`，seed 2，600 步）：
   - q=0, token=0 → raw=`[0.944379,0.036957]` → `[1,0]`，pred 0 ✓
   - q=0, token=1 → raw=`[0.257403,0.784998]` → `[0,1]`，pred 1 ✓
   - q=1, token=0 → raw=`[0.066394,0.953012]` → `[0,1]`，pred 1 ✓
   - q=1, token=1 → raw=`[0.635248,0.374979]` → `[1,0]`，pred 0 ✓
   - 4/4 转移正确；穷举 T=1..8 共 3586 个位置错误 0，状态误差 0。

**归纳证书**：强制 one-hot 前向每步输出精确 `e_{argmax(raw)}`；四转移表覆盖全部 `(q, token)` 组合，并同时验证状态与分类 logits 正确；从 `q=0` 出发对序列长度归纳，任意长度任意序列都正确。这证明的是**这两个具体权重配置**（以及同构配置）存在全序列解，不是所有 seed/所有配置都稳定可学；随机评估的 seed 成功率与优化不稳定性仍按原口径记录。日志 `experiments/logs/transition_certificate.log`。

**离线核验模式（`--verify-json`）**：`python experiments/transition_certificate.py --verify-json`（可跟任意个 JSON 路径；不带路径则核验两份默认证书）只依赖 Python 标准库，不 import Torch、不重训；直接按 JSON 权重重算前向、四转移与 T=1..8 穷举，并比对参数量（27/37）、记录数值（容差 2e-5）与穷举计数。已用 `python -S`（禁用 site-packages，确认无 Torch 也能跑）验证通过：两份证书均 4/4、3586 位置 0 错、与记录值最大偏差 `<5e-7`（日志 `experiments/logs/transition_certificate_verify.log`）。

#### 6.2.4 完整 `LedgeredLayer` 对齐：坐标级 shared-scalar 写，sigmoid 适用 / tanh 有反例（2026-12-20）

检查 `reference/model.py::LedgeredLayer.step` 的实际写更新：

- `cache["regs"]` 形状 `(B,K,D)`：每个寄存器是 `D` 维向量；
- `addr = softmax(W_addr z)` 形状 `(B,K)`：`a_k∈[0,1]`、`Σ_k a_k=1`，同一地址向量跨坐标 `d` 共享；
- `gate = σ(W_gate z)` 形状 `(B,D)`：按坐标 `d` 独立、跨 `K` 个寄存器共享；
- `cand = tanh(W_val z)` 或 `σ(W_val z)` 形状 `(B,D)`：按坐标 `d` 独立、跨 `K` 个寄存器共享；默认 `tanh` 可为负；
- `w = addr[:,:,None] * gate[:,None,:]`，`s' = (1-w)s + w cand[:,None,:]`。

因此对每个坐标 `d`，K 个寄存器切片恰好是 shared-scalar 探针写 `s'_{k,d}=(1-a_k g_d)s_{k,d}+a_k g_d c_d`，与 `onehot_shared_scalar_no_sum_no_flip` 的形式一致（该定理甚至不需要 `Σa=1`；softmax 给出的 `a_k∈[0,1]` 已足够）。差别只在 candidate 的符号：

- **`cand_bounds="sigmoid"`**：`0<g_d<1`、`0<c_d<1`、`a_k≤1`，逐坐标满足定理前提。若某坐标的 K 切片初始为 one-hot（argmax 在 `q_d`），单步写后该坐标 argmax 仍为 `q_d`。新增开关 `LAConfig.cand_bounds ∈ {"tanh","sigmoid"}`，**默认保持 `tanh`**（不切换）：既有结果均在 `tanh` 下产生；`tanh` 的负 raw 绕开是有信息量的正面发现；`sigmoid` 用 `--cand_bounds sigmoid` 显式选择，论文并列报告两种模式。参数数量与默认行为不变。
- **默认 `cand_bounds="tanh"`**：`c_d` 可为负，不满足 `c_d≥0`，**不在定理覆盖范围内**。反例：`K=2, s=e_0, a≈[1,0], g=0.952574, c=-0.995055`，则 `s'_0≈(1-0.952574)+0.952574·(-0.995055)≈-0.9004`，`s'_1≈-9.5e-8`（因 `a_1=1e-7` 略负），argmax 从 `0` 翻到 `1`。因此 Lean 单步障碍定理只适用于 `cand_bounds="sigmoid"`；默认 `tanh` 是绕开定理的情形。
- **LayerNorm / token 加法 / 注意力读出**只改变 `a,g,c` 的取值，不改变 `a_k≤1`、`g_d∈(0,1)`、非负 candidate 时 `c_d∈(0,1)` 的界；`LedgeredAttentionLM` 每层有独立 `cache["regs"]`，层间不共享寄存器状态。
- **边界（区分模型）**：即便 `sigmoid` 下，完整 `LedgeredLayer` 写后非活动寄存器为 `a_k g_d c_d>0`、活动寄存器为 `1-a_q g_d(1-c_d)<1`，**不保持精确 one-hot**（例：`a=[0.5,0.5], g=0.9, c=0.5`，`[1,0]→[0.775,0.225]`，argmax 仍在 0）。所以对**无强制投影的完整层**，定理只保证“从 one-hot 切片出发的单步 argmax 不回退”，不能直接迭代出多步；多层之间也无寄存器状态传递。相反，**强制 one-hot 探针**每步硬投影重整为 exact one-hot，单步定理可归纳到任意多步（§6.2.2）；硬投影改变前向状态机，straight-through 只是反向梯度近似。

数值验证脚本 `experiments/align_full_layer.py`（实际 `LedgeredLayer` 实例，零权重+指定 bias 固定 `a/g/c`，日志 `experiments/logs/full_layer_alignment.log`）：
- 实际写后状态与逐坐标 shared 公式最大误差 `5.960e-08`；
- `sigmoid`：200 次随机试验（`K=4,D=4,B=8`）argmax 翻转 `0/200`；精确 one-hot 保持 `0/200`；
- `tanh`：上述反例在实际层中复现，`argmax before=[0,0] → after=[1,1]`；
- `exp0_toggle.py` 已加 `--cand_bounds {tanh,sigmoid}`；两种模式各 2 步 CPU smoke 均通过（参数均为 4211，仅证明跑通，不是实验结果；日志 `experiments/logs/exp0_cand_tanh_smoke.log`、`exp0_cand_sigmoid_smoke.log`）。
- 本轮未新增 Lean theorem，审计仍为 **41/41**。

#### 6.2.5 单标量 ±1 对照：两点域在 tanh 下 5/5 易插值，sigmoid 下 +1 吸收（2026-12-20）

脚本 `experiments/scalar_pm1_control.py`。状态是**单个标量** `s∈{−1,+1}`（不是 K 个 one-hot 寄存器），读出固定：`logits=[s,−s]`（`s=+1→类0`，`s=−1→类1`），无学习输出头。写控制器是 `z=[one_hot(token,2), s]` 上的线性头：`g=σ(W_g z+b_g)`，`c=tanh` 或 `σ`，`raw=(1−g)s+g c`，`s_new=sign(raw)`（前向硬 ±1，straight-through）。训练同 toggle：`B=64,T_train=8,lr=3e-3,600步`，5 seeds（0–4），日志 `experiments/logs/scalar_pm1_tanh_control.log`、`scalar_pm1_sigmoid_control.log`：

- **`cand=tanh`**：5/5 seeds 在 `T=8/16/32/64` 全部 `acc=1.000`；状态 ±1 均衡（`plus≈0.500`）。最终 loss 均为 `0.1269`，这是固定读出 margin 为 1 的交叉熵下界 `log(1+e^{−2})`，不是训练不足。机制：`s=+1→−1` 需要 `g(1−c)>1`（如 `g≈0.9,c≈−0.9`），`s=−1→+1` 需要 `g(1+c)>1`（如 `g≈0.9,c≈+0.9`），线性头都能做到。
- **`cand=sigmoid`**：5/5 seeds 全部把 `s` 永久锁在 `+1`（`plus=1.000`），各 T `acc≈0.500–0.502`。原因是 `s=+1` 时 `raw=1−g(1−c)>1−g>0`（`0<g<1, 0<c<1`），一步内 `+1→−1` 不可能，`+1` 是吸收态。
- **对照含义**：「两点域 + 固定读出 + 线性控制器」在允许负 candidate 时非常好插值（5/5 且外推到 T=64 全对），说明 toggle 任务本身与线性头并非瓶颈；one-hot K 寄存器探针的共享标量失败是特定写规则的障碍。同时 sigmoid 在最小 ±1 对照里也直接暴露了“非负 candidate 挡住一个翻转方向”，与 §6.2.2 的证明方向一致。注意这是不同状态编码的对照，不是同一探针的消融。

#### 6.2.6 更多优化预算：加步数与改学习率均未救回既有失败 seed（2026-12-20）

脚本 `experiments/probe_budget_scan.py`，沿用 `l2b_onehot_probe.py` 的 `per_register + decoupled + sigmoid + force_onehot + read_st`，`batch=64,T_train=8`。只重跑 600 步时失败的 seed：

- **加步数**（`steps=2000, lr=3e-3`，13 个先前失败 seed，日志 `experiments/logs/probe_budget_long.log`）：救回 **0/13**。
  - `linear+onehot` seeds 0–4：0/5（全部 acc≤0.551，exact≤0.483）；
  - `linear+dense` seeds 0,1,3：0/3（均 T=8 acc=0.551, exact=0.449）；
  - `mlp+dense` seeds 0,1：0/2（同上）；
  - `mlp+onehot` seeds 0,1,2：0/3（acc≤0.551, exact≤0.483）。
  - 所有跑到 2000 步仍停在 loss≈0.68–0.69，未出现新的解出轨迹。
- **改学习率**（`steps=1200`，`lr ∈ {1e-3, 1e-2}`，`linear/mlp + onehot` seeds 0,1,2，共 12 组，日志 `experiments/logs/probe_budget_lr.log`）：救回 **0/12**（acc≤0.551, exact≤0.483）。
- **口径**：这不能证明这些 seed 无解或全局 SGD 一定失败；它只说明「把步数从 600 加到 2000」与「学习率在 1e-3–1e-2 间调整」没有改变这些已落入失败盆地的初始化。解存在的证据现已由 §6.2.3.1 的四转移穷举证书 + 归纳给出（针对两个具体解出权重配置），不再仅依赖随机评估到 1.000；400 步随机评估 T=64 仍是支持性实验，不是证书本身。因此「存在解 ≠ SGD 稳定发现」的分离保持不变，且更偏向优化景观/初始化盆地问题，而不是单纯步数不足。

#### 6.2.7 表达力边界总表（阶段总结，可按模型标签直接作为论文小节底稿）

| 设定（模型标签） | 结论 | 证据 |
|---|---|---|
| 强制 one-hot 探针 + 非负 candidate + shared 标量（softmax 地址） | 任意多步不可翻转（单步定理归纳） | Lean 定理（不需 `Σa=1`）+ 8/8 恒定 q0 |
| 强制 one-hot 探针 + 非负 candidate + per-register + softmax 地址 | 任意多步不可翻转 | Lean 定理（需 `Σa=1`） |
| 强制 one-hot 探针 + linear 写控制器 + 非负 candidate + per-register + 解耦地址（`addr=sigmoid`） | 存在全序列数值解（四转移证书），SGD 不稳 | linear+dense 证书 seed 2 4/4；linear+dense 2/5、linear+onehot 0/5；增预算（linear/mlp 合计）0/13、0/12 |
| 强制 one-hot 探针 + mlp 写控制器 + 非负 candidate + per-register + 解耦地址（`addr=sigmoid`） | 测试分布上找到数值解（**尚无四转移证书**），SGD 不稳 | mlp+dense 3/5、mlp+onehot 2/5（解出 seed 外推 T=64 1.000）；增预算（linear/mlp 合计）0/13、0/12 |
| 强制 one-hot 探针（硬 argmax 投影；ST 仅反向）+ linear 写控制器 + tanh + shared 标量（softmax 地址） | 存在全序列数值解（四转移证书），SGD 不稳 | 证书 seed 0 4/4；linear+shared 3/10、1/10 |
| 完整 `LedgeredLayer` + `cand_bounds="sigmoid"`（无强制投影） | 单步 one-hot 切片 argmax 不回退；多步 open | Lean 定理（逐坐标 shared 标量形式）+ 真实层 200 次 argmax 0/200 |
| 完整 `LedgeredLayer` + 默认 `cand_bounds="tanh"`（无强制投影） | 定理不适用；存在真实单步翻转反例 | 真实层构造反例：负 raw 使旧寄存器压低、新寄存器近 0，argmax 0→1 |
| 单标量 ±1（固定读出 `logits=[s,−s]`） | tanh 5/5 解；sigmoid 5/5 锁在 +1 | 吸收态论证 `raw=1−g(1−c)>1−g>0` |

**适用范围声明**：
- Lean 单步障碍定理适用于 `cand_bounds="sigmoid"` 的完整 `LedgeredLayer`（逐坐标）与探针 shared-scalar 形式；默认 `cand_bounds="tanh"` 有真实单步翻转反例，不在定理覆盖范围内。
- 多步结论分模型：完整层无强制投影，写后状态变软，单步定理不能直接迭代；强制 one-hot 探针每步硬投影重建 `oneHotState` 前提，单步定理归纳到任意多步。
- 硬 one-hot 投影确实改变前向状态机，straight-through 只是反向梯度近似；不能笼统说成“只影响反向”。

---

## 7. 下一步清单（按成本排序）

1. **（已完成）** 反例 C1/C2；更新 README 与叙事：「线性化=定价、C1 排除状态依赖置换；当前 1 层实现不满足 toggle 表达力，需修写控制器」。
2. **（待完成，目前只是构造草图 + toy 支持）** 把 §4 的 L3 构造写成一页严格的 ε-近似证明（明确 MLP 插值引理、LayerNorm 处理、误差递推），并在 toy toggle / 3 状态 cycle 上写小数值实验验证构造权重可行；在严格证明闭合前，论文中不能把 L3 写成“能”。
3. **（已完成）** 把 C1 反例形式化进 Lean：`LedgeredAttention/Expressivity.lean` 的 `linear_toggle_impossible`、`linear_toggle_no_encoding` 已并入根与 `Audit.lean`。后续把 §6.2.2 的单步不可能证明形式化为 `onehot_nonneg_write_preserves_argmax`、`onehot_nonneg_flip_impossible` 与 shared 标量加强版 `onehot_shared_scalar_no_sum_no_flip`（同一文件共 3 条 C2 theorem）；§6.2.3 的地址解耦实验已完成。clean rebuild 后 **41/41 审计通过**（日志 `experiments/logs/verify_clean_41.log`）。§6.2.3.1 四转移穷举证书完成（两个解出配置权重落盘 + 4/4 转移 + 归纳 + 穷举 T≤8 全对）。§6.2.4 完整 `LedgeredLayer` 对齐已完成（坐标级 shared-scalar 写；`cand_bounds="sigmoid"` 适用、`0/200` 翻转；默认 `tanh` 反例可翻转；脚本 `experiments/align_full_layer.py`）。§6.2.5 单标量 ±1 对照完成（tanh 5/5 全对至 T=64；sigmoid 5/5 中 +1 吸收、acc≈0.5）。§6.2.6 追加优化预算完成（先前失败 seed 加步数 0/13、改 lr 0/12 救回；不证明无解，只说明失败盆地未被这两种预算改动打破）。下一步候选：完整层多步软状态演化、fresh seed 盆地统计、其他写参数化。
4. **（已完成第一版，2026-12-19）** 给 `model.py` 加开关 `write_controller="linear"|"mlp"`、`write_input="pre_read"|"post_read"`，并跑 `experiments/exp0_toggle.py` 四种配置的 toy toggle 长度外推；实测结果推翻了「`post_read + linear` 仍不能」的强主张（§3.3 已更正），`post_read + mlp` 外推到 T=256 仍 1.000。下一步：3 状态 cycle / 多寄存器 K>1 反例搜索，确认线性头失败边界是否只在特定编码下成立。
5. **（更远）** 纯前馈 Transformer 下界（§5）——在找到第一个可证或可数值反驳的 toy 命题之前，不写进摘要。
6. **（下一阶段）** 论文写作：§6.2.7 总表 + §6.2.3.1 四转移证书 + §6.2.4 完整层对齐 + §6.2.2/6.2.3 的 Lean 与实验，足以写成论文的“表达力边界”一节；GPU 正式实验（exp3 等）仍是另一条线，等机器。多步定理分模型：强制 one-hot 探针已由归纳推广到任意多步；**完整层的多步软状态演化**是开放问题，不阻塞当前写作。