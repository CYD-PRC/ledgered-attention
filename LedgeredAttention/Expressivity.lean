import LedgeredAttention.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Defs
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

/-!
# 表达力边界

包含两条互补的否定结果，对应 `docs/expressivity_sketch.md`：

1. **C1（线性化模型）**：线性化账本不能模拟 2 状态 toggle（只排除「同一符号依赖当前状态
   产生不同置换」的递推，不否定计数、累加等线性计算；不是“线性模型没有表达力”）。
2. **C2（探针模型）**：非负有界 candidate + softmax 地址 + 有界 gate 的
   one-hot 单步写更新不可能翻转 argmax。多步结论分模型：强制 one-hot 探针可归纳到任意
   多步；无强制投影的完整 `LedgeredLayer` 写后状态软化，单步定理不能直接迭代。

## C1：线性化模型

线性化模型（Schur 消去后的物理模型）为

  `s_t = D *ᵥ s_{t−1} + b(x_t)`，`D : Matrix (Fin n) (Fin n) ℝ` 为常数矩阵，

其中 `b(x_t)` 是输入 token 的加性贡献（对任意线性编码 `B *ᵥ x_t` 都适用）。
考虑 2 状态 toggle 自动机：符号 `0` 保持状态、符号 `1` 翻转状态，两个状态编码为 `q0 ≠ q1`。
四步闭环方程为
* `D q0 + b0 = q0`，`D q1 + b0 = q1`（符号 0 保持）；
* `D q0 + b1 = q1`，`D q1 + b1 = q0`（符号 1 翻转）。

则 `D (q1 − q0) = q1 − q0` 且 `D (q1 − q0) = q0 − q1`，令 `v = q1 − q0` 得 `2v = 0`，
在 ℝ 上 `v = 0`，与 `q0 ≠ q1` 矛盾。因此：

> **线性化模型不能模拟 2 状态 toggle**（任意维数 `n`、任意输入编码、任意状态编码）。

这条否定结果与 `Basic` / `Ledger` / `MatrixLedger` / `NChannel` 的正面定价定理互补：
非互易性由楔积定价；C1 排除的是线性化递推对「同一符号依赖当前状态产生不同置换」的模拟
（如 2 状态 toggle），并不否定线性系统的计数、累加等计算能力；toggle 这类状态依赖置换
需要非线性门控写。
-/

namespace LedgeredAttention

open Matrix

/-- C1 核心：若线性化递推 `D *ᵥ · + b_a` 实现 2 状态 toggle（符号 0 保持、符号 1 翻转），
则两个状态的编码必然重合 `q0 = q1`——即它无法表示两个不同状态。 -/
theorem linear_toggle_impossible {n : ℕ} (D : Matrix (Fin n) (Fin n) ℝ)
    (b0 b1 q0 q1 : Fin n → ℝ)
    (h0 : D *ᵥ q0 + b0 = q0) (h1 : D *ᵥ q1 + b0 = q1)
    (h2 : D *ᵥ q0 + b1 = q1) (h3 : D *ᵥ q1 + b1 = q0) :
    q0 = q1 := by
  have hb1 : D *ᵥ q1 = q1 - b0 := eq_sub_of_add_eq h1
  have hb0 : D *ᵥ q0 = q0 - b0 := eq_sub_of_add_eq h0
  have hA : D *ᵥ (q1 - q0) = q1 - q0 := by
    rw [Matrix.mulVec_sub, hb1, hb0]
    abel
  have hc1 : D *ᵥ q1 = q0 - b1 := eq_sub_of_add_eq h3
  have hc0 : D *ᵥ q0 = q1 - b1 := eq_sub_of_add_eq h2
  have hB : D *ᵥ (q1 - q0) = q0 - q1 := by
    rw [Matrix.mulVec_sub, hc1, hc0]
    abel
  have hEq : q1 - q0 = q0 - q1 := by rw [← hA, hB]
  funext i
  have hi := congrFun hEq i
  simp only [Pi.sub_apply] at hi
  linarith

/-- C1 的否定形式：只要两个状态编码不同 `q0 ≠ q1`，就不存在任何常数矩阵 `D`
与输入项 `b0, b1` 能实现 2 状态 toggle。 -/
theorem linear_toggle_no_encoding {n : ℕ} (D : Matrix (Fin n) (Fin n) ℝ)
    (b0 b1 q0 q1 : Fin n → ℝ)
    (h0 : D *ᵥ q0 + b0 = q0) (h1 : D *ᵥ q1 + b0 = q1)
    (h2 : D *ᵥ q0 + b1 = q1) (h3 : D *ᵥ q1 + b1 = q0)
    (hneq : q0 ≠ q1) : False :=
  hneq (linear_toggle_impossible D b0 b1 q0 q1 h0 h1 h2 h3)

/-! ### C2（探针模型）：非负 one-hot 单步写障碍

对应 `docs/expressivity_sketch.md` §6.2.2。设 `K` 个寄存器状态为 `oneHotState q`，
写更新为
`gatedWrite a g c s k = (1 - a k * g k) * s k + a k * g k * c k`，
其中地址 `a` 非负且 `∑ a = 1`（softmax 地址），门控 `0 < g k < 1`，
候选 `0 ≤ c k < 1`（非负有界 candidate，包含 sigmoid、截断/有界 ReLU 等；普通无界 ReLU 不满足上界）。
则一次写之后旧活动寄存器 `q` 仍严格大于所有其他寄存器，argmax 不可能翻转。
-/

/-- 第 `q` 个寄存器为 1、其余为 0 的 one-hot 状态。 -/
noncomputable def oneHotState {n : ℕ} [DecidableEq (Fin n)] (q : Fin n) : Fin n → ℝ :=
  fun k => if k = q then 1 else 0

/-- 探针模型的单步写更新：softmax 地址 `a`、有界 gate `g`、有界 candidate `c`。 -/
noncomputable def gatedWrite {n : ℕ} (a g c s : Fin n → ℝ) : Fin n → ℝ :=
  fun k => (1 - a k * g k) * s k + a k * g k * c k

/-- 非负 one-hot 单步写障碍：在 `∑ a = 1`、`0 < g < 1`、`0 ≤ c < 1` 下，
一次 `gatedWrite` 之后旧活动寄存器 `q` 严格大于任意其他寄存器 `k ≠ q`；
因此单步内 argmax 不可能从 `q` 翻转。 -/
theorem onehot_nonneg_write_preserves_argmax {n : ℕ} [DecidableEq (Fin n)]
    (a g c : Fin n → ℝ) (q : Fin n)
    (ha0 : ∀ k, 0 ≤ a k) (ha1 : ∑ k, a k = 1)
    (hg0 : ∀ k, 0 < g k) (hg1 : ∀ k, g k < 1)
    (hc0 : ∀ k, 0 ≤ c k) (hc1 : ∀ k, c k < 1)
    {k : Fin n} (hk : k ≠ q) :
    gatedWrite a g c (oneHotState q) k < gatedWrite a g c (oneHotState q) q := by
  unfold gatedWrite oneHotState
  simp [hk]
  have haq_le : a q ≤ 1 := by
    have h := Finset.single_le_sum (f := a) (fun i _ => ha0 i) (Finset.mem_univ q)
    simpa [ha1] using h
  have haq_sum : a q + ∑ i ∈ Finset.univ.erase q, a i = 1 := by
    rw [Finset.add_sum_erase _ _ (Finset.mem_univ q)]
    exact ha1
  have hak_mem : k ∈ Finset.univ.erase q :=
    Finset.mem_erase.mpr ⟨hk, Finset.mem_univ k⟩
  have hak_le_sum : a k ≤ ∑ i ∈ Finset.univ.erase q, a i :=
    Finset.single_le_sum (f := a) (fun i _ => ha0 i) hak_mem
  have hak_le : a k ≤ 1 - a q := by linarith
  have hgc_le : g q * (1 - c q) ≤ 1 := by
    calc g q * (1 - c q) ≤ g q * 1 := by
          exact mul_le_mul_of_nonneg_left (by linarith [hc0 q]) (le_of_lt (hg0 q))
      _ = g q := mul_one _
      _ ≤ 1 := le_of_lt (hg1 q)
  have haq_prod_le : a q * (g q * (1 - c q)) ≤ a q := by
    calc a q * (g q * (1 - c q)) ≤ a q * 1 :=
          mul_le_mul_of_nonneg_left hgc_le (ha0 q)
      _ = a q := mul_one _
  have hwq_ge : 1 - a q ≤ (1 - a q * g q) * 1 + a q * g q * c q := by
    nlinarith [haq_prod_le]
  by_cases hak : a k = 0
  · have hwk0 : a k * g k * c k = 0 := by simp [hak]
    have hagq_lt : a q * g q < 1 := by
      calc a q * g q ≤ 1 * g q :=
            mul_le_mul_of_nonneg_right haq_le (le_of_lt (hg0 q))
        _ = g q := one_mul _
        _ < 1 := hg1 q
    have hq_rhs_pos : 0 < (1 - a q * g q) * 1 + a q * g q * c q := by
      have h2 : 0 ≤ a q * g q * c q :=
        mul_nonneg (mul_nonneg (ha0 q) (le_of_lt (hg0 q))) (hc0 q)
      nlinarith
    rw [hwk0]
    simpa using hq_rhs_pos
  · have hak_pos : 0 < a k := lt_of_le_of_ne (ha0 k) (Ne.symm hak)
    have hgc_k_lt1 : g k * c k < 1 := by
      calc g k * c k ≤ g k * 1 :=
            mul_le_mul_of_nonneg_left (le_of_lt (hc1 k)) (le_of_lt (hg0 k))
        _ = g k := mul_one _
        _ < 1 := hg1 k
    have hwk_lt : a k * g k * c k < a k := by
      calc a k * g k * c k = a k * (g k * c k) := by ring
        _ < a k * 1 := mul_lt_mul_of_pos_left hgc_k_lt1 hak_pos
        _ = a k := mul_one _
    linarith

/-- 单步翻转不可能：对任意候选目标 `q' ≠ q`，写后 `q'` 的坐标严格小于旧活动寄存器 `q`，
因此一步之内 `q'` 不可能成为状态最大值，更不可能完成 `q → q'` 的翻转。 -/
theorem onehot_nonneg_flip_impossible {n : ℕ} [DecidableEq (Fin n)]
    (a g c : Fin n → ℝ) (q q' : Fin n)
    (ha0 : ∀ k, 0 ≤ a k) (ha1 : ∑ k, a k = 1)
    (hg0 : ∀ k, 0 < g k) (hg1 : ∀ k, g k < 1)
    (hc0 : ∀ k, 0 ≤ c k) (hc1 : ∀ k, c k < 1)
    (hneq : q' ≠ q) :
    gatedWrite a g c (oneHotState q) q' < gatedWrite a g c (oneHotState q) q :=
  onehot_nonneg_write_preserves_argmax a g c q ha0 ha1 hg0 hg1 hc0 hc1 hneq

/-- 共享标量 gate/candidate 的加强形式：即使去掉 `Σ a = 1`（写地址解耦），
只要每个地址强度有上界 `a k ≤ 1`（无需下界或求和），共享标量 `0 < g < 1` 与 `0 ≤ c ≤ 1`
仍保证 one-hot 单步不能翻转。它说明在 shared 模式下，障碍不只来自 `Σ a = 1`，
还来自「地址权重 `a k ≤ 1` + 共享标量 gate/candidate」的组合。 -/
theorem onehot_shared_scalar_no_sum_no_flip {n : ℕ} [DecidableEq (Fin n)]
    (a : Fin n → ℝ) (g c : ℝ) (q : Fin n)
    (ha1 : ∀ k, a k ≤ 1)
    (hg0 : 0 < g) (hg1 : g < 1)
    (hc0 : 0 ≤ c) (hc1 : c ≤ 1)
    {k : Fin n} (hk : k ≠ q) :
    gatedWrite a (fun _ => g) (fun _ => c) (oneHotState q) k <
      gatedWrite a (fun _ => g) (fun _ => c) (oneHotState q) q := by
  unfold gatedWrite oneHotState
  simp [hk]
  have hL : a k * g * c ≤ g * c := by
    calc a k * g * c = a k * (g * c) := by ring
      _ ≤ 1 * (g * c) :=
          mul_le_mul_of_nonneg_right (ha1 k) (mul_nonneg (le_of_lt hg0) hc0)
      _ = g * c := one_mul _
  have hR : 1 - g * (1 - c) ≤ (1 - a q * g) * 1 + a q * g * c := by
    have hle : a q * g * (1 - c) ≤ g * (1 - c) := by
      calc a q * g * (1 - c) = a q * (g * (1 - c)) := by ring
        _ ≤ 1 * (g * (1 - c)) :=
              mul_le_mul_of_nonneg_right (ha1 q) (mul_nonneg (le_of_lt hg0) (by linarith))
        _ = g * (1 - c) := one_mul _
    nlinarith
  have hmain : g * c < 1 - g * (1 - c) := by nlinarith
  nlinarith [hL, hR, hmain]

end LedgeredAttention
