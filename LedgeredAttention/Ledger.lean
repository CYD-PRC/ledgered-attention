import LedgeredAttention.Basic
import LedgeredAttention.Attention
import Mathlib.Tactic.Linarith

/-!
# 标量账本的楔积定律（主定理 v1）

单寄存器动态账本（写 `b`、读 `c`、自衰减 `d`）消去后给外积 `c bᵀ/(1−d)`（显式前提 `1 − d ≠ 0`），

  `defect (effScalar q k b c d) = wedge q k + wedge c b / (1 − d)`。

三个直接推论：
* 读写互易（`c = b`）⇒ 账本对定向性零贡献（`ledgerScalar_no_wedge_of_reciprocal`）；
* 静态与动态两端的楔积都为零 ⇒ 有效耦合互易（no-go）；
* 有效耦合非互易 ⇒ 静态楔积 `q∧k` 或读写楔积 `c∧b` 至少一个非零。
-/

namespace LedgeredAttention

/-- 标量账本耦合的缺陷 = 读—写楔积 / (1 − d)。
显式要求 `1 − d ≠ 0`：`d = 1` 时账本单位根、稳态不存在（避免 Lean 里 `x / 0 = 0` 的空洞真）。 -/
theorem ledgerScalar_defect (b c : Vec2) (d : ℝ) (_hd : 1 - d ≠ 0) :
    defect (ledgerScalar b c d) = wedge c b / (1 - d) := by
  simp only [defect, ledgerScalar, wedge]
  ring

/-- **楔积定律（标量账本版）**：
`defect (A + c bᵀ/(1−d)) = wedge q k + wedge c b / (1−d)`，前提 `1 − d ≠ 0`。 -/
theorem wedge_law_ledgered_attention (q k b c : Vec2) (d : ℝ) (hd : 1 - d ≠ 0) :
    defect (effScalar q k b c d) = wedge q k + wedge c b / (1 - d) := by
  simp only [effScalar, defect_addC, defect_attn]
  rw [ledgerScalar_defect b c d hd]

/-- 两端楔积都为零 ⇒ 有效耦合互易（no-go）；前提 `1 − d ≠ 0`。 -/
theorem effScalar_reciprocal_of_wedge_zero (q k b c : Vec2) (d : ℝ) (hd : 1 - d ≠ 0)
    (hqk : wedge q k = 0) (hcb : wedge c b = 0) :
    IsReciprocal (effScalar q k b c d) := by
  rw [← defect_eq_zero_iff, wedge_law_ledgered_attention q k b c d hd, hqk, hcb]
  ring

/-- 有效耦合非互易 ⇒ 静态楔积或读写楔积至少一个非零；前提 `1 − d ≠ 0`。 -/
theorem effScalar_nonrecip_imp (q k b c : Vec2) (d : ℝ) (hd : 1 - d ≠ 0)
    (h : ¬ IsReciprocal (effScalar q k b c d)) :
    wedge q k ≠ 0 ∨ wedge c b ≠ 0 := by
  by_contra hcon
  apply h
  rw [← defect_eq_zero_iff, wedge_law_ledgered_attention q k b c d hd]
  have h1 : wedge q k = 0 := by
    by_contra h1
    exact hcon (Or.inl h1)
  have h2 : wedge c b = 0 := by
    by_contra h2
    exact hcon (Or.inr h2)
  rw [h1, h2]
  ring

/-- 读写互易（`c = b`）的账本对定向性零贡献；前提 `1 − d ≠ 0`。 -/
theorem ledgerScalar_no_wedge_of_reciprocal (b : Vec2) (d : ℝ) (hd : 1 - d ≠ 0) :
    defect (ledgerScalar b b d) = 0 := by
  rw [ledgerScalar_defect b b d hd]
  have hw : wedge b b = 0 := by
    simp only [wedge]
    ring
  rw [hw]
  ring

/-- 账本稳态：若 `s = d·s + ⟨b, x⟩` 且 `1 − d ≠ 0`，则 `s = ⟨b, x⟩/(1 − d)`。 -/
theorem ledgerFixedPoint (d : ℝ) (b x : Vec2) (s : ℝ) (hd : 1 - d ≠ 0)
    (hs : s = ledgerStep d b x s) : s = dot b x / (1 - d) := by
  have hmul : s * (1 - d) = dot b x := by
    simp only [ledgerStep] at hs
    nlinarith [hs]
  rw [eq_div_iff hd]
  exact hmul

/-! ## 数值见证：q = (1,0), k = (0,1), b = (0,1), c = (2,0), d = 1/2

期望：`wedge q k = 1`，`wedge c b = 2`，`wedge c b/(1−d) = 4`，总缺陷 `= 5`。 -/

/-- 见证查询向量 `q = (1, 0)`。 -/
def witnessQ : Vec2 := (1, 0)
/-- 见证键向量 `k = (0, 1)`。 -/
def witnessK : Vec2 := (0, 1)
/-- 见证写向量 `b = (0, 1)`。 -/
def witnessB : Vec2 := (0, 1)
/-- 见证读向量 `c = (2, 0)`。 -/
def witnessC : Vec2 := (2, 0)
/-- 见证账本自衰减 `d = 1/2`。 -/
noncomputable def witnessD : ℝ := 1 / 2

theorem witness_qk_wedge : wedge witnessQ witnessK = 1 := by
  norm_num [wedge, witnessQ, witnessK]

theorem witness_cb_wedge : wedge witnessC witnessB = 2 := by
  norm_num [wedge, witnessC, witnessB]

theorem witness_defect :
    defect (effScalar witnessQ witnessK witnessB witnessC witnessD) = 5 := by
  simp only [effScalar, addC, defect, attn, ledgerScalar,
    witnessQ, witnessK, witnessB, witnessC, witnessD]
  norm_num

/-- 把见证显式代入主定理（不化简，只验证前提/陈述形态；`1 − witnessD ≠ 0` 显式给出）。 -/
theorem witness_via_law :
    defect (effScalar witnessQ witnessK witnessB witnessC witnessD)
      = wedge witnessQ witnessK + wedge witnessC witnessB / (1 - witnessD) :=
  wedge_law_ledgered_attention witnessQ witnessK witnessB witnessC witnessD
    (by norm_num [witnessD])

/-- 由主定理 + 楔积数值得到 5，与直接计算 `witness_defect` 交叉一致。 -/
theorem witness_from_law :
    defect (effScalar witnessQ witnessK witnessB witnessC witnessD) = 5 := by
  rw [witness_via_law, witness_qk_wedge, witness_cb_wedge]
  norm_num [witnessD]

end LedgeredAttention