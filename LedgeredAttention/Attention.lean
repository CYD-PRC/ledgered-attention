import LedgeredAttention.Basic

/-!
# 注意力耦合的楔积（静态账本项）

线性化点积注意力 `A_ij = q_i k_j` 的非互易缺陷恰好是查询—键楔积：

  `defect (attn q k) = wedge q k = q₁k₂ − q₂k₁`。

推论：
* `q = k`（自注意力、读写同源）⇒ 互易；
* `k` 与 `q` 共线（`k = t·q`）⇒ 互易；
* 缺陷对逐项加法可加：`defect (A + B) = defect A + defect B`。
-/

namespace LedgeredAttention

/-- 注意力耦合的缺陷 = 查询与键的楔积。 -/
theorem defect_attn (q k : Vec2) : defect (attn q k) = wedge q k := by
  simp only [defect, attn, wedge]

/-- 注意力耦合互易 ⇔ 查询与键楔积为零。 -/
theorem attn_reciprocal_iff (q k : Vec2) : IsReciprocal (attn q k) ↔ wedge q k = 0 := by
  rw [← defect_eq_zero_iff, defect_attn]

/-- 查询 = 键（自耦合）时注意力耦合必互易。 -/
theorem attn_self_reciprocal (q : Vec2) : IsReciprocal (attn q q) := by
  rw [attn_reciprocal_iff]
  simp only [wedge]
  ring

/-- 键与查询共线（`k = t·q`）时注意力耦合必互易。 -/
theorem attn_reciprocal_of_key_smul (q : Vec2) (t : ℝ) :
    IsReciprocal (attn q (t * q.1, t * q.2)) := by
  rw [attn_reciprocal_iff]
  simp only [wedge]
  ring

/-- 缺陷对耦合的逐项加法可加。 -/
theorem defect_addC (A B : Coupling) : defect (addC A B) = defect A + defect B := by
  simp only [defect, addC]
  ring

end LedgeredAttention