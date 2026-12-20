import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# Ledgered Attention — 基本对象（线性化双账本骨架）

把一层「双账本注意力」线性化为 2×2 的通道耦合 `Coupling`：

* 静态账本（上下文）给出**注意力耦合** `attn q k`，矩阵元 `A_ij = q_i k_j`；
* 动态账本（单寄存器标量账本）写向量 `b`、读向量 `c`、自衰减 `d`，消去账本自由度后
  给出 `ledgerScalar b c d`，矩阵元 `c_i b_j / (1 − d)`；
* 两寄存器账本用 2×2 的 `B`（写）、`C`（读）、`D`（自映射），消去给出
  `ledgerBlock B C D = C (I − D)⁻¹ B`（Schur 补）；
* `defect T = T12 − T21` 度量有效耦合的非互易（定向）程度；
  `wedge u v = u₁v₂ − u₂v₁` 是二维楔积（有向面积）。

全部定义在 `ℝ` 上，便于 `ring` / `field_simp` / `norm_num` 做符号推导。
-/

namespace LedgeredAttention

/-- 二维通道向量：query / key / write / read 都住在这里。 -/
abbrev Vec2 := ℝ × ℝ

/-- 二维楔积 `u₁v₂ − u₂v₁`：有向面积，也是 2×2 反对称部分的唯一独立分量。 -/
def wedge (u v : Vec2) : ℝ := u.1 * v.2 - u.2 * v.1

/-- 标准内积。 -/
def dot (u v : Vec2) : ℝ := u.1 * v.1 + u.2 * v.2

/-- 2×2 有效耦合矩阵：`y_i = Σ_j T_ij x_j`。 -/
@[ext]
structure Coupling where
  m11 : ℝ
  m12 : ℝ
  m21 : ℝ
  m22 : ℝ

/-- 非互易缺陷：反对称部分 `T12 − T21`。 -/
def defect (T : Coupling) : ℝ := T.m12 - T.m21

/-- 互易（对称）耦合：`T12 = T21`。 -/
def IsReciprocal (T : Coupling) : Prop := T.m12 = T.m21

/-- `defect T = 0` 与互易等价。 -/
theorem defect_eq_zero_iff (T : Coupling) : defect T = 0 ↔ IsReciprocal T := by
  unfold defect IsReciprocal
  exact sub_eq_zero

/-- 逐项加法。 -/
def addC (A B : Coupling) : Coupling where
  m11 := A.m11 + B.m11
  m12 := A.m12 + B.m12
  m21 := A.m21 + B.m21
  m22 := A.m22 + B.m22

/-- 转置。 -/
def transposeC (T : Coupling) : Coupling where
  m11 := T.m11
  m12 := T.m21
  m21 := T.m12
  m22 := T.m22

/-- 2×2 矩阵乘法。 -/
def mulC (A B : Coupling) : Coupling where
  m11 := A.m11 * B.m11 + A.m12 * B.m21
  m12 := A.m11 * B.m12 + A.m12 * B.m22
  m21 := A.m21 * B.m11 + A.m22 * B.m21
  m22 := A.m21 * B.m12 + A.m22 * B.m22

/-- 单位矩阵。 -/
def identC : Coupling where
  m11 := 1
  m12 := 0
  m21 := 0
  m22 := 1

/-- 零矩阵。 -/
def zeroC : Coupling where
  m11 := 0
  m12 := 0
  m21 := 0
  m22 := 0

/-- 矩阵行列式。 -/
def detC (T : Coupling) : ℝ := T.m11 * T.m22 - T.m12 * T.m21

/-- `det(I − D)` 的展开式：`(1 − D11)(1 − D22) − D12 D21`。 -/
def detI (D : Coupling) : ℝ := (1 - D.m11) * (1 - D.m22) - D.m12 * D.m21

/-- 静态账本的注意力耦合：`A_ij = q_i k_j`（线性化、单头的点积注意力）。 -/
def attn (q k : Vec2) : Coupling where
  m11 := q.1 * k.1
  m12 := q.1 * k.2
  m21 := q.2 * k.1
  m22 := q.2 * k.2

/-- 标量（单寄存器）动态账本的耦合：写向量 `b`（token→账本），读向量 `c`（账本→token），
账本自衰减 `d`。账本通道的稳态条件 `s = d·s + ⟨b, x⟩` 给出 `s = ⟨b, x⟩/(1−d)`，
代回输出即得外积 `c bᵀ / (1 − d)`。 -/
noncomputable def ledgerScalar (b c : Vec2) (d : ℝ) : Coupling where
  m11 := c.1 * b.1 / (1 - d)
  m12 := c.1 * b.2 / (1 - d)
  m21 := c.2 * b.1 / (1 - d)
  m22 := c.2 * b.2 / (1 - d)

/-- 静态注意力 + 标量动态账本的有效耦合 `T = A + c bᵀ/(1−d)`。 -/
noncomputable def effScalar (q k b c : Vec2) (d : ℝ) : Coupling :=
  addC (attn q k) (ledgerScalar b c d)

/-- 账本一步写更新：`s_t = d·s_{t−1} + ⟨b, x_t⟩`。 -/
def ledgerStep (d : ℝ) (b x : Vec2) (s : ℝ) : ℝ := d * s + dot b x

/-- `I − D`（2×2 账本自映射的互补矩阵）。 -/
def oneMinus (D : Coupling) : Coupling where
  m11 := 1 - D.m11
  m12 := -D.m12
  m21 := -D.m21
  m22 := 1 - D.m22

/-- `(I − D)⁻¹` 的显式 2×2 公式（在 `detI D ≠ 0` 时是真正的逆）。 -/
noncomputable def ledgerInv (D : Coupling) : Coupling where
  m11 := (1 - D.m22) / detI D
  m12 := D.m12 / detI D
  m21 := D.m21 / detI D
  m22 := (1 - D.m11) / detI D

/-- 两寄存器线性账本的 Schur 消去：`T_ledger = C (I − D)⁻¹ B`。 -/
noncomputable def ledgerBlock (B C D : Coupling) : Coupling :=
  mulC (mulC C (ledgerInv D)) B

/-- 全耦合：静态注意力 `A` + 两寄存器账本消去项。 -/
noncomputable def effFull (A B C D : Coupling) : Coupling :=
  addC A (ledgerBlock B C D)

end LedgeredAttention