import LedgeredAttention.Basic

/-!
# 开问题存档（Conjectures）

这里只定义陈述（`Prop`），**不声称已证**，也不引入任何公理声明或占位证明。
证明状态见 README 的蓝图表。
-/

namespace LedgeredAttention

/-- **账本写入容量界（开问题，物理 / 学习动力学输入）**。

设动态账本的净写入信息流为 `writeFlux`（写入减去擦除后的不可逆记录速率），
存在模型常数 `κ > 0`，使读—写楔积被写入流定价：

  `|wedge c b| ≤ κ · writeFlux`。

物理推论：`writeFlux → 0`（账本不允许写）时 `wedge c b → 0`，由标量楔积定律，
有效耦合的账本定向项消失——"没有写入，就没有定向状态更新"。

这是一个待从学习动力学 / 写入—擦除代价（Landauer 型）证明的陈述，不是纯代数恒等式。
本文件只有 `def … : Prop` 陈述，不引入公理声明或占位证明；库中任何 theorem 也不得把
`LedgerWriteCapBound` 当作前提使用（`scripts/verify.ps1` 会机械检查）。 -/
def LedgerWriteCapBound (b c : Vec2) (writeFlux κ : ℝ) : Prop :=
  0 < κ → 0 ≤ writeFlux →
    |wedge c b| ≤ κ * writeFlux

end LedgeredAttention