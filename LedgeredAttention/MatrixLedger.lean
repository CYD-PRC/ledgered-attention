import LedgeredAttention.Basic
import LedgeredAttention.Attention

/-!
# 两寄存器账本的楔积定律与 no-go（主定理 v2）

两寄存器线性账本：写矩阵 `B`（token→账本）、读矩阵 `C`（账本→token）、自映射 `D`，
消去账本自由度（Schur 补）后给有效耦合

  `T_ledger = C (I − D)⁻¹ B`。

在「读写互易」`C = Bᵀ` 的假设下，账本消去项的反对称部分被一个楔积型公式完全定价：

  `defect (ledgerBlock B Bᵀ D) = det(B) · (D12 − D21) / det(I − D)`。

也就是说：
* 账本自身也互易（`D12 = D21`）或写矩阵降秩（`det B = 0`）⇒ 账本不贡献任何定向性（no-go）；
* 即便读=写ᵀ，只要账本自身的更新有时间箭头（`D12 ≠ D21`，写一次/擦除不可逆），
  有效耦合就可以非互易，且强度由 `det B / det(I − D)` 定价。
-/

namespace LedgeredAttention

/-- 账本逆的右逆：`(I − D)(I − D)⁻¹ = I`（`det(I − D) ≠ 0`）。 -/
theorem oneMinus_mul_ledgerInv (D : Coupling) (hΔ : detI D ≠ 0) :
    mulC (oneMinus D) (ledgerInv D) = identC := by
  set Δ := detI D with hΔdef
  have hΔne : Δ ≠ 0 := by
    rw [hΔdef]
    exact hΔ
  ext <;> simp only [mulC, ledgerInv, oneMinus, identC, ← hΔdef]
  all_goals field_simp [hΔne]
  all_goals simp only [hΔdef, detI]
  all_goals ring

/-- **账本楔积律（读写互易版）**：`C = Bᵀ` 时，账本消去项的缺陷
只由账本自映射的时间反演破缺 `D12 − D21` 和写矩阵行列式 `det B` 定价。 -/
theorem ledgerBlock_defect_of_transpose (B D : Coupling) (hΔ : detI D ≠ 0) :
    defect (ledgerBlock B (transposeC B) D)
      = detC B * (D.m12 - D.m21) / detI D := by
  have hΔ' : (1 - D.m11) * (1 - D.m22) - D.m12 * D.m21 ≠ 0 := by
    simpa [detI] using hΔ
  simp only [defect, ledgerBlock, mulC, ledgerInv, transposeC, detC, detI]
  field_simp [hΔ']
  ring

/-- **全耦合的缺陷律**：静态注意力互易（`A12 = A21`）且读写互易（`C = Bᵀ`）时，
有效耦合的缺陷完全由账本自身的时间反演破缺定价。 -/
theorem effFull_defect_of_transpose (A B D : Coupling) (hA : IsReciprocal A)
    (hΔ : detI D ≠ 0) :
    defect (effFull A B (transposeC B) D)
      = detC B * (D.m12 - D.m21) / detI D := by
  have hA0 : defect A = 0 := by
    rw [defect_eq_zero_iff]
    exact hA
  simp only [effFull, defect_addC, ledgerBlock_defect_of_transpose B D hΔ, hA0]
  ring

/-- **对账账本 no-go**：静态注意力互易、读写互易（`C = Bᵀ`）、账本自映射对称
（`D12 = D21`）⇒ 有效耦合必互易。对称读写的账本不产生定向性。 -/
theorem effFull_reciprocal_of_symmetric_ledger (A B D : Coupling) (hA : IsReciprocal A)
    (hD : D.m12 = D.m21) (hΔ : detI D ≠ 0) :
    IsReciprocal (effFull A B (transposeC B) D) := by
  rw [← defect_eq_zero_iff, effFull_defect_of_transpose A B D hA hΔ, hD]
  ring

/-- 写矩阵降秩（`det B = 0`）时，即使账本自映射非互易，也不贡献定向性。 -/
theorem effFull_reciprocal_of_detC_zero (A B D : Coupling) (hA : IsReciprocal A)
    (hdet : detC B = 0) (hΔ : detI D ≠ 0) :
    IsReciprocal (effFull A B (transposeC B) D) := by
  rw [← defect_eq_zero_iff, effFull_defect_of_transpose A B D hA hΔ, hdet]
  ring

/-- 非互易的逆否命题：读写互易、注意力互易、`det(I−D) ≠ 0` 时，若有效耦合非互易，
则要么 `D` 非对称，要么写矩阵满秩——`D12 ≠ D21` 且 `det B ≠ 0`。 -/
theorem effFull_nonrecip_imp (A B D : Coupling) (hA : IsReciprocal A) (hΔ : detI D ≠ 0)
    (h : ¬ IsReciprocal (effFull A B (transposeC B) D)) :
    D.m12 ≠ D.m21 ∧ detC B ≠ 0 := by
  constructor
  · by_contra hD
    exact h (effFull_reciprocal_of_symmetric_ledger A B D hA hD hΔ)
  · by_contra hdet
    exact h (effFull_reciprocal_of_detC_zero A B D hA hdet hΔ)

/-! ## 数值见证：A = 0，B = I，C = Bᵀ = I，D = [[0,1],[0,0]]

`det(I−D) = 1`，`det B = 1`，`D12 − D21 = 1`，故账本消去项 = `(I−D)⁻¹ = [[1,1],[0,1]]`，
缺陷 = 1。 -/

/-- 见证写矩阵 `B = I`。 -/
def witnessB2 : Coupling := identC

/-- 见证账本自映射 `D = [[0,1],[0,0]]`（单向移位：非互易）。 -/
def witnessD2 : Coupling where
  m11 := 0
  m12 := 1
  m21 := 0
  m22 := 0

theorem witness2_detI : detI witnessD2 = 1 := by
  norm_num [detI, witnessD2]

theorem witness2_detB : detC witnessB2 = 1 := by
  norm_num [detC, witnessB2, identC]

theorem witness2_defect :
    defect (effFull zeroC witnessB2 (transposeC witnessB2) witnessD2) = 1 := by
  simp only [effFull, addC, defect, ledgerBlock, mulC, ledgerInv, transposeC, identC,
    zeroC, witnessB2, witnessD2, detI]
  norm_num

/-- 把见证显式代入两寄存器主定理。 -/
theorem witness2_via_law :
    defect (effFull zeroC witnessB2 (transposeC witnessB2) witnessD2)
      = detC witnessB2 * (witnessD2.m12 - witnessD2.m21) / detI witnessD2 :=
  effFull_defect_of_transpose zeroC witnessB2 witnessD2
    (by norm_num [zeroC, IsReciprocal]) (by norm_num [detI, witnessD2])

/-- 由两寄存器主定理 + 数值代入得到 1，与直接计算 `witness2_defect` 交叉一致。 -/
theorem witness2_from_law :
    defect (effFull zeroC witnessB2 (transposeC witnessB2) witnessD2) = 1 := by
  rw [witness2_via_law, witness2_detB, witness2_detI]
  norm_num [witnessD2]

end LedgeredAttention