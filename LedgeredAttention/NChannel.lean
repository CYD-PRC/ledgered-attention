import LedgeredAttention.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Defs
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NoncommRing
import Mathlib.Tactic.Abel

/-!
# n 通道推广：矩阵楔积定律

把 2×2 的 `Coupling` 提升为 `Matrix (Fin n) (Fin n) ℝ` 的四个块
`A`（静态注意力）、`B`（写）、`C`（读）、`D`（账本自映射），`M = (I − D)⁻¹`，
读写互易取 `C = Bᵀ`，有效耦合

  `T = A + Bᵀ M B`。

主结果（不依赖任何 2×2 技巧）：
* `skewDefect_symm_plus`：`A = Aᵀ` ⇒ `(A + Bᵀ M B) − (A + Bᵀ M B)ᵀ = Bᵀ (M − Mᵀ) B`；
* `ledger_inv_diff`：若 `(I−D) M = 1` 且 `M (I−D) = 1`，则 `M − Mᵀ = M (D − Dᵀ) Mᵀ`；
* `skewDefect_with_inverse`：合并得 `skewDefect T = Bᵀ M (D − Dᵀ) Mᵀ B`
  ——任意维数下，定向性只由账本自映射的时间反演破缺 `D − Dᵀ` 定价（对任意 `B`）；
* `symm_of_symmetric_ledger_matrix`（no-go 1）：`D = Dᵀ` ⇒ `T` 对称；
* `outer_sandwich_eq` / `outer_transpose_mul_outer_symm` / `symm_effFull_of_outer_B`
  （no-go 2）：写矩阵秩 ≤ 1（`B = u vᵀ`）⇒ 对任意 `M`（即使 `D` 非对称、甚至 `M`
  不可逆）`Bᵀ M B` 对称；
* `sandwich_skew2`：2×2 特有恒等式 `(Xᵀ (skew2 s) X) i j = det2 X * skew2 s i j`
  （矩阵形式 `Xᵀ N X = det(X) • N`，`N` 反对称）——2×2 主定理
  `det(B)(D12−D21)/det(I−D)` 从一般公式退化下来的最后一步。
-/

namespace LedgeredAttention

open Matrix

/-- n 通道非互易缺陷：反对称部分 `T − Tᵀ`。 -/
def skewDefect {n : ℕ} (T : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  T - Tᵀ

/-- 外积矩阵 `u vᵀ`。 -/
def outer {n : ℕ} (u v : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => u i * v j

/-- 2×2 反对称矩阵 `[[0, s], [-s, 0]]`。 -/
def skew2 (s : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of ![![0, s], ![-s, 0]]

/-- 2×2 行列式。 -/
def det2 (X : Matrix (Fin 2) (Fin 2) ℝ) : ℝ := X 0 0 * X 1 1 - X 0 1 * X 1 0

/-- 第一步：静态块对称时，`T − Tᵀ` 只剩下 `Bᵀ (M − Mᵀ) B`。 -/
theorem skewDefect_symm_plus {n : ℕ} (A B M : Matrix (Fin n) (Fin n) ℝ) (hA : A = Aᵀ) :
    skewDefect (A + Bᵀ * M * B) = Bᵀ * (M - Mᵀ) * B := by
  unfold skewDefect
  rw [transpose_add, ← hA]
  simp only [transpose_mul, transpose_transpose]
  noncomm_ring

/-- 第二步：若 `M` 是 `I − D` 的双边逆，则 `M − Mᵀ = M (D − Dᵀ) Mᵀ`。
（证明只用右逆 `M (I−D) = 1`；环上右逆自动双边，转置给出左逆方向。） -/
theorem ledger_inv_diff {n : ℕ} (D M : Matrix (Fin n) (Fin n) ℝ)
    (_hL : (1 - D) * M = 1) (hR : M * (1 - D) = 1) :
    M - Mᵀ = M * (D - Dᵀ) * Mᵀ := by
  have ht1 : (1 : Matrix (Fin n) (Fin n) ℝ)ᵀ = 1 := by
    ext i j; simp [Matrix.transpose_apply, Matrix.one_apply, eq_comm]
  have h1 : (1 - Dᵀ) * Mᵀ = 1 := by
    have h := congrArg transpose hR
    simpa only [Matrix.transpose_mul, transpose_sub, transpose_transpose, ht1] using h
  have h2 : M * (1 - Dᵀ) * Mᵀ = M := by
    rw [Matrix.mul_assoc, h1, Matrix.mul_one]
  have h3 : M * (1 - D) * Mᵀ = Mᵀ := by
    rw [hR, Matrix.one_mul]
  have hsub : (1 : Matrix (Fin n) (Fin n) ℝ) - Dᵀ - (1 - D) = D - Dᵀ := by abel
  calc
    M - Mᵀ = M * 1 - 1 * Mᵀ := by rw [Matrix.mul_one, Matrix.one_mul]
    _ = M * ((1 - Dᵀ) * Mᵀ) - (M * (1 - D)) * Mᵀ := by rw [h1, hR]
    _ = M * (1 - Dᵀ) * Mᵀ - M * (1 - D) * Mᵀ := by simp only [Matrix.mul_assoc]
    _ = M * (D - Dᵀ) * Mᵀ := by
          rw [← hsub]
          exact (Eq.trans
            (congrArg (fun X => X * Mᵀ) (mul_sub M (1 - Dᵀ) (1 - D)))
            (sub_mul (M * (1 - Dᵀ)) (M * (1 - D)) Mᵀ)).symm

/-- 主定理（n 通道楔积定律）：对任意 `n`、任意写矩阵 `B`，
`T = A + Bᵀ M B` 的非互易缺陷等于 `Bᵀ M (D − Dᵀ) Mᵀ B`。
时间反演破缺只能从账本自映射 `D` 的反对称部分进入。 -/
theorem skewDefect_with_inverse {n : ℕ} (A B D M : Matrix (Fin n) (Fin n) ℝ)
    (hA : A = Aᵀ) (hL : (1 - D) * M = 1) (hR : M * (1 - D) = 1) :
    skewDefect (A + Bᵀ * M * B) = Bᵀ * M * (D - Dᵀ) * Mᵀ * B := by
  rw [skewDefect_symm_plus A B M hA, ledger_inv_diff D M hL hR]
  simp only [Matrix.mul_assoc]

/-- no-go 1（n 通道）：账本自映射对称 `D = Dᵀ` ⇒ 有效耦合对称，与 `B` 无关。 -/
theorem symm_of_symmetric_ledger_matrix {n : ℕ} (A B D M : Matrix (Fin n) (Fin n) ℝ)
    (hA : A = Aᵀ) (hL : (1 - D) * M = 1) (hR : M * (1 - D) = 1) (hD : D = Dᵀ) :
    A + Bᵀ * M * B = (A + Bᵀ * M * B)ᵀ := by
  have h0 : skewDefect (A + Bᵀ * M * B) = 0 := by
    rw [skewDefect_with_inverse A B D M hA hL hR, sub_eq_zero.mpr hD]
    simp
  exact sub_eq_zero.mp h0

/-- 秩一写矩阵的夹心公式（逐元素）：`(outer u v)ᵀ M (outer u v)` 的第 `(i,j)` 项
是标量 `∑ k, ∑ l, u k * M k l * u l` 乘以 `v i * v j`。 -/
theorem outer_sandwich_eq {n : ℕ} (u v : Fin n → ℝ) (M : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    ((outer u v)ᵀ * M * (outer u v)) i j
      = (∑ k, ∑ l, u k * M k l * u l) * v i * v j := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, outer, Matrix.of_apply]
  calc
    ∑ k, (∑ l, u l * v i * M l k) * (u k * v j)
        = ∑ k, (∑ l, (u l * M l k * u k) * (v i * v j)) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro l _
          ring
    _ = (∑ k, ∑ l, u l * M l k * u k) * (v i * v j) := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.sum_mul]
    _ = (∑ k, ∑ l, u k * M k l * u l) * (v i * v j) := by
          rw [Finset.sum_comm]
    _ = (∑ k, ∑ l, u k * M k l * u l) * v i * v j := by ring

/-- no-go 2 的核心：秩一写矩阵 `B = u vᵀ` 时 `Bᵀ M B` 对任意 `M`（不要求可逆）对称。 -/
theorem outer_transpose_mul_outer_symm {n : ℕ} (u v : Fin n → ℝ)
    (M : Matrix (Fin n) (Fin n) ℝ) :
    (outer u v)ᵀ * M * (outer u v) = ((outer u v)ᵀ * M * (outer u v))ᵀ := by
  ext i j
  rw [Matrix.transpose_apply, outer_sandwich_eq u v M i j, outer_sandwich_eq u v M j i]
  ring

/-- no-go 2（n 通道）：写矩阵秩 ≤ 1（`B = u vᵀ`）时，即使 `D` 非对称、`M` 只是任意矩阵，
`A + Bᵀ M B`（`A = Aᵀ`）仍对称。2×2 下“`det B = 0`”就是这里的秩一情形。 -/
theorem symm_effFull_of_outer_B {n : ℕ} (A M : Matrix (Fin n) (Fin n) ℝ) (u v : Fin n → ℝ)
    (hA : A = Aᵀ) :
    A + (outer u v)ᵀ * M * (outer u v)
      = (A + (outer u v)ᵀ * M * (outer u v))ᵀ := by
  have hX := outer_transpose_mul_outer_symm u v M
  rw [Matrix.transpose_add]
  exact congrArg₂ (fun P Q : Matrix (Fin n) (Fin n) ℝ => P + Q) hA hX

/-- 2×2 特化：反对称矩阵的夹心恒等式 `(Xᵀ (skew2 s) X) i j = det2 X * skew2 s i j`。 -/
theorem sandwich_skew2 (X : Matrix (Fin 2) (Fin 2) ℝ) (s : ℝ) (i j : Fin 2) :
    (Xᵀ * skew2 s * X) i j = det2 X * skew2 s i j := by
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Matrix.transpose_apply, skew2, det2, Fin.sum_univ_two] <;> ring

end LedgeredAttention