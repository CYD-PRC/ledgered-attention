import LedgeredAttention.Basic
import LedgeredAttention.Attention
import LedgeredAttention.Ledger
import LedgeredAttention.MatrixLedger
import LedgeredAttention.NChannel
import LedgeredAttention.Expressivity
import LedgeredAttention.Conjectures

/-!
# 公理审计（`#print axioms`）

对库中**全部** `theorem` 逐条执行 `#print axioms`。期望每条只依赖 Lean/Mathlib 的
三条标准公理：`propext`、`Classical.choice`、`Quot.sound`。
若出现任何未完成证明标记或自定义公理声明，本审计会暴露它。

完整清单与审计输出的机械集合比对由 `scripts/verify.ps1` 完成：
它从源码里抽取所有 `theorem` 名，与这里 `#print axioms` 的输出逐一核对，缺一条即失败。
-/

#print axioms LedgeredAttention.defect_eq_zero_iff
#print axioms LedgeredAttention.defect_attn
#print axioms LedgeredAttention.attn_reciprocal_iff
#print axioms LedgeredAttention.attn_self_reciprocal
#print axioms LedgeredAttention.attn_reciprocal_of_key_smul
#print axioms LedgeredAttention.defect_addC
#print axioms LedgeredAttention.ledgerScalar_defect
#print axioms LedgeredAttention.wedge_law_ledgered_attention
#print axioms LedgeredAttention.effScalar_reciprocal_of_wedge_zero
#print axioms LedgeredAttention.effScalar_nonrecip_imp
#print axioms LedgeredAttention.ledgerScalar_no_wedge_of_reciprocal
#print axioms LedgeredAttention.ledgerFixedPoint
#print axioms LedgeredAttention.witness_qk_wedge
#print axioms LedgeredAttention.witness_cb_wedge
#print axioms LedgeredAttention.witness_defect
#print axioms LedgeredAttention.witness_via_law
#print axioms LedgeredAttention.witness_from_law
#print axioms LedgeredAttention.oneMinus_mul_ledgerInv
#print axioms LedgeredAttention.ledgerBlock_defect_of_transpose
#print axioms LedgeredAttention.effFull_defect_of_transpose
#print axioms LedgeredAttention.effFull_reciprocal_of_symmetric_ledger
#print axioms LedgeredAttention.effFull_reciprocal_of_detC_zero
#print axioms LedgeredAttention.effFull_nonrecip_imp
#print axioms LedgeredAttention.witness2_detI
#print axioms LedgeredAttention.witness2_detB
#print axioms LedgeredAttention.witness2_defect
#print axioms LedgeredAttention.witness2_via_law
#print axioms LedgeredAttention.witness2_from_law
#print axioms LedgeredAttention.skewDefect_symm_plus
#print axioms LedgeredAttention.ledger_inv_diff
#print axioms LedgeredAttention.skewDefect_with_inverse
#print axioms LedgeredAttention.symm_of_symmetric_ledger_matrix
#print axioms LedgeredAttention.outer_sandwich_eq
#print axioms LedgeredAttention.outer_transpose_mul_outer_symm
#print axioms LedgeredAttention.symm_effFull_of_outer_B
#print axioms LedgeredAttention.sandwich_skew2
#print axioms LedgeredAttention.linear_toggle_impossible
#print axioms LedgeredAttention.linear_toggle_no_encoding
#print axioms LedgeredAttention.onehot_nonneg_write_preserves_argmax
#print axioms LedgeredAttention.onehot_nonneg_flip_impossible
#print axioms LedgeredAttention.onehot_shared_scalar_no_sum_no_flip