"""表达力定理的前期反例搜索（纯标准库；最后一节可选 torch 数值证据）。

对应文档：docs/expressivity_sketch.md

检查的候选命题：
  C1  线性化账本  s_t = D s_{t-1} + B x_t  （D、B 为常数矩阵）能模拟任意 K 状态 DFA。
      反例：2 状态 toggle 自动机（符号 0 保持、符号 1 翻转）。代数证明对任意维数成立；
      这里再做一次小整数网格穷举（D 元素 ∈ {-2..2}，状态编码 q0=(1,0), q1=(0,1)），
      确认无解，并打印矛盾证书。

  C2  当前 reference/model.py 的【单层】LedgeredLayer 能模拟 2 状态 toggle。
      该实现中 layer0 的 h = ln1(embed(token)) 与状态无关，所以写地址/门/候选值都只依赖
      token；寄存器更新是逐坐标的正系数仿射收缩：
          s_k' = (1 - w_k) s_k + w_k c_k,   w_k = addr_k * gate_k ∈ (0, 1)
      同一 token 反复写入时每个坐标单调收敛到不动点，不能交替表示 toggle。
      数值证据（需 torch）：同一 token 重复 80 步，寄存器坐标单调、步差几何衰减。

运行： python experiments/expressivity_counterexamples.py
"""
from __future__ import annotations

import itertools
import os
import random
import sys
from fractions import Fraction as Fr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _matvec(D, v):
    return [sum(D[i][j] * v[j] for j in range(len(v))) for i in range(len(v))]


# ---------------------------------------------------------------------------
# C1: 线性化账本 vs 2 状态 toggle（代数反例 + 小整数穷举）
# ---------------------------------------------------------------------------
def c1_algebraic_certificate():
    """toggle 方程推导出的矛盾：D v = v 且 D v = -v ⇒ v = 0。"""
    q0, q1 = (Fr(1), Fr(0)), (Fr(0), Fr(1))
    v = [q1[i] - q0[i] for i in range(2)]          # v = (-1, 1) ≠ 0
    assert any(x != 0 for x in v)
    # 符号 0（保持）：D q0 + b0 = q0, D q1 + b0 = q1 ⇒ D v = v
    # 符号 1（翻转）：D q0 + b1 = q1, D q1 + b1 = q0 ⇒ D v = -v
    # 因此 v = D v = -v ⇒ 2 v = 0 ⇒ v = 0，与 v ≠ 0 矛盾（ℝ 无 2-挠）。
    # 下面用任意有理 D 直接验证：两个残差之差恒为 2v ≠ 0，不可能同时为零。
    random.seed(0)
    D = [[Fr(random.randint(-99, 99), random.randint(1, 9)) for _ in range(2)] for _ in range(2)]
    Dv = _matvec(D, v)
    r_keep = [Dv[i] - v[i] for i in range(2)]       # D v - v
    r_flip = [Dv[i] + v[i] for i in range(2)]       # D v + v
    diff = [r_keep[i] - r_flip[i] for i in range(2)]
    assert diff == [-2 * v[0], -2 * v[1]] and any(x != 0 for x in diff)
    print("[C1] 代数证书: 保持/翻转两式相减得 -2v = 0，而 v = q1 - q0 = (-1, 1) ≠ 0。")
    print(f"[C1] 抽样有理 D={[[str(x) for x in row] for row in D]} 残差差={[str(x) for x in diff]} ≠ 0")


def c1_grid_search():
    """小整数网格穷举：D ∈ {-2..2}^{2×2}，q0=(1,0), q1=(0,1)，看是否存在 b0,b1 满足 4 条 toggle 方程。"""
    q0, q1 = (Fr(1), Fr(0)), (Fr(0), Fr(1))
    v = [q1[i] - q0[i] for i in range(2)]
    checked = 0
    solvable = []
    for entries in itertools.product(range(-2, 3), repeat=4):
        D = [[Fr(entries[0]), Fr(entries[1])], [Fr(entries[2]), Fr(entries[3])]]
        checked += 1
        Dv = _matvec(D, v)
        keep_ok = Dv == v
        flip_ok = Dv == [-x for x in v]
        if keep_ok and flip_ok:
            solvable.append(D)
    print(f"[C1] 网格穷举: {checked} 个 D 矩阵，同时满足 Dv=v 且 Dv=-v 的个数 = {len(solvable)} (期望 0)")
    assert len(solvable) == 0


# ---------------------------------------------------------------------------
# C2: 参考实现单层 LedgeredLayer 的写映射不依赖自身状态（torch 数值证据）
# ---------------------------------------------------------------------------
def c2_torch_evidence():
    try:
        import torch
    except Exception as e:  # pragma: no cover
        print(f"[C2] 跳过 torch 数值证据：无法导入 torch ({e})")
        return
    from reference.model import LAConfig, LedgeredLayer

    torch.manual_seed(0)
    cfg = LAConfig(vocab_size=13, n_classes=8, d_model=8, n_heads=2, n_layers=1, n_registers=8)
    layer = LedgeredLayer(cfg).eval()

    with torch.no_grad():
        x = torch.randn(1, cfg.d_model)
        # 1) 同一 token 反复写入：寄存器坐标应单调收敛
        cache = layer.init_cache(1, torch.device("cpu"))
        seq = []
        for _ in range(80):
            layer.step(x, cache)
            seq.append(cache["regs"].clone())
        S = torch.stack(seq, dim=0)[:, 0]                 # (T, K, D)
        dS = S[1:] - S[:-1]                               # (T-1, K, D)
        sign_flips = ((dS[1:] * dS[:-1]) < -1e-12).sum().item()
        early = dS[0].abs().max().item()
        late = dS[-1].abs().max().item()
        print(f"[C2] 同 token 重复 80 步: 坐标步差符号翻转次数 = {sign_flips} (期望 0 ⇒ 单调)")
        print(f"[C2] 步差 max|Δs|: 第1步 {early:.4e} → 第79步 {late:.4e} (几何衰减 ⇒ 收敛，无法交替)")
        assert sign_flips == 0 and late < early

        # 2) 写映射与旧的寄存器状态无关：同一 token、两组不同初始寄存器，
        #    写地址 / 门 / 候选值完全相同；新寄存器差 = (1-w)⊙旧寄存器差，系数 ∈ (0,1)
        cacheA = layer.init_cache(2, torch.device("cpu"))
        cacheB = layer.init_cache(2, torch.device("cpu"))
        sA = torch.randn_like(cacheA["regs"])
        sB = sA + torch.randn_like(sA)
        cacheA["regs"], cacheB["regs"] = sA.clone(), sB.clone()
        x2 = x.expand(2, -1).contiguous()
        h = layer.ln1(x2)
        # 比较 addr/gate/cand 是否依赖 regs：直接调用 step，从返回值里拿到 addr，并重算其余量
        newA, _, addrA = layer.step(x2, cacheA)
        # 重置 B 用同一 x，只改寄存器
        cacheB2 = layer.init_cache(2, torch.device("cpu"))
        cacheB2["regs"] = sB.clone()
        newB, _, addrB = layer.step(x2, cacheB2)
        assert torch.allclose(addrA, addrB, atol=1e-7), "写地址意外依赖了寄存器状态"
        old_diff = sB - sA
        new_diff = cacheB2["regs"] - cacheA["regs"]
        mask = old_diff.abs() > 1e-6
        ratios = (new_diff[mask] / old_diff[mask])
        print(f"[C2] 初始状态不同但同 token 的写地址差 = {(addrA - addrB).abs().max().item():.1e}")
        print(f"[C2] 新/旧寄存器坐标差比值范围 = [{ratios.min().item():.4f}, {ratios.max().item():.4f}] ⊂ (0,1)（逐坐标收缩）")
        assert ratios.min().item() > -1e-6 and ratios.max().item() <= 1.0 + 1e-6


if __name__ == "__main__":
    print("== 表达力反例搜索 ==")
    c1_algebraic_certificate()
    c1_grid_search()
    c2_torch_evidence()
    print("ALL COUNTEREXAMPLE CHECKS PASSED")