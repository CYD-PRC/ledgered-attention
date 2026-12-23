"""Ledgered Attention — 纯标准库数值核对（不需要 torch / numpy）。

用 `fractions.Fraction` 做精确有理数运算，对 Lean 工程里的两条楔积定律与 no-go 做随机核对：

  1. 标量账本：defect(A + c bᵀ/(1−d)) = wedge(q,k) + wedge(c,b)/(1−d)
  2. 两寄存器账本（读写互易 C = Bᵀ）：
         defect(C (I−D)⁻¹ B) = det(B) · (D12 − D21) / det(I−D)
     且 D 对称时缺陷为 0（no-go）
  3. 稳态方程 s = d·s + ⟨b,x⟩ 的解 s = ⟨b,x⟩/(1−d)

运行： python reference/numeric_check.py
"""
from __future__ import annotations

import random
from fractions import Fraction

F = Fraction


# ---------------- 2×2 有理矩阵工具 ----------------
def mat(rows):
    return [[F(rows[i][j]) for j in range(2)] for i in range(2)]


def eye():
    return [[F(1), F(0)], [F(0), F(1)]]


def zero():
    return [[F(0), F(0)], [F(0), F(0)]]


def add(A, B):
    return [[A[i][j] + B[i][j] for j in range(2)] for i in range(2)]


def sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(2)] for i in range(2)]


def mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


def tr(A):
    return [[A[j][i] for j in range(2)] for i in range(2)]


def det(A):
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def inv2(A):
    d = det(A)
    if d == 0:
        raise ZeroDivisionError("singular matrix")
    return [[A[1][1] / d, -A[0][1] / d], [-A[1][0] / d, A[0][0] / d]]


def defect(T):
    return T[0][1] - T[1][0]


def wedge(u, v):
    return u[0] * v[1] - u[1] * v[0]


def rand_mat(rng, lo=-3, hi=3):
    return [[F(rng.randint(lo, hi)) for _ in range(2)] for _ in range(2)]


def rand_vec(rng, lo=-3, hi=3):
    return (F(rng.randint(lo, hi)), F(rng.randint(lo, hi)))


def check(name, got, want):
    assert got == want, f"{name}: got {got}, want {want}"
    print(f"  [PASS] {name}: {got} == {want}")


def main():
    rng = random.Random(20261219)

    # --- 0. 见证：q=(1,0), k=(0,1), b=(0,1), c=(2,0), d=1/2 ---
    print("== 0. 标量账本数值见证 ==")
    q, k, b, c, d = (F(1), F(0)), (F(0), F(1)), (F(0), F(1)), (F(2), F(0)), F(1, 2)
    A = [[q[i] * k[j] for j in range(2)] for i in range(2)]
    L = [[c[i] * b[j] / (1 - d) for j in range(2)] for i in range(2)]
    T = add(A, L)
    check("defect(effScalar) ", defect(T), F(5))
    check("wedge(q,k) + wedge(c,b)/(1-d)", wedge(q, k) + wedge(c, b) / (1 - d), F(5))

    # --- 1. 标量楔积定律：随机有理数核对 ---
    print("== 1. 标量楔积定律（random, 500 draws）==")
    tested = 0
    skipped = 0
    for _ in range(500):
        q, k, b, c = rand_vec(rng), rand_vec(rng), rand_vec(rng), rand_vec(rng)
        d = F(rng.randint(-5, 4), rng.randint(1, 5))
        if d == 1:
            skipped += 1
            continue
        A = [[q[i] * k[j] for j in range(2)] for i in range(2)]
        L = [[c[i] * b[j] / (1 - d) for j in range(2)] for i in range(2)]
        T = add(A, L)
        assert defect(T) == wedge(q, k) + wedge(c, b) / (1 - d)
        tested += 1
    print(f"  [PASS] {tested}/{tested} tested ({skipped} skipped: d=1)")

    # --- 2. 两寄存器账本（C = Bᵀ）：defect = det(B)(D12-D21)/det(I-D) ---
    print("== 2. 两寄存器账本楔积定律（random, 500 例）==")
    tested = 0
    while tested < 500:
        B = rand_mat(rng)
        D = rand_mat(rng)
        E = sub(eye(), D)
        if det(E) == 0:
            continue
        C = tr(B)
        T = mul(mul(C, inv2(E)), B)
        want = det(B) * (D[0][1] - D[1][0]) / det(E)
        assert defect(T) == want, (defect(T), want)
        tested += 1
    print("  [PASS] 500/500")

    # --- 3. no-go：D 对称 ⇒ defect = 0；C = Bᵀ ---
    print("== 3. 对账账本 no-go（random, 200 例）==")
    tested = 0
    while tested < 200:
        B = rand_mat(rng)
        D = rand_mat(rng)
        D[1][0] = D[0][1]  # 对称
        E = sub(eye(), D)
        if det(E) == 0:
            continue
        T = mul(mul(tr(B), inv2(E)), B)
        assert defect(T) == 0
        tested += 1
    print("  [PASS] 200/200")

    # --- 4. 稳态：s = d s + <b,x> 的解 ---
    print("== 4. 账本稳态方程（random, 200 draws）==")
    tested = 0
    skipped = 0
    for _ in range(200):
        d = F(rng.randint(-3, 2), rng.randint(1, 4))
        if d == 1:
            skipped += 1
            continue
        b, x = rand_vec(rng), rand_vec(rng)
        dot = b[0] * x[0] + b[1] * x[1]
        s = dot / (1 - d)
        assert s == d * s + dot
        tested += 1
    print(f"  [PASS] {tested}/{tested} tested ({skipped} skipped: d=1)")

    print("\nALL NUMERIC CHECKS PASSED")


if __name__ == "__main__":
    main()