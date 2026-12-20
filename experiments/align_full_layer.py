"""Full LedgeredLayer alignment check for C2 one-hot single-step obstruction.

Checks the actual `LedgeredLayer` write update (not the toy probe):
    addr = softmax(W_addr z)                    (B, K)  a_k in [0,1], sum_k a_k = 1
    gate = sigmoid(W_gate z)                    (B, D)  shared across K registers, per-coordinate
    cand = tanh/sigmoid(W_val z)                (B, D)  shared across K registers, per-coordinate
    w    = addr[:, :, None] * gate[:, None, :]  (B, K, D)
    s'   = (1 - w) * s + w * cand[:, None, :]   (B, K, D)

So each coordinate d is a K-register shared-scalar write:
    s'_{k,d} = (1 - a_k g_d) s_{k,d} + a_k g_d c_d
which matches Lean theorem `onehot_shared_scalar_no_sum_no_flip` iff c_d >= 0
(i.e. cand_bounds="sigmoid"). Default tanh allows c_d < 0 and is NOT covered.

Runs:
  1. formula check: actual layer regs' equals the coordinate-wise shared-scalar formula;
  2. sigmoid candidate: Monte Carlo one-hot slices preserve argmax in one step;
  3. tanh candidate: explicit actual-layer counterexample where argmax flips in one step;
  4. note: exact one-hot is not preserved by sigmoid (only argmax), so multi-step is not claimed.
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.model import LAConfig, LedgeredLayer  # noqa: E402


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def atanh_scalar(x: float) -> float:
    return 0.5 * math.log((1.0 + x) / (1.0 - x))


def make_layer(K: int, D: int, cand_bounds: str) -> LedgeredLayer:
    torch.manual_seed(0)
    cfg = LAConfig(vocab_size=2, n_classes=2, d_model=D, n_heads=1, n_layers=1,
                   n_registers=K, norm="none", write_input="pre_read",
                   write_controller="linear", cand_bounds=cand_bounds)
    layer = LedgeredLayer(cfg).eval()
    with torch.no_grad():
        # make write heads constant functions of z via zero weights + biases
        for head in (layer.w_addr, layer.w_gate, layer.w_val):
            head.weight.zero_()
    return layer


def set_write_heads(layer: LedgeredLayer, addr_probs, gates, cand_raw, cand_kind: str):
    with torch.no_grad():
        # addr_probs: list length K, positive, sum 1 -> bias = log(a)
        layer.w_addr.bias.copy_(torch.log(torch.tensor(addr_probs, dtype=torch.float32)))
        layer.w_gate.bias.copy_(torch.tensor([logit(float(g)) for g in gates], dtype=torch.float32))
        if cand_kind == "sigmoid":
            layer.w_val.bias.copy_(torch.tensor([logit(float(c)) for c in cand_raw], dtype=torch.float32))
        else:
            layer.w_val.bias.copy_(torch.tensor([atanh_scalar(float(c)) for c in cand_raw], dtype=torch.float32))
        # make qkv/proj/read/output paths deterministic zero too (not needed for pre_read write,
        # but keeps x_next/logits clean)
        layer.qkv.weight.zero_(); layer.qkv.bias.zero_()
        layer.proj.weight.zero_(); layer.proj.bias.zero_()
        layer.w_read.weight.zero_(); layer.w_read.bias.zero_()


def run_step(layer: LedgeredLayer, regs: torch.Tensor, x: torch.Tensor):
    B, K, D = regs.shape
    cache = layer.init_cache(B, x.device)
    cache["regs"] = regs.clone()
    with torch.no_grad():
        _, raddr, waddr = layer.step(x, cache)
    return cache["regs"].clone(), waddr, raddr


def formula_step(regs: torch.Tensor, addr: torch.Tensor, gate: torch.Tensor, cand: torch.Tensor):
    # regs (B,K,D), addr (B,K), gate/cand (B,D)
    w = addr[:, :, None] * gate[:, None, :]
    return (1.0 - w) * regs + w * cand[:, None, :]


def main():
    torch.manual_seed(123)
    print("== Full LedgeredLayer alignment check ==")

    # ---------- 0. shapes / formula ----------
    K, D = 4, 3
    layer = make_layer(K, D, "sigmoid")
    a_vec = [0.4, 0.3, 0.2, 0.1]
    gates = [0.8, 0.5, 0.2]
    cands = [0.1, 0.7, 0.9]
    set_write_heads(layer, a_vec, gates, cands, "sigmoid")
    regs = torch.zeros(1, K, D)
    q = 2
    regs[0, q, :] = 1.0
    x = torch.randn(1, D)
    out, waddr, raddr = run_step(layer, regs, x)
    addr_t = torch.tensor(a_vec).view(1, K)
    gate_t = torch.tensor(gates).view(1, D)
    cand_t = torch.tensor(cands).view(1, D)
    exp = formula_step(regs, addr_t, gate_t, cand_t)
    err = (out - exp).abs().max().item()
    print(f"[1] formula alignment: max|actual - coordinate-wise shared formula| = {err:.3e}")
    print(f"    addr(actual)={[round(v,4) for v in waddr[0].tolist()]} gate={gates} cand={cands}")
    print(f"    regs_before={regs[0].tolist()}")
    print(f"    regs_after ={[[round(v,4) for v in row] for row in out[0].tolist()]}")
    assert err < 1e-6
    assert (out[0].argmax(dim=0) == q).all().item()

    # ---------- 1. sigmoid candidate: Monte Carlo argmax preservation ----------
    K, D, B, trials = 4, 4, 8, 200
    layer = make_layer(K, D, "sigmoid")
    flips = 0
    exact_onehot = 0
    max_formula_err = 0.0
    for t in range(trials):
        # logits -> positive probs via softmax; use log(prob) biases
        raw_addr = torch.randn(K)
        a_probs = torch.softmax(raw_addr, dim=-1)
        gates = torch.sigmoid(torch.randn(D) * 2.0).tolist()
        cands = torch.sigmoid(torch.randn(D) * 2.0).tolist()
        with torch.no_grad():
            layer.w_addr.bias.copy_(raw_addr)
            layer.w_gate.bias.copy_(torch.tensor([logit(float(g)) for g in gates]))
            layer.w_val.bias.copy_(torch.tensor([logit(float(c)) for c in cands]))
        qs = torch.randint(0, K, (D,))
        regs = torch.zeros(B, K, D)
        for b in range(B):
            for d in range(D):
                regs[b, int(qs[d]), d] = 1.0
        x = torch.randn(B, D)
        out, _, _ = run_step(layer, regs, x)
        # formula check
        a_t = a_probs.view(1, K).expand(B, K)
        g_t = torch.tensor(gates).view(1, D).expand(B, D)
        c_t = torch.tensor(cands).view(1, D).expand(B, D)
        exp = formula_step(regs, a_t, g_t, c_t)
        max_formula_err = max(max_formula_err, (out - exp).abs().max().item())
        after_arg = out.argmax(dim=1)  # (B, D)
        if not (after_arg == qs.view(1, D)).all().item():
            flips += 1
        if (out.max(dim=1).values >= 1 - 1e-6).all().item() and (out.min(dim=1).values <= 1e-6).all().item():
            exact_onehot += 1
    print(f"[2] sigmoid candidate, {trials} trials (K={K}, D={D}, B={B}):")
    print(f"    argmax flips = {flips}/{trials}; exact-one-hot preserved = {exact_onehot}/{trials}; "
          f"max formula err = {max_formula_err:.3e}")
    assert flips == 0
    assert exact_onehot < trials  # generally not exact one-hot preserved

    # ---------- 2. tanh candidate: actual-layer one-step flip counterexample ----------
    K, D = 2, 2
    layer = make_layer(K, D, "tanh")
    # a ~ [1, 0], g ~ 0.9526, c ~ -0.995
    a_vec = [1.0 - 1e-7, 1e-7]
    gates = [0.952574, 0.952574]       # sigmoid(3.0)
    cands = [-0.995055, -0.995055]     # tanh(-3.0)
    set_write_heads(layer, a_vec, gates, cands, "tanh")
    regs = torch.zeros(1, K, D)
    regs[0, 0, :] = 1.0                # one-hot q=0 in every coordinate
    x = torch.randn(1, D)
    out, waddr, _ = run_step(layer, regs, x)
    before_arg = regs[0].argmax(dim=0).tolist()
    after_arg = out[0].argmax(dim=0).tolist()
    print(f"[3] tanh candidate counterexample (cand_bounds='tanh'):")
    print(f"    addr={[round(v,7) for v in waddr[0].tolist()]} gate={gates} cand={cands}")
    print(f"    regs_before={regs[0].tolist()}")
    print(f"    regs_after ={[[round(v,4) for v in row] for row in out[0].tolist()]}")
    print(f"    argmax before={before_arg} after={after_arg}")
    assert before_arg == [0, 0] and after_arg == [1, 1]

    # ---------- 3. exact one-hot not preserved under sigmoid ----------
    K, D = 2, 1
    layer = make_layer(K, D, "sigmoid")
    set_write_heads(layer, [0.5, 0.5], [0.9], [0.5], "sigmoid")
    regs = torch.zeros(1, K, D); regs[0, 0, 0] = 1.0
    out, _, _ = run_step(layer, regs, torch.randn(1, D))
    print(f"[4] sigmoid example: before=[1,0], after=[{out[0,0,0].item():.3f}, {out[0,1,0].item():.3f}] "
          f"(argmax stays 0, but exact one-hot is not preserved)")
    assert out[0, :, 0].argmax().item() == 0
    assert out[0, 0, 0].item() < 1.0 and out[0, 1, 0].item() > 0.0

    print("\nALIGNMENT SUMMARY:")
    print("- full LedgeredLayer = D independent coordinate-wise K-register shared-scalar writes;")
    print("- address softmax gives a_k<=1 (and sum=1), shared gate/cand per coordinate;")
    print("- with cand_bounds='sigmoid' (c_d in (0,1)), Lean `onehot_shared_scalar_no_sum_no_flip`")
    print("  applies coordinate-wise: one-step argmax of one-hot slice cannot flip;")
    print("- default cand_bounds='tanh' violates c_d>=0 and CAN flip in one step (counterexample above);")
    print("- theorem is single-step + one-hot input; exact one-hot and multi-step are NOT claimed.")
    print("ALL FULL-LAYER ALIGNMENT CHECKS PASSED")


if __name__ == "__main__":
    main()