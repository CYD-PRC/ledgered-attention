"""Four-transition exhaustive certificates for forced one-hot probe solutions.

For a forced one-hot probe (forward state is exactly e_{argmax(raw)} each step),
the whole state machine is determined by the four transitions
    (q, token) in {0,1} x {0,1}.
If all four transitions produce state e_{q xor token} and correct classification
logits, then by induction every sequence of any length is correct (starting at q=0).

Training mode (default) deterministically retrains two previously reported solved
seeds, dumps their trained weights to JSON, enumerates/verifies the four
transitions, and exhaustively checks T=1..8.  It requires PyTorch.

Verification mode (--verify-json) uses only the Python standard library: it reads
existing certificate JSON(s), recomputes the forward pass from the stored weights
without Torch or retraining, rechecks the four transitions and the exhaustive
T=1..8 enumeration, and compares against the recorded numbers.

The hard one-hot projection changes the forward state machine; straight-through is
only the backward gradient approximation.

Outputs (training mode):
  experiments/certificates/probe_linear_shared_tanh_seed0.json
  experiments/certificates/probe_linear_per_register_decoupled_sigmoid_seed2.json

Verification usage (no Torch needed):
  python experiments/transition_certificate.py --verify-json
  python experiments/transition_certificate.py --verify-json path/to/cert.json
"""
import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


CONFIGS = [
    dict(
        name="probe_linear_shared_tanh_seed0",
        controller="linear", mode="shared", read="dense",
        cand_bounds="tanh", addr_mode="softmax",
        seed=0, steps=600, lr=3e-3, batch=64, T_train=8,
    ),
    dict(
        name="probe_linear_per_register_decoupled_sigmoid_seed2",
        controller="linear", mode="per_register", read="dense",
        cand_bounds="sigmoid", addr_mode="decoupled",
        seed=2, steps=600, lr=3e-3, batch=64, T_train=8,
    ),
]


# ---------------------------------------------------------------------------
# Training mode (requires PyTorch)
# ---------------------------------------------------------------------------
def train(cfg):
    import torch  # lazy: verification mode must work without Torch
    import torch.nn.functional as F
    from l2b_onehot_probe import OneHotProbe, make_batch

    torch.manual_seed(cfg["seed"])
    model = OneHotProbe(
        controller=cfg["controller"], mode=cfg["mode"], read=cfg["read"],
        force_onehot=True, read_st=True, cand_bounds=cfg["cand_bounds"],
        simplex_proj="none", addr_mode=cfg["addr_mode"],
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    for _ in range(cfg["steps"]):
        model.train()
        x, y = make_batch(cfg["batch"], cfg["T_train"], gen=gen)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


def dump_state(model):
    state = {}
    for k, v in model.state_dict().items():
        state[k] = v.detach().cpu().tolist()
    return state


def transition_table(model):
    import torch
    import torch.nn.functional as F

    rows = []
    all_ok = True
    K = model.K
    with torch.no_grad():
        for q in (0, 1):
            for tok in (0, 1):
                s0 = torch.zeros(1, K)
                s0[0, q] = 1.0
                s1, logits, addr = model.step(s0, torch.tensor([tok]))
                raw = model._last_raw[0].tolist()
                target = q ^ tok
                target_state = F.one_hot(torch.tensor(target), K).float().view(1, K)
                state_err = (s1 - target_state).abs().max().item()
                state_argmax = int(s1[0].argmax().item())
                pred = int(logits[0].argmax().item())
                ok = (state_argmax == target) and (pred == target) and (state_err <= 1e-6)
                all_ok = all_ok and ok
                rows.append(dict(
                    q=q, token=tok, target=target,
                    raw_pre_projection=[round(float(x), 6) for x in raw],
                    state_after=[round(float(x), 6) for x in s1[0].tolist()],
                    state_argmax=state_argmax,
                    state_exact_onehot_max_err=state_err,
                    logits=[round(float(x), 6) for x in logits[0].tolist()],
                    pred=pred,
                    ok=ok,
                ))
    return rows, all_ok


def exhaustive_sequences(model, max_T=8):
    """Verify all 2^T sequences for T=1..max_T directly (sanity check of induction)."""
    import torch
    import torch.nn.functional as F

    K = model.K
    total = 0
    bad = 0
    with torch.no_grad():
        for T in range(1, max_T + 1):
            xs = []
            targets = []
            for seq in product((0, 1), repeat=T):
                xs.append(seq)
                acc = 0
                ts = []
                for tok in seq:
                    acc ^= tok
                    ts.append(acc)
                targets.append(tuple(ts))
            x = torch.tensor(xs, dtype=torch.long)
            y = torch.tensor(targets, dtype=torch.long)
            logits, states, _ = model(x)
            pred = logits.argmax(-1)
            target_states = F.one_hot(y, K).float()
            state_err = (states - target_states).abs().max().item()
            bad_T = int((pred != y).sum().item())
            bad += bad_T
            total += y.numel()
            print(f"    exhaustive T={T}: sequences={len(xs)} token_positions={y.numel()} "
                  f"wrong={bad_T} max_state_err={state_err:.2e}", flush=True)
    return total, bad


# ---------------------------------------------------------------------------
# Pure-standard-library verification mode (no Torch, no retraining)
# ---------------------------------------------------------------------------
def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    s = sum(ex)
    return [v / s for v in ex]


def _linear(weight, bias, x):
    return [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(weight, bias)]


def _argmax(xs):
    return max(range(len(xs)), key=lambda i: xs[i])


def _gelu(x):
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _count_params(obj):
    if isinstance(obj, (int, float)):
        return 1
    if isinstance(obj, list):
        return sum(_count_params(v) for v in obj)
    if isinstance(obj, dict):
        return sum(_count_params(v) for v in obj.values())
    raise TypeError(f"unsupported state_dict value type: {type(obj)}")


def _read_addr_py(s, sd, read):
    if read == "onehot":
        idx = _argmax(s)
        return [1.0 if i == idx else 0.0 for i in range(len(s))]
    query = sd["query"]
    return _softmax([2.0 * query * si for si in s])


def _step_py(s, token, sd, cfg):
    K = len(s)
    raddr = _read_addr_py(s, sd, cfg["read"])
    feat = [1.0 if token == 0 else 0.0, 1.0 if token == 1 else 0.0] + raddr

    controller = cfg["controller"]
    if controller == "linear":
        z = feat
    elif controller == "mlp":
        h = _linear(sd["fc.0.weight"], sd["fc.0.bias"], feat)
        z = [_gelu(v) for v in h]
    else:
        raise ValueError(f"unknown controller: {controller!r}")

    addr_logits = _linear(sd["head_addr.weight"], sd["head_addr.bias"], z)
    if cfg["addr_mode"] == "decoupled":
        addr = [_sigmoid(v) for v in addr_logits]
    elif cfg["addr_mode"] == "softmax":
        addr = _softmax(addr_logits)
    else:
        raise ValueError(f"unknown addr_mode: {cfg['addr_mode']!r}")

    gate = [_sigmoid(v) for v in _linear(sd["head_gate.weight"], sd["head_gate.bias"], z)]
    cand_logits = _linear(sd["head_cand.weight"], sd["head_cand.bias"], z)
    if cfg["cand_bounds"] == "sigmoid":
        cand = [_sigmoid(v) for v in cand_logits]
    elif cfg["cand_bounds"] == "tanh":
        cand = [math.tanh(v) for v in cand_logits]
    else:
        raise ValueError(f"unknown cand_bounds: {cfg['cand_bounds']!r}")

    if cfg["mode"] == "shared":
        gate = [gate[0]] * K
        cand = [cand[0]] * K
    elif cfg["mode"] != "per_register":
        raise ValueError(f"unknown mode: {cfg['mode']!r}")

    w = [addr[k] * gate[k] for k in range(K)]
    raw = [(1.0 - w[k]) * s[k] + w[k] * cand[k] for k in range(K)]

    if cfg.get("force_onehot", True):
        idx = _argmax(raw)
        state = [1.0 if k == idx else 0.0 for k in range(K)]
    else:
        state = raw

    raddr_new = _read_addr_py(state, sd, cfg["read"])
    logits = _linear(sd["out.weight"], sd["out.bias"], raddr_new)
    return state, raw, logits


def _close_list(a, b, tol=2e-5):
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def verify_certificate(payload, label=""):
    """Recompute a certificate from stored weights; returns True iff all checks pass."""
    cfg = payload["config"]
    sd = payload["state_dict"]
    name = cfg.get("name", label or "<unnamed>")
    K = len(sd["out.weight"][0])
    if K != 2:
        raise ValueError(f"certificate verifier expects K=2, got K={K}")
    if K != len(sd["head_addr.bias"]) or K != len(sd["head_addr.weight"]):
        raise ValueError("inconsistent K across state_dict entries")

    print(f"== verify {name} (pure Python, no Torch, no retraining) ==", flush=True)
    print(f"  config: controller={cfg['controller']} mode={cfg['mode']} read={cfg['read']} "
          f"cand_bounds={cfg['cand_bounds']} addr_mode={cfg['addr_mode']} "
          f"force_onehot={cfg.get('force_onehot', True)}", flush=True)

    computed_params = _count_params(sd)
    recorded_params = payload.get("parameter_count")
    params_ok = recorded_params == computed_params
    print(f"  parameter_count: recorded={recorded_params} computed={computed_params} "
          f"ok={params_ok}", flush=True)

    recorded_rows = {(r["q"], r["token"]): r for r in payload.get("four_transitions", [])}
    all_ok = params_ok and len(recorded_rows) == 4
    max_recorded_dev = 0.0
    rows = []
    for q in (0, 1):
        for tok in (0, 1):
            s0 = [1.0 if k == q else 0.0 for k in range(K)]
            s1, raw, logits = _step_py(s0, tok, sd, cfg)
            target = q ^ tok
            target_state = [1.0 if k == target else 0.0 for k in range(K)]
            state_err = max(abs(s1[k] - target_state[k]) for k in range(K))
            state_argmax = _argmax(s1)
            pred = _argmax(logits)
            ok = (state_argmax == target) and (pred == target) and (state_err <= 1e-6)
            rec = recorded_rows.get((q, tok))
            rec_ok = rec is not None and rec.get("target") == target \
                and rec.get("state_argmax") == state_argmax and rec.get("pred") == pred \
                and bool(rec.get("ok")) == ok \
                and _close_list(rec.get("raw_pre_projection", []), raw) \
                and _close_list(rec.get("state_after", []), s1) \
                and _close_list(rec.get("logits", []), logits)
            if rec is not None:
                for key, vals in (("raw_pre_projection", raw), ("state_after", s1), ("logits", logits)):
                    if key in rec and len(rec[key]) == len(vals):
                        max_recorded_dev = max(
                            max_recorded_dev,
                            max(abs(float(a) - float(b)) for a, b in zip(rec[key], vals)),
                        )
            all_ok = all_ok and ok and rec_ok
            rows.append((q, tok, target, raw, s1, state_argmax, pred, ok, rec_ok))
            print(f"    q={q} token={tok} -> target={target}: "
                  f"raw={[round(float(x), 6) for x in raw]} "
                  f"state={[round(float(x), 6) for x in s1]} "
                  f"argmax={state_argmax} pred={pred} ok={ok} recorded_match={rec_ok}",
                  flush=True)
    print(f"  all four transitions correct: {all_ok}", flush=True)
    print(f"  max deviation from recorded rounded numbers: {max_recorded_dev:.2e}", flush=True)

    total = 0
    bad = 0
    max_state_err = 0.0
    for T in range(1, 9):
        for seq in product((0, 1), repeat=T):
            state = [1.0, 0.0]
            acc = 0
            for tok in seq:
                state, _, logits = _step_py(state, tok, sd, cfg)
                acc ^= tok
                if _argmax(logits) != acc:
                    bad += 1
                err = max(abs(state[k] - (1.0 if k == acc else 0.0)) for k in range(K))
                max_state_err = max(max_state_err, err)
                total += 1
    recorded_exh = payload.get("exhaustive_T1_to_8", {})
    exh_match = (recorded_exh.get("positions") == total) and (recorded_exh.get("wrong") == bad)
    all_ok = all_ok and (bad == 0) and exh_match
    print(f"  exhaustive lengths 1..8: positions={total} wrong={bad} "
          f"max_state_err={max_state_err:.2e} "
          f"(recorded: positions={recorded_exh.get('positions')} "
          f"wrong={recorded_exh.get('wrong')}, match={exh_match})", flush=True)
    print(f"  {'PASS' if all_ok else 'FAIL'}: {name}", flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="Four-transition certificates for forced one-hot probes.")
    ap.add_argument(
        "--verify-json", nargs="*", metavar="JSON", default=None,
        help="verify existing certificate JSON(s) using only the standard library "
             "(no Torch, no retraining); with no paths, verify both delivered certificates",
    )
    args = ap.parse_args()

    if args.verify_json is not None:
        if args.verify_json:
            paths = [Path(p) for p in args.verify_json]
        else:
            paths = [ROOT / "experiments" / "certificates" / f"{c['name']}.json" for c in CONFIGS]
        all_ok = True
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            ok = verify_certificate(payload, label=path.name)
            all_ok = all_ok and ok
        if not all_ok:
            print("CERTIFICATE VERIFICATION FAILED", flush=True)
            sys.exit(1)
        print("ALL CERTIFICATES VERIFIED (pure Python, no Torch)", flush=True)
        return

    # Training mode (requires PyTorch).
    sys.path.insert(0, str(ROOT / "experiments"))
    from l2b_onehot_probe import evaluate  # noqa: E402

    outdir = ROOT / "experiments" / "certificates"
    outdir.mkdir(parents=True, exist_ok=True)
    for cfg in CONFIGS:
        print(f"== {cfg['name']} ==", flush=True)
        print(f"  config: controller={cfg['controller']} mode={cfg['mode']} read={cfg['read']} "
              f"cand_bounds={cfg['cand_bounds']} addr_mode={cfg['addr_mode']} "
              f"force_onehot=True read_st=True seed={cfg['seed']} steps={cfg['steps']} lr={cfg['lr']}",
              flush=True)
        model = train(cfg)
        r8 = evaluate(model, 8)
        print(f"  T=8 eval: acc={r8['acc']:.3f} exact_onehot={r8['exact']:.3f}", flush=True)
        rows, all_ok = transition_table(model)
        print("  four transitions (q, token -> target):", flush=True)
        for r in rows:
            print(f"    q={r['q']} token={r['token']} -> target={r['target']}: "
                  f"raw={r['raw_pre_projection']} state={r['state_after']} "
                  f"argmax={r['state_argmax']} pred={r['pred']} ok={r['ok']}", flush=True)
        print(f"  all four transitions correct: {all_ok}", flush=True)
        total, bad = exhaustive_sequences(model, max_T=8)
        print(f"  exhaustive lengths 1..8: positions={total} wrong={bad}", flush=True)
        payload = dict(
            config=cfg,
            parameter_count=sum(p.numel() for p in model.parameters()),
            T8_eval=dict(acc=r8["acc"], exact_onehot=r8["exact"]),
            state_dict=dump_state(model),
            four_transitions=rows,
            four_transitions_all_ok=all_ok,
            exhaustive_T1_to_8=dict(positions=total, wrong=bad),
            certificate_statement=(
                "forward step with force_onehot emits exact e_{argmax(raw)}; "
                "all four (q,token) transitions verified to e_{q xor token} with correct logits; "
                "by induction on sequence length every sequence from q=0 is correct. "
                "straight-through only affects backward gradients; hard projection changes forward state machine."
            ),
        )
        outpath = outdir / f"{cfg['name']}.json"
        outpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  wrote {outpath.relative_to(ROOT)}", flush=True)
        assert all_ok, f"transition certificate failed for {cfg['name']}"
        assert bad == 0, f"exhaustive check failed for {cfg['name']}"
    print("ALL TRANSITION CERTIFICATES PASSED", flush=True)


if __name__ == "__main__":
    main()