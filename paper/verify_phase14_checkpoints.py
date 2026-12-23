"""PHASE14 pre-diagnostic integrity check.

Verifies SHA-256 of the 20 ledger checkpoints used by the zero-training
diagnostics against their phase manifests, and verifies the fixed evaluation
set tensors against phase11 eval_set_meta.json. No network, no training.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

FARM = Path(r"D:\entropyguard-audit\work\ledgered-attention-farm")
PH11 = FARM / "results/phase11_exp1_passk"
PH13 = FARM / "results/phase13_exp1_train96"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    """SHA-256 of tensor bytes without requiring NumPy."""
    import array
    flat = t.contiguous().flatten()
    if flat.dtype == torch.int64:
        raw = array.array("q", flat.tolist()).tobytes()
    elif flat.dtype == torch.float32:
        raw = array.array("f", flat.tolist()).tobytes()
    else:
        raise TypeError(f"unsupported dtype {flat.dtype}")
    return hashlib.sha256(raw).hexdigest()


def main():
    report = {"checkpoints": [], "eval_set": {}, "all_ok": True}

    specs = [
        (PH11 / "checkpoint_manifest.json", PH11),
        (PH13 / "checkpoint_manifest.json", PH13),
    ]
    seen = set()
    for manifest_path, root in specs:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for c in manifest["checkpoints"]:
            if c.get("model") != "ledger":
                continue
            p = root / c["file"]
            actual = sha256_file(p)
            ok = actual == c["sha256"] and p.stat().st_size == c["bytes"]
            rec = {
                "manifest": str(manifest_path.relative_to(FARM)).replace("\\", "/"),
                "file": str(p.relative_to(FARM)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": actual,
                "expected_sha256": c["sha256"],
                "ok": bool(ok),
            }
            report["checkpoints"].append(rec)
            seen.add(p.resolve())
            report["all_ok"] &= ok

    ev_path = PH11 / "eval_set.pt"
    ev = torch.load(ev_path, map_location="cpu", weights_only=False)
    meta = json.loads((PH11 / "eval_set_meta.json").read_text(encoding="utf-8"))
    report["eval_set"]["file_sha256"] = sha256_file(ev_path)
    report["eval_set"]["file_bytes"] = ev_path.stat().st_size
    for length, target in meta["hashes"].items():
        g = ev[length]["g"]
        tgt = ev[length]["tgt"]
        g_sha = sha256_tensor(g)
        tgt_sha = sha256_tensor(tgt)
        ok = (
            g_sha == target["g_sha256"]
            and tgt_sha == target["tgt_sha256"]
            and list(g.shape) == target["g_shape"]
            and list(tgt.shape) == target["tgt_shape"]
        )
        report["eval_set"][length] = {
            "g_sha256": g_sha,
            "tgt_sha256": tgt_sha,
            "g_shape": list(g.shape),
            "tgt_shape": list(tgt.shape),
            "ok": bool(ok),
        }
        report["all_ok"] &= ok

    report["ledger_checkpoints_checked"] = len(report["checkpoints"])
    report["unique_checkpoint_files"] = len(seen)
    print(json.dumps(report, indent=2))
    if not report["all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()