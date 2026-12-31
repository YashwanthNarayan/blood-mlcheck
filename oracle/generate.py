#!/usr/bin/env python3
"""Independent PyTorch CPU oracle; optional PyTorch device parity, never Blood GPU."""
import argparse
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import random
import sys

PACKAGES = {
    "core": ("mlcheck", None, None, "float64"),
    "spark": ("mlcheck_spark", "SparkTrainer", "SparkKernel", "float64"),
    "torch": ("mlcheck_torch", "TorchTrainer", "TorchKernel", "float32"),
}
TOLS = {"float32": (2e-5, 2e-4), "float64": (1e-10, 1e-9)}
SEED = 1729
RATE = 0.03125
# These witnesses characterize the pinned BloodTorch revision, never a passing conformance result.
KNOWN_TORCH_LOSSES = {"equal_2p22": 0.5, "equal_2p23": 1.0, "equal_2p24": 0.0,
                      "spacing_safe_2p24": 4.0}
ABSOLUTE_LOSS_TOL = 1e-6

def analytical_loss(name):
    if name.startswith("equal_"):
        return math.log(2)
    if name.startswith("spacing_safe_"):
        return 4 + math.log1p(math.exp(-4) + math.exp(-8))
    return None

def fixtures():
    rng = random.Random(SEED)
    for i, (rows, cols) in enumerate([(1, 1), (2, 3), (3, 2), (5, 7), (7, 9), (9, 5)]):
        values = lambda n: [rng.randint(-16, 16) / 8 for _ in range(n)]
        yield dict(name=f"linear_{i}", rows=rows, cols=cols, x=values(rows*cols),
                   y=values(rows), w=values(cols+1), rate=RATE)

def logits_fixtures():
    return [
        dict(name="ordinary", rows=2, cols=3, x=[1., 2., 3., -3., -1., -2.], labels=[2,1]),
        dict(name="shifted", rows=2, cols=3, x=[1001., 1002., 1003., -1003., -1001., -1002.], labels=[2,1]),
        dict(name="saturated", rows=2, cols=3, x=[-80., 0., 80., 80., 0., -80.], labels=[0,0]),
        dict(name="equal_1", rows=1, cols=2, x=[1., 1.], labels=[0]),
        dict(name="equal_2p22", rows=1, cols=2, x=[4194304., 4194304.], labels=[0]),
        dict(name="equal_2p23", rows=1, cols=2, x=[8388608., 8388608.], labels=[0]),
        dict(name="equal_2p24", rows=1, cols=2, x=[16777216., 16777216.], labels=[0]),
        dict(name="spacing_safe_base", rows=1, cols=3, x=[-4., 0., 4.], labels=[1]),
        dict(name="spacing_safe_2p24", rows=1, cols=3, x=[16777212., 16777216., 16777220.], labels=[1]),
    ]

def matrix_fixtures():
    rng = random.Random(SEED+1)
    for i, (m, k, n) in enumerate([(1, 1, 1), (2, 7, 3), (3, 8, 5), (2, 16, 3), (3, 17, 4)]):
        # Binary-exact fractions and alternating signs expose shape/tail defects.
        a = dict(rows=m, cols=k, x=[rng.randint(-64, 64)/16 for _ in range(m*k)])
        b = dict(rows=k, cols=n, x=[rng.randint(-64, 64)/16 for _ in range(k*n)])
        yield f"matmul_{i}", a, b

def number(x):
    if not math.isfinite(x):
        raise ValueError("Oracle cannot serialize a non-finite value")
    # Decimal fixed-point notation avoids relying on exponent parser corner cases.
    value = format(Decimal(repr(float(x))), "f")
    return value if "." in value else value + ".0"

def vec(xs):
    return "[" + ", ".join(number(x) for x in xs) + "]"

def matrix(case):
    return f'Matrix {{ rows: {case["rows"]}, cols: {case["cols"]}, data: {vec(case["x"])} }}'

def render(package, traces, losses, matrices=()):
    namespace, trainer, kernel, dtype = PACKAGES[package]
    q = "" if package == "core" else "mlcheck."
    a, r = TOLS[dtype]
    tol = f"{q}Tolerance {{ abs: {number(a)}, rel: {number(r)} }}"
    lines = [f"namespace {namespace}", "", "// Generated from independent PyTorch CPU execution; do not edit."]
    for case, snapshots in traces:
        name = case["name"]
        lines += [f'test "oracle PyTorch {dtype} {name} three step trace" {{',
                  f'    let b = {q}Batch {{ rows: {case["rows"]}, features: {case["cols"]}, x: {vec(case["x"])}, y: {vec(case["y"])} }}',
                  f'    let w: Vec<f64> = {vec(case["w"])}']
        if trainer:
            lines += [f"    provide {{ {trainer} }} {{"]
        ind = "        " if trainer else "    "
        for j, s in enumerate(snapshots):
            call = f"{q}Trainer.step" if trainer else "reference_step"
            lines += [f"{ind}let actual{j} = {call}(b, w, {number(case['rate'])})?",
                      f"{ind}let expected{j} = {q}Snapshot {{ prediction: {vec(s['prediction'])}, loss: {number(s['loss'])}, grad: {vec(s['grad'])}, next: {vec(s['next'])} }}",
                      f"{ind}let report{j} = {q}compare_snapshots(expected{j}, actual{j}, {tol})?",
                      f"{ind}assert report{j}.stage == .Complete"]
            if j < len(snapshots)-1:
                lines += [f"{ind}w = move actual{j}.next"]
        if trainer:
            lines += ["    }"]
        lines += ["}", ""]
    for case, expected in losses:
        known = package == "torch" and case["name"] in KNOWN_TORCH_LOSSES
        loss_tol = (f"{q}Tolerance {{ abs: {number(ABSOLUTE_LOSS_TOL)}, rel: 0.0 }}"
                    if analytical_loss(case["name"]) is not None else tol)
        suffix = " known divergence" if known else ""
        lines += [f'test "oracle PyTorch {dtype} cross entropy {case["name"]}{suffix}" {{',
                  f"    let a = {q}{matrix(case)}",
                  f"    let labels: Vec<u64> = {case['labels']}"]
        if kernel:
            lines += [f"    provide {{ {kernel} }} {{"]
        ind = "        " if kernel else "    "
        call = f"{q}Kernel.cross_entropy" if kernel else "cross_entropy_reference"
        lines += [f"{ind}let actual = {call}(a, labels)?",
                  f"{ind}let result = {q}compare([{number(expected)}], [actual], {loss_tol})?",
                  f"{ind}assert result.verdict == .{'ValueMismatch' if known else 'Match'}"]
        if known:
            lines += [f"{ind}assert actual == {number(KNOWN_TORCH_LOSSES[case['name']])}"]
        if kernel:
            lines += ["    }"]
        lines += ["}", ""]
    for name, left, right, expected in matrices:
        lines += [f'test "oracle PyTorch {dtype} {name}" {{',
                  f"    let a = {q}{matrix(left)}",
                  f"    let b = {q}{matrix(right)}",
                  f"    let expected = {q}{matrix(expected)}"]
        if kernel:
            lines += [f"    provide {{ {kernel} }} {{"]
        ind = "        " if kernel else "    "
        call = f"{q}Kernel.matmul" if kernel else "matmul_reference"
        lines += [f"{ind}let actual = {call}(a, b)?",
                  f"{ind}let result = {q}compare_matrix(expected, actual, {tol})?",
                  f"{ind}assert result.verdict == .Match"]
        if kernel:
            lines += ["    }"]
        lines += ["}", ""]
    return "\n".join(lines)

def execute(torch, dtype, device):
    traces, losses = [], []
    def tensor(v):
        return torch.tensor(v, dtype=dtype, device=device)
    def values(t):
        return t.detach().cpu().reshape(-1).tolist()
    for c in fixtures():
        x = tensor(c["x"]).reshape(c["rows"], c["cols"])
        y = tensor(c["y"])
        w = tensor(c["w"]).requires_grad_()
        opt = torch.optim.SGD([w], lr=c["rate"], foreach=False)
        snapshots = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            pred = x @ w[:-1] + w[-1]
            loss = torch.nn.functional.mse_loss(pred, y, reduction="mean")
            loss.backward()
            snap = dict(prediction=values(pred), loss=loss.detach().cpu().item(), grad=values(w.grad))
            opt.step()
            snap["next"] = values(w)
            snapshots.append(snap)
        traces.append((c, snapshots))
    for c in logits_fixtures():
        x = tensor(c["x"]).reshape(c["rows"], c["cols"])
        target = torch.tensor(c["labels"], dtype=torch.long, device=device)
        # Subtract the row maximum in the actual input dtype before passing
        # to independent PyTorch cross entropy. Never add the maximum back.
        shifted = x - x.max(dim=1, keepdim=True).values
        loss = torch.nn.functional.cross_entropy(shifted, target, reduction="mean")
        losses.append((c, loss.detach().cpu().item()))
    matrices = []
    for name, a, b in matrix_fixtures():
        out = tensor(a["x"]).reshape(a["rows"], a["cols"]) @ tensor(b["x"]).reshape(b["rows"], b["cols"])
        matrices.append((name, a, b, dict(rows=a["rows"], cols=b["cols"], x=values(out))))
    return traces, losses, matrices

def parity(expected, actual, dtype):
    # Compare every value, including every training stage, without silently
    # truncating mismatched sequences or accepting matching NaNs.
    atol, rtol = TOLS[dtype]
    def same(e, a, path):
        if isinstance(e, dict):
            if not isinstance(a, dict) or e.keys() != a.keys():
                raise AssertionError(f"{path}: mismatched keys")
            for k in e:
                same(e[k], a[k], f"{path}.{k}")
        elif isinstance(e, (list, tuple)):
            if not isinstance(a, (list, tuple)) or len(e) != len(a):
                raise AssertionError(f"{path}: mismatched lengths")
            for i, (x, y) in enumerate(zip(e, a)):
                same(x, y, f"{path}[{i}]")
        elif isinstance(e, (float, int)):
            if not isinstance(a, (float, int)) or not math.isfinite(e) or not math.isfinite(a) or abs(e-a) > atol + rtol*max(abs(e),abs(a)):
                raise AssertionError(f"{path}: expected {e}, actual {a}")
        elif e != a:
            raise AssertionError(f"{path}: expected {e}, actual {a}")
    same(expected, actual, dtype)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="new output directory")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu",
                    help="optional PyTorch device parity against CPU; does not execute Blood on GPU")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("--out must not exist (avoid stale generated tests)")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; refusing CPU fallback")
    if args.device == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
            ap.error("Disable PYTORCH_ENABLE_MPS_FALLBACK before GPU parity")
        if not torch.backends.mps.is_available():
            ap.error("MPS unavailable; refusing CPU fallback")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    data = {d: execute(torch, getattr(torch, d), "cpu") for d in TOLS}
    for d, (_, losses, _) in data.items():
        for case, loss in losses:
            analytic = analytical_loss(case["name"])
            if analytic is not None and abs(loss - analytic) > ABSOLUTE_LOSS_TOL:
                raise AssertionError(f"PyTorch {d} {case['name']} failed analytical reference check")
    device_checked = []
    if args.device != "cpu":
        for d in (["float32"] if args.device == "mps" else list(TOLS)):
            parity(data[d], execute(torch, getattr(torch, d), args.device), d)
            device_checked.append(d)
    args.out.mkdir(parents=True)
    for package, (_, _, _, dtype) in PACKAGES.items():
        (args.out / f"{package}_oracle_tests.blood").write_text(render(package, *data[dtype]), encoding="utf-8")
    roots = sum(len(data[d][0]) + len(data[d][1]) + len(data[d][2])
                for _, _, _, d in PACKAGES.values())
    divergences = [{"package": "torch", "fixture": name, "observed_loss": value,
                    "issue": "https://github.com/adeerkhan/bloodTorch/issues/1"}
                   for name, value in KNOWN_TORCH_LOSSES.items()]
    report = dict(torch_version=torch.__version__, seed=SEED, reference_device="cpu",
                  parity_device=args.device, parity_dtypes=device_checked,
                  blood_gpu_validated=False, generated_test_roots=roots,
                  known_divergences=divergences, fixtures=data)
    (args.out / "oracle-report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Generated {roots} Blood roots (including {len(divergences)} known-divergence characterizations); PyTorch {torch.__version__}; optional parity: {args.device} {device_checked}")


if __name__ == "__main__":
    main()
