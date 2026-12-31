#!/usr/bin/env bash
# Optional isolated experiment; does not modify original upstream or project.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
engine="${1:-vm}"
[[ "$engine" == vm || "$engine" == native ]] || { echo "Usage: bash verify-torch-fix.sh [vm|native]" >&2; exit 2; }
work="$(mktemp -d "${TMPDIR:-/tmp}/mlcheck-fix.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir "$work/project"
cp -R "$base/mlcheck" "$base/adapters" "$base/validate.sh" "$work/project/"
spark_rev=63490acdc23c0e99bac8cf8aa87589d7ae541046
torch_rev=63ac3f7127c3d1bcff22587ac282985673de2a7b
fetch() {
  git init -q "$3"
  git -C "$3" fetch --depth 1 "$1" "$2"
  git -C "$3" checkout --detach FETCH_HEAD
  [[ "$(git -C "$3" rev-parse HEAD)" == "$2" ]]
}
if [[ -n "${MLCHECK_SPARK_SOURCE:-}" && -n "${MLCHECK_TORCH_SOURCE:-}" ]]; then
  spark="$MLCHECK_SPARK_SOURCE"
  cp -R "$MLCHECK_TORCH_SOURCE" "$work/torch"
  echo "Supplied upstream paths: caller must verify pinned revisions."
elif [[ -z "${MLCHECK_SPARK_SOURCE:-}" && -z "${MLCHECK_TORCH_SOURCE:-}" ]]; then
  fetch https://github.com/gl00mt1t4n/bloodspark.git "$spark_rev" "$work/spark"
  fetch https://github.com/adeerkhan/bloodTorch.git "$torch_rev" "$work/torch"
  spark="$work/spark"
else
  echo "Set both source paths or neither." >&2; exit 2
fi
if [[ -n "${MLCHECK_ORACLE_DIR:-}" ]]; then
  cp -R "$MLCHECK_ORACLE_DIR" "$work/oracle"
  export MLCHECK_ORACLE_DIR="$work/oracle"
fi
python3 - "$work" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
def replace_once(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise SystemExit(f"Expected exactly one patch anchor in {path.name}")
    path.write_text(s.replace(old, new))
replace_once(root/"torch/torch/tensor.blood",
    "total += (mx + std.f32.ln(sum)) - logits[base + t]",
    "total += (mx - logits[base + t]) + std.f32.ln(sum)")
p = root/"project/adapters/torch/torch_adapter.blood"
replace_once(p, 'test "bloodTorch known cross entropy cancellation detected"', 'test "bloodTorch candidate fix cross entropy correctness"')
replace_once(p, "assert r.verdict == .ValueMismatch\n        assert r.actual == 0.0",
    "assert r.verdict == .Match")
replace_once(p, "assert (r.expected - 0.6931471805599453).abs() < 0.000000001", "// Actual loss is asserted below by the direct upstream call.")
replace_once(p, "assert raw == 0.0f32", "assert (raw - 0.6931471805599453f32).abs() < 0.00001f32")
o = root/"oracle/torch_oracle_tests.blood"
if o.exists():
    replace_once(o, "equal_2p24 known divergence", "equal_2p24 candidate fix")
    replace_once(o, "assert result.verdict == .ValueMismatch\n        assert actual == 0.0", "assert result.verdict == .Match")
PY
echo "EXPERIMENT: candidate BloodTorch fix applied only to temporary copy."
MLCHECK_SPARK_SOURCE="$spark" MLCHECK_TORCH_SOURCE="$work/torch" bash "$work/project/validate.sh" integration "$engine"
echo "Candidate patch verification completed ($engine); upstream acceptance is not implied."
