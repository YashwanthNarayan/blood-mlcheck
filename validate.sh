#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
blood="${BLOOD_BIN:-blood}"
mode="${1:-core}"
engine="${2:-vm}"
seeds="${MLCHECK_SEEDS:-128}"
if [[ ! "$seeds" =~ ^[1-9][0-9]*$ ]]; then
  echo "MLCHECK_SEEDS must be a positive integer." >&2
  exit 2
fi
if [[ "$mode" != core && "$mode" != integration ]] || [[ "$engine" != vm && "$engine" != native ]]; then
  echo "Usage: bash validate.sh [core|integration] [vm|native]" >&2
  exit 2
fi
"$blood" --version
if [[ "$engine" == native ]]; then
  cc="${BLOOD_CC:-clang}"
  if ! command -v "$cc" >/dev/null; then
    echo "Native compilation needs Clang 16+ (Xcode tools on macOS). VM is available." >&2
    exit 2
  fi
  "$cc" --version
fi
work="$(mktemp -d "${TMPDIR:-/tmp}/mlcheck-validation.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
cp -R "$base/mlcheck" "$work/core"
if [[ -n "${MLCHECK_ORACLE_DIR:-}" ]]; then
  cp "$MLCHECK_ORACLE_DIR/core_oracle_tests.blood" "$work/core/"
fi
if [[ "$mode" == integration ]]; then
  spark_rev=63490acdc23c0e99bac8cf8aa87589d7ae541046
  torch_rev=63ac3f7127c3d1bcff22587ac282985673de2a7b
  fetch_repo() {
    local repo="$1" revision="$2" destination="$3"
    git init -q "$destination"
    git -C "$destination" remote add origin "$repo"
    git -C "$destination" fetch --depth 1 origin "$revision"
    git -C "$destination" checkout --detach FETCH_HEAD
    [[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]]
  }
  if [[ -n "${MLCHECK_SPARK_SOURCE:-}" && -n "${MLCHECK_TORCH_SOURCE:-}" ]]; then
    echo "Using supplied upstream source paths (caller must verify their revisions)."
    spark_src="$MLCHECK_SPARK_SOURCE"
    torch_src="$MLCHECK_TORCH_SOURCE"
  elif [[ -z "${MLCHECK_SPARK_SOURCE:-}" && -z "${MLCHECK_TORCH_SOURCE:-}" ]]; then
    fetch_repo https://github.com/gl00mt1t4n/bloodspark.git "$spark_rev" "$work/spark-src"
    fetch_repo https://github.com/adeerkhan/bloodTorch.git "$torch_rev" "$work/torch-src"
    spark_src="$work/spark-src"
    torch_src="$work/torch-src"
  else
    echo "Set both MLCHECK_SPARK_SOURCE and MLCHECK_TORCH_SOURCE, or neither." >&2
    exit 2
  fi
  mkdir "$work/spark" "$work/torch"
  cp "$spark_src/lib.blood" "$spark_src/package.blood" "$work/spark/"
  cp -R "$spark_src/src" "$work/spark/src"
  cp "$torch_src/torch/"*.blood "$work/torch/"
  # Do not compile upstream test suites or resolve their test-only dependencies.
  # This is an isolated test workspace, not a modification of the upstream checkout.
  find "$work/spark" "$work/torch" -type f \( -name '*_tests.blood' -o -name '*_spec.blood' -o -name tests.blood \) -delete
  python3 - "$work" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1])
for relative, token in [('spark/package.blood','test_deps:'), ('core/package.blood','toolchain:')]:
    p=root/relative
    p.write_text('\n'.join(x for x in p.read_text().splitlines() if token not in x)+'\n')
PY
  cp -R "$base/adapters/spark" "$work/spark_adapter"
  cp -R "$base/adapters/torch" "$work/torch_adapter"
  if [[ -n "${MLCHECK_ORACLE_DIR:-}" ]]; then
    cp "$MLCHECK_ORACLE_DIR/spark_oracle_tests.blood" "$work/spark_adapter/"
    cp "$MLCHECK_ORACLE_DIR/torch_oracle_tests.blood" "$work/torch_adapter/"
  fi
  cat >"$work/workspace.blood" <<'MANIFEST'
Workspace { members: ["core", "spark", "torch", "spark_adapter", "torch_adapter"], toolchain: "0.0.28" }
MANIFEST
  cd "$work"
else
  cd "$work/core"
fi
if [[ "$engine" == vm ]]; then
  "$blood" test --engine vm
  "$blood" test --engine vm --seeds "0:$seeds"
else
  "$blood" test --engine native --skip-tag seeded
fi
"$blood" check
if [[ "$mode" == integration ]]; then
  "$blood" lint core/ torch_adapter/ spark_adapter/
else
  "$blood" lint
fi
