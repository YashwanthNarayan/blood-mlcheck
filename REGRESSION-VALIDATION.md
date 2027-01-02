# Cross-entropy cancellation regression campaign

Follow-up to [Blood issue #13630](https://github.com/anomalyco/blood/issues/13630)
and [Ankur2606's independent reproduction](https://github.com/anomalyco/blood/issues/13630#issuecomment-8255915004).

## Cases

All equal-logit fixtures expect ln(2). The unequal-logit fixture uses [-4, 0, 4]
and class 1, expecting 4 + log(1 + exp(-4) + exp(-8)). Adding 2^24 preserves the
input differences in binary32, so the test measures loss cancellation, not
information lost when encoding logits. The tolerance for this campaign is
absolute 1e-6 and relative 0.

| Fixture | Analytical loss (approx.) | Pinned BloodTorch FP32 loss |
| --- | ---: | ---: |
| equal logits at 1 | 0.69314718 | within tolerance |
| equal logits at 2^22 | 0.69314718 | 0.5 |
| equal logits at 2^23 | 0.69314718 | 1.0 |
| equal logits at 2^24 | 0.69314718 | 0.0 |
| unequal logits shifted by 2^24 | 4.01847930 | 4.0 |

The tested pinned adapter also calls the original upstream cross-entropy API
directly for the equal-logit cases, asserting that both probabilities remain 0.5.
The core comparator uses symmetric relative scaling, so a relative-only
tolerance below 1 also detects zero vs. nonzero: a regression test demonstrates
this explicitly. Absolute tolerance is nevertheless specified for these losses.

The f64 core reference already computes loss entirely in the shifted domain.
The PyTorch oracle now explicitly subtracts the row max in the execution dtype
before cross entropy, then checks the new loss cases against the separate
analytical expressions. The isolated repair changes the upstream expression to
(max - target) + log(shifted sum), retaining the addition only after subtraction.

## Local validation (2026-12-31)

Toolchain: verified Linux x86_64 Blood 0.0.28 release archive, compiler de7e0ab5,
store b6a0044a; release SHA256 matches the existing workflow pin.
PyTorch 2.9.1+cpu, Python 3.12. The two upstream trees were obtained as GitHub
source archives at the exact commits pinned in validate.sh and supplied with
MLCHECK_SPARK_SOURCE and MLCHECK_TORCH_SOURCE. Git clone was unavailable because
the environment rejected its TLS certificate; TLS validation was not disabled.

- Python harness: 5/5 tests passed.
- Linux VM, unmodified upstream: 121/121 roots passed (including explicitly
  named known-divergence characterizations, not claims of conformance).
- Four seeded roots: 1,024 seeds each (4,096 total), all passed.
- Package check and lint: clean, zero findings.
- Linux VM, isolated BloodTorch candidate repair: 121/121 roots passed,
  4,096 seeded cases passed, clean check and zero lint findings.
  In this run the cancellation cases must conform rather than match the defect.
- New native macOS and Linux native validation, actual Blood GPU execution,
  and new PyTorch device parity are not locally verified.

## Reproduce

```sh
python -m unittest discover -s oracle -v
python oracle/generate.py --out oracle-regression
MLCHECK_ORACLE_DIR="$PWD/oracle-regression" MLCHECK_SEEDS=1024 bash validate.sh integration vm
MLCHECK_ORACLE_DIR="$PWD/oracle-regression" MLCHECK_SEEDS=1024 bash verify-torch-fix.sh vm
```

The 60 generated roots include 4 known BloodTorch divergence characterizations.
The original pinned source and candidate-fix runs are intentionally separate.
This is an independent MLCheck development branch, not a change merged into Blood.
