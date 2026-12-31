# Blood MLCheck v0.4.0 — regression development

An independent ML conformance and numerical correctness checker for Blood. v0.4 adds a PyTorch reference harness rather than a new training framework.

## Cross-entropy cancellation regression campaign

Following [Blood issue #13630](https://github.com/anomalyco/blood/issues/13630) and [Ankur2606’s independent reproduction](https://github.com/anomalyco/blood/issues/13630#issuecomment-8255915004), the suite covers equal logits at 1, 2²², 2²³ and 2²⁴, plus unequal logits whose common shift preserves FP32-representable gaps. It checks loss against independent analytic values and shifted-domain PyTorch references, uses absolute tolerance 1e-6 (zero relative tolerance) for these cases, and separately verifies that the comparator detects a zero result against a nonzero reference even with relative-only tolerance. The pinned BloodTorch divergence is characterized rather than counted as conformance; the isolated repair must produce correct losses instead.

See `REGRESSION-VALIDATION.md` for the results and limitations of this development branch.

## Independent PyTorch oracle (v0.4)

```bash
python3 -m venv .venv
source .venv/bin/activate
# macOS: python -m pip install torch==2.9.1
# Linux CPU:
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m unittest discover -s oracle -v
python oracle/generate.py --out oracle-output
MLCHECK_ORACLE_DIR="$PWD/oracle-output" MLCHECK_SEEDS=1024 bash validate.sh integration vm
MLCHECK_ORACLE_DIR="$PWD/oracle-output" bash validate.sh integration native
```

Use a fresh output directory for each generation. PyTorch generates CPU expected values for six chained three-step linear SGD traces, nine cross-entropy fixtures and five matrix multiplication shapes per package (60 generated test roots total). The Blood core and BloodSpark are compared against FP64; BloodTorch against FP32. Four generated characterization tests require the known pinned BloodTorch divergences rather than declaring it conformant. Reference cross entropy is computed on row-max-shifted inputs and the dedicated large-logit fixtures are independently checked against analytical values.

Optional **PyTorch-only** GPU parity (not Blood GPU validation): run `python oracle/generate.py --device mps --out oracle-mps` on Apple Silicon (FP32), or `--device cuda --out oracle-cuda` on a CUDA-enabled PyTorch installation (FP32/FP64). Unavailable hardware fails explicitly; MPS fallback must be disabled. The generated Blood fixtures always use the CPU oracle.

To independently verify the candidate BloodTorch fix in a temporary copy, run:

```bash
MLCHECK_ORACLE_DIR="$PWD/oracle-output" bash verify-torch-fix.sh native
```

This is an opt-in experiment; it does not change upstream or your checkout. The unpatched default validation remains the authoritative characterization.

**Historical v0.4.0 local Linux VM results:** 102/102 roots, 4,096 seeded cases, clean check and lint. The isolated proposed BloodTorch repair also passed 102/102 roots and 4,096 seeded cases; four Python harness unit tests passed. CUDA refusal was verified on this CPU-only machine. **Native Apple Silicon:** 98/98 expanded roots passed both with unmodified pinned sources (6.38 s) and with the isolated proposed repair (5.91 s); clean check and zero lint findings. The unmodified run includes known-divergence characterization; the repaired run checks correct loss. User-reported physical Mac, Blood 0.0.28 / Apple Clang 21.0.0. [Hosted v0.4 CI](https://github.com/YashwanthNarayan/blood-mlcheck/actions/runs/52922048512) passed all four jobs, with oracle and repair comparisons on Ubuntu only. PyTorch CPU-to-Metal FP32 parity passed on the physical Mac. Actual Blood GPU execution remains pending. See V0.4-VERIFICATION.md.

## Original v0.3.0 baseline and workflows
An experimental, engine-neutral ML conformance package in Blood. This release
includes separately authored adapter packages for real upstream BloodSpark
and BloodTorch training engines; the core has no third-party package dependency.
It is not an official Blood package and is not production-ready.

## Validate

Requires Blood 0.0.28. Native compilation additionally requires Clang 16+
(and any native requirements of the upstream engines).

```bash
bash validate.sh core vm          # self-contained
MLCHECK_SEEDS=1024 bash validate.sh integration vm   # fetch two pinned repos
bash validate.sh core native      # needs Clang; excludes Tape-based test roots
bash validate.sh integration native
```

Set BLOOD_BIN to the absolute Blood executable if it is not on PATH. Integration
fetches Git commits into a temporary directory, copies only the required source
files, excludes upstream tests and test-only dependencies, and deletes the
temporary directory at exit. Requires Git and Python 3 for the temporary manifests.
If Git access is unavailable, set MLCHECK_SPARK_SOURCE and MLCHECK_TORCH_SOURCE
to independently obtained, pinned source trees with the original repository
layout. That local-source path was tested; the Git download path was not tested
here because Git rejected the environment's certificate chain. Git fetching was verified on macOS in v0.2.0 and v0.3.0. Keep TLS enabled.
No upstream third-party source files or binaries are distributed in this repository.

## Historical v0.3 baseline results

- 57 test roots passed on Blood v0.0.28 Linux VM (43 core, 14 adapter tests; one characterizes a known upstream divergence).
- 4 seeded roots, 1,024 seeds each: 4,096 cases, 2,048 across real upstream engines.
- Source checks passed; lint reports zero findings in our own packages.
- External training traces include actual forward, mean MSE, reverse-mode
  gradient and real SGD parameter updates.
- Both external engines pass ordinary matrix multiplication, broadcast, reduction, and cross entropy fixtures, plus 11 exact-integer tile-boundary multiplication cases each. A large equal-logit input exposes an actual BloodTorch FP32 cross-entropy cancellation divergence; BloodSpark FP64 passes that fixture.
- BloodSpark FP64 cross entropy backward passes independent finite differences.
- BloodTorch FP32 Adam and positive-momentum SGD compare optimizer snapshots.
- Reference checkpoint words round-trip bit-for-bit and preserve subsequent
  update results. This is not a disk checkpoint implementation or a guarantee
  that either external framework's native checkpoint format works.
- Both adapters agree across five repeated executions of the same fixture
  (zero numerical tolerance, not a bitwise test of signed zeros).
- v0.3.0 also passed 53/53 non-seeded native ARM64 macOS tests, with zero lint findings. Hosted CI subsequently passed; actual Blood GPU execution remains pending. No performance benchmarks or GPU claims are made.

## Layout

- mlcheck/: portable core, tests, architecture history
- adapters/spark/: adapter for BloodSpark commit 63490acdc23c0e99bac8cf8aa87589d7ae541046
- adapters/torch/: adapter for BloodTorch commit 63ac3f7127c3d1bcff22587ac282985673de2a7b
- validate.sh: reproducible local verification runner
- oracle/: independent PyTorch reference and optional device parity harness
- verify-torch-fix.sh: opt-in isolated candidate repair experiment
- V0.4-VERIFICATION.md: consolidated v0.4 verification evidence
- VERIFICATION.txt and CORE-VERIFICATION.txt: actual observed logs
- UPSTREAM-PROPOSAL.md: draft (not posted)
- HARDWARE-VALIDATION.md: next hardware acceptance gates
- UPSTREAM-BUG-REPORT.md: reproducible BloodTorch issue and proposed fix ([reported upstream](https://github.com/adeerkhan/bloodTorch/issues/1))
- PATCH-EXPERIMENT.txt: isolated repaired-source VM results (55-test pre-boundary suite)
- MACOS-V0.2-RESULTS.md and MACOS-V0.3-RESULTS.md: macOS validation results
- .github/workflows/validation.yml: CI matrix with pinned toolchain SHA256s

Sources:
https://github.com/gl00mt1t4n/bloodspark/tree/63490acdc23c0e99bac8cf8aa87589d7ae541046
https://github.com/adeerkhan/bloodTorch/tree/63ac3f7127c3d1bcff22587ac282985673de2a7b

FP32 adapters widen returned values to FP64 for comparison; the tolerances are
fixture-specific, not a universally safe policy. Backend-specific errors are
currently normalized to BackendFailure. The core checks rank-two dense FP64
matrices and explicit state transitions, not general tensor or training graphs.

## License

MIT for MLCheck code and documentation. External engines are independently maintained, retrieved at pinned revisions during integration validation, and remain under their respective terms. MLCheck is unaffiliated with Anomaly, BloodSpark, and BloodTorch.
