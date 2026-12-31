# Blood MLCheck v0.3.0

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

## Verified results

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
- v0.3.0 also passed 53/53 non-seeded native ARM64 macOS tests, with zero lint findings. Hosted CI and actual GPU execution remain pending. No performance benchmarks or GPU claims are made.

## Layout

- mlcheck/: portable core, tests, architecture history
- adapters/spark/: adapter for BloodSpark commit 63490acdc23c0e99bac8cf8aa87589d7ae541046
- adapters/torch/: adapter for BloodTorch commit 63ac3f7127c3d1bcff22587ac282985673de2a7b
- validate.sh: reproducible local verification runner
- VERIFICATION.txt and CORE-VERIFICATION.txt: actual observed logs
- UPSTREAM-PROPOSAL.md: draft (not posted)
- HARDWARE-VALIDATION.md: next hardware acceptance gates
- UPSTREAM-BUG-REPORT.md: reproducible BloodTorch issue and proposed fix ([reported upstream](https://github.com/adeerkhan/bloodTorch/issues/1))
- PATCH-EXPERIMENT.txt: isolated repaired-source VM results (55-test pre-boundary suite)
- MACOS-V0.2-RESULTS.md and MACOS-V0.3-RESULTS.md: macOS validation results
- .github/workflows/validation.yml: CI matrix with pinned toolchain SHA256s (initial hosted validation pending)

Sources:
https://github.com/gl00mt1t4n/bloodspark/tree/63490acdc23c0e99bac8cf8aa87589d7ae541046
https://github.com/adeerkhan/bloodTorch/tree/63ac3f7127c3d1bcff22587ac282985673de2a7b

FP32 adapters widen returned values to FP64 for comparison; the tolerances are
fixture-specific, not a universally safe policy. Backend-specific errors are
currently normalized to BackendFailure. The core checks rank-two dense FP64
matrices and explicit state transitions, not general tensor or training graphs.

## License

MIT for MLCheck code and documentation. External engines are independently maintained, retrieved at pinned revisions during integration validation, and remain under their respective terms. MLCheck is unaffiliated with Anomaly, BloodSpark, and BloodTorch.
