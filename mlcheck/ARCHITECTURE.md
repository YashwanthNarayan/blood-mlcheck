# v0.3 update

Added adversarial numerical and stage mutation checks; fixed a finite-mean cross entropy reference overflow; detected BloodTorch's FP32 large-logit cancellation through both adapter and direct upstream API; added exact kernel tile-boundary campaigns and prepared checksum-pinned CI. See root README for actual results and the upstream bug report. GPU support remains unimplemented.

# v0.2 update

The original v0.1 architecture and research rationale follows as historical context. See the bundle README for verified v0.2 status. Phase 2 now has real BloodSpark FP64 and BloodTorch FP32 adapters. Phase 3 includes rank-two dense kernels, stable cross entropy, explicit momentum/Adam state and an in-memory versioned checkpoint contract. Phase 4 has repeatability checks and a hardware plan but no native/GPU test execution. Phase 5 has an unsent discussion draft. Both upstream adapters depend on the core, not vice versa.

# Architecture and research decision — 2026-12-30

## Objective

Create an adoption-friendly piece of ML infrastructure for Blood, not another
competing end-to-end deep learning framework. Anomaly's maintainers decide
whether this merits an official package; this prototype is independent.

## Findings and design alternatives

Blood's language is pre-alpha and its package ecosystem is evolving. The
existing pkg/ml proposal (#11765) and community engines (Bloodspark, BloodTorch,
Hemera, HemaTrain and others) make another full tensor/autograd stack a higher
duplication risk. Some engines already have their own gradient checks and
determinism tests; these are not novel individually. The opening is a shared
contract across engines. The review was not an exhaustive ecosystem survey.

| Approach | Advantages | Risks | Decision |
|---|---|---|---|
| Full PyTorch-like engine | Directly trains models | Duplicates existing engines and needs large maintenance | Not first |
| Compiler autodiff | Could eventually benefit every program | Changes compiler semantics and ownership; requires maintainer alignment | Separate RFC later |
| GPU training runtime | Potential high throughput | Depends on evolving compiler/backends, devices, benchmarks | Defer |
| Shared training conformance | Small, composable; portable; reveals regressions | Requires independent adapters and fixtures to demonstrate adoption value | Build first |

This prioritization is qualitative, not measured maintainer preferences.

## Research references

- Blood source, releases and language documentation:
  https://github.com/anomalyco/blood
  https://github.com/anomalyco/blood/releases/tag/v0.0.28
- Existing ML package RFC: https://github.com/anomalyco/blood/issues/11765
- GPU work in progress: https://github.com/anomalyco/blood/pull/11844
  https://github.com/anomalyco/blood/pull/11929
  https://github.com/anomalyco/blood/pull/11930
  https://github.com/anomalyco/blood/pull/11931
- Blood packages reviewed: pkg/blas, pkg/verify; use the toolchain's
  `blood guide testing`, `blood guide effects`, `blood map`.
- ONNX backend conformance pattern:
  https://onnx.ai/onnx/repo-docs/ImplementingAnOnnxBackend.html
- PyTorch numerical gradient checking:
  https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html
- PyTorch reproducibility limitations:
  https://docs.pytorch.org/docs/stable/notes/randomness.html

## Layering

```
candidate package / engine
      | provides Objective or Trainer layer
      v
mlcheck: contract + comparator + evaluator
      |                        |
      v                        v
numerical oracle          scalar training oracle
      |                        |
      +------------+-----------+
                   v
             Blood stdlib
```

Optional adapters should live outside the core and depend on it, never the
reverse. A future backend can use existing BLAS or a GPU runtime internally.
The oracle must not depend on the candidate's kernels. The test harness uses
Blood's built-in test runner and deterministic Tape; test dependency pkg/verify
can complement this later (it was discoverable but package resolution encountered
a Git certificate-trust error in this environment). No TLS checks were disabled.

## Actual v0.1 semantics

- Absolute and relative tolerances finite and nonnegative, relative < 1.
  Finite values match iff |actual-expected| <= abs + rel*max(|actual|,|expected|)
  (computed in normalized form for large values). Nonfinite values always fail.
  Empty arrays may match; length mismatch is a distinct verdict. count is the
  number of inspected elements, index is meaningful only on element failure.
- Gradient: central differences at x +/- eps*max(1,abs(x_i)), divided by the
  actual representable span. Reject invalid perturbations and nonfinite loss
  or numerical derivative; wrong analytic length is InvalidShape. Floating-point
  cancellation and nondifferentiability remain possible.
- Linear training: nonempty BxD row-major feature matrix, B targets, D weights
  followed by scalar bias, finite data and positive finite learning rate. 
  Pred = Xw+b; MSE = sum((pred-target)^2)/B. Gradient = derivative of this
  loss (including bias); updated parameters = original - rate * gradient.
  No momentum, weight decay or stochastic state. Only compare candidate to
  reference at identical inputs. Skip neither loss nor gradient silently.
- Error enum means the requested evaluation could not be performed; a mismatch
  is a report, not a thrown error. Reports identify the first failing stage,
  but do not prove that this is the root cause.
- Test results are specific to toolchain v0.0.28, VM, current fixture ranges.
  No performance benefit or correctness theorem is claimed.

## Roadmap / gates

1. **Done:** FP64 finite comparison, scalar objective contract, linear SGD trace,
   independently structured candidate and deliberate errors; tiny XOR training.
2. **Next:** integrate *two real* external engines using separate adapter packages
   with pinned versions; define canonical row-major tensor fixtures and explicit
   shape/dtype/reduction rules. Require mutation detection and real engine results.
3. Add matmul, broadcasting and reductions; composite differentiation tests,
   stable cross-entropy; FP32 policies and failure boundary fixtures. Add stateful
   SGD with momentum and Adam (step/state/bias correction), checkpoint/resume
   contracts and seeded generated data. Avoid shared oracle implementation.
4. Run VM/native CPU plus GPU only where supported; track compiler/device versions,
   reduction order and numerical tolerances. Compare against high-precision
   offline fixtures sourced with provenance. Validate reproducibility on same
   configuration rather than demand bitwise equality across devices.
5. Collect real bug reports or regression witnesses; propose optional
   upstream pkg/mlcheck or incorporation into pkg/verify/pkg/ml via discussion
   with maintainers. Ask what interface/ownership they prefer before proposing
   a compiler or stdlib modification.

A public project should have an agreed license and versioning policy before
publication; no repository or issue has been created yet.
