# Draft — proposal for shared ML conformance contracts in Blood

Status: draft; not submitted.

Would the maintainers be interested in a small standalone ML conformance package
or integration with pkg/verify / the proposed ML package?

The problem: community ML frameworks already implement tensors, autograd,
optimizers and their own tests, but shared test contracts could help compare
independent implementations as the language and GPU backends evolve. This
project is not another training framework and does not require compiler changes.

The prototype provides an independent scalar reference, explicit tolerance
policy, finite-difference checks, deterministic generated test cases, forward /
loss / gradient / update witnesses, dense matrix kernels, momentum and Adam
state checks, and same-backend repeatability. The core has no external package
dependencies; adapter packages are separate.

Evidence from Blood v0.0.28 VM (one characterization test explicitly detects a known mismatch): 57 test roots pass, 4,096 seeded executions
pass across four seeded roots (2,048 in the two upstream engines), check and
project lint clean. BloodSpark FP64 and BloodTorch FP32 real training paths
both pass the same linear regression step contract. Their kernel contracts
pass and BloodTorch's optimizer states are checked. The v0.3.0 bundle passed 53 native macOS ARM64 test roots. GPU verification and actual upstream checkpoint formats remain unvalidated. The new adversarial fixture characterizes a real FP32 BloodTorch cross-entropy cancellation at the pinned revision, with a validated candidate repair in an isolated VM experiment. It is reported at https://github.com/adeerkhan/bloodTorch/issues/1; upstream acceptance is pending. No speedup is claimed.

I'd appreciate feedback on:
- Whether this overlaps with planned pkg/ml or pkg/verify work.
- Whether a small optional package or a common fixture convention is preferred.
- Which core contracts are worth stabilizing and what adoption evidence is needed.

References: Blood ML idea #11765, existing BloodSpark and BloodTorch source
repositories, with their pinned refs in the bundle README. No external
framework source is bundled.
