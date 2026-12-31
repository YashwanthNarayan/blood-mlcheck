# mlcheck

Experimental Blood-native ML training conformance library, v0.3.0.

**Status:** working standalone prototype targeting Blood 0.0.28. Not an official Blood package or a general ML framework.

## Why

A training backend should be able to demonstrate that its forward pass, scalar loss,
backward pass and parameter update agree with an independently defined reference.
This package supplies the initial contracts and tests without choosing a tensor
layout, allocator, autograd library, GPU, or optimizer implementation for consumers.
It is designed to complement existing ML engines.

## Run

With Blood 0.0.28 installed, in this directory:

```sh
blood test --engine vm
blood test --engine vm --seeds 0:128
blood check
blood lint
```

The explicit seeded sweep runs only the seeded roots. Run both test commands.
Native tests require Clang 16+; v0.3.0 passed native macOS ARM64 tests.

## Contents

- `compare.blood`: finite-only array comparisons, absolute/relative tolerance,
  deterministic first mismatch witness.
- `gradient.blood`: service-based scalar objective contract and central-difference
  FP64 gradient verification.
- `training.blood`: independent row-major linear regression, mean MSE and SGD
  reference; training trace comparison.
- `conformance_tests.blood`: known answers, independent column-oriented trainer,
  negative controls, malformed inputs, seeded cases, linear convergence.
- `neural_tests.blood`: nonlinear two-hidden-unit XOR network, manually implemented
  backpropagation, gradient verification and convergence. This is a demonstration,
  not a general neural network API.
- `kernels.blood`: rank-two matmul, row broadcast/reduction, cross-entropy.
- `optimizers.blood`: explicit momentum and Adam state transitions.
- `checkpoint.blood`: versioned in-memory optimizer state words.
- `repeatability.blood`: separate reference and same-backend tolerances.
- `advanced_tests.blood`: known answers, mutations, checkpoint resume.
- `ARCHITECTURE.md`: research rationale, semantics, limits and roadmap.
- See the bundle root for the current verification logs.

## Extension model

Implement the `Objective` service to expose a deterministic scalar loss and a
candidate gradient as FP64 values. Use `provide { YourLayer }` at the test root
and invoke `gradcheck`. For the first linear regression contract, implement
`Trainer.step`, which returns predictions, mean loss, gradients and updated
parameters. Use `check_step` and inspect its report.

Example implementation and wiring: see `ColumnTrainer` and `TinyNetwork` in tests.
All production code is plain Blood with no extra package dependencies and `caps: []`.

## Important limitations

FP64 core references, smooth deterministic scalar objectives, small well-conditioned inputs, rank-two dense kernels, one mean-MSE SGD trace, momentum and Adam state transitions, and in-memory checkpoint fixtures. External adapters live outside this core; no general N-D tensor, GPU execution, disk serialization, or distributed training. A passing comparison is evidence within these tested
cases and tolerances, not a formal correctness proof or reproducibility guarantee.
