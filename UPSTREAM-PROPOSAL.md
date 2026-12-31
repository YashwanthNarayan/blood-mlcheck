# Submitted proposal: Reusable numerical conformance contracts for ML packages

Status: submitted as [anomalyco/blood#13630](https://github.com/anomalyco/blood/issues/13630); maintainer review pending. The posted issue is the authoritative submission. Feature request, not a compiler bug or a proposed patch. Searched official open and closed issues for ML conformance / gradient verification; related broader ML-stack issue #11765 is distinct.

## Problem

On Blood 0.0.28 (Linux x86_64 VM and macOS ARM64 native), ML package authors can test models and kernels within their own projects. There is not an agreed way to run the same numerical correctness checks against different training engines. A test can agree on probabilities but silently compute an incorrect loss, or produce an incorrect gradient or parameter update. This makes it difficult for users to compare results across independently maintained engines and future device backends.

## Proposed behavior

Provide a supported, reusable way for ML package authors to compare deterministic numerical fixtures across implementations: forward values, loss, gradients, chained optimizer updates, matrix products, and repeatability. Users should be able to select explicit precision/tolerances, distinguish an unsupported backend from a numerical mismatch, and see the earliest divergent stage and expected/actual values in test output. This should be useful even without a first-class ML training framework.

## Alternatives

Each project can maintain its own fixtures, or use an independent numeric oracle outside Blood. These work but require duplicated setup and make results less directly comparable. An independent prototype demonstrates feasibility: 102 VM test roots and 4,096 seeded cases, 98 native macOS roots; a real cross-entropy discrepancy was confirmed and isolated. PyTorch CPU/MPS FP32 parity was exercised separately, not Blood GPU execution. The request is for reusable user-visible contracts, not adoption of a particular implementation or external patch.

Related: #11765 addresses a full ML stack; the proposed capability is independent of the choice of training engine.
