# BloodTorch cross-entropy cancellation with exactly equal FP32 logits
Reported at https://github.com/adeerkhan/bloodTorch/issues/1. Confirmed by v0.3.0 characterization on native macOS.

## Environment
BloodTorch commit: 63ac3f7127c3d1bcff22587ac282985673de2a7b.
Blood 0.0.28 compiler #de7e0ab5, store #b6a0044a, Linux x86_64 VM.
Also reproduced on Blood 0.0.28 native macOS ARM64 (#43475fb3, store #b6a0044a, Apple Clang 21.0.0). No changes to upstream source during the initial reproduction.

## Minimal reproduction
A test in the torch package (adapted from the independent MLCheck fixture):

```blood
namespace torch

test "equal large logits must have nonzero cross entropy" {
    let probs = Vec.filled(2, 0.0f32)
    let loss = cross_entropy_f32(
        [16777216.0f32, 16777216.0f32], [0u64], mut probs, 1, 2)?
    assert probs[0] == 0.5f32 && probs[1] == 0.5f32
    assert (loss - 0.6931471805599453f32).abs() < 0.00001f32
}
```

The characterization test in MLCheck v0.3.0 calls the same upstream function
directly and asserts the observed incorrect value (0.0). The minimal failing
test above is the desired-correctness form, not the characterization form.

Expected loss: ln(2) = 0.6931471805599453 (approximately 0.69314718 in FP32).
Observed loss: 0.0; probabilities [0.5, 0.5].
Both input logits are exactly representable FP32 numbers.

## Suspected cause
The implementation combines the row maximum with log(sum shifted exponentials)
before subtracting the target logit. At 2^24, adding ln(2) to the maximum rounds
away the logarithmic term. Subtracting the target afterward yields zero.

Source: https://github.com/adeerkhan/bloodTorch/blob/63ac3f7127c3d1bcff22587ac282985673de2a7b/torch/tensor.blood#L406-L409

## Proposed change
Compute the difference of max and target first, then add the log of the
shifted exponential sum:

```blood
total += (mx - logits[base + t]) + std.f32.ln(sum)
```

An isolated copy of the pinned source with this one-line change passed the
correctness-form checker and the direct API assertion. A full VM integration
run of the then-current 55 test roots plus 512 seeded cases also passed with
that patch. See PATCH-EXPERIMENT.txt. The actual adapter bundle uses unmodified
upstream sources and detects the divergence; it does not automatically apply
the repair. The native characterization passed; the proposed repair itself remains VM-only.

This fixes the observed cancellation case; it does not establish correctness
for all possible logits or reductions. No claim of a first-in-history
discovery is made.
