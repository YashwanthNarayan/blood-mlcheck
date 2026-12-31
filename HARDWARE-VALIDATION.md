# Hardware validation gates

## Current evidence
The Blood VM ran the core and both real pinned CPU-engine adapters. This
environment has no Clang on PATH or GPU device nodes. Native execution of v0.3.0 was validated on macOS ARM64 (53/53 test roots). Real GPU execution remains pending.

## First user-machine run (macOS)
From the extracted bundle:
1. blood --version  (expect 0.0.28 for this bundle; install that specific version if necessary)
2. xcrun clang --version
3. bash validate.sh core native 2>&1 | tee native-core.log
4. bash validate.sh integration vm 2>&1 | tee integration-vm.log
5. bash validate.sh integration native 2>&1 | tee integration-native.log

The external projects contain SIMD code targeting x86/AVX2; their native
Apple Silicon portability has not been established. Treat compilation errors
as findings, not a reason to change semantics or bypass safeguards.

## Actual GPU acceptance (future)
- Determine a supported native backend/device combination. The BloodTorch
  repository contains CUDA integration; it requires NVIDIA hardware plus
  compatible CUDA driver and NVRTC/cuBLAS. A Mac with Metal is not that device.
- On a compatible machine, write a separate adapter that allocates device
  tensors, calls actual backend operations, synchronizes, and retrieves
  output values. No host fallback can be labeled GPU verification.
- Check identical initial data for forward/mean MSE/gradient/update and
  kernels; record device, runtime, compiler, engine commit, dtype,
  tolerance, any accumulation precision and failure witness.
- Use check_repeatability with a declared same-backend tolerance, not inferred
  bitwise cross-device agreement. Repeat with deterministic and adversarial
  small cases, cancellation, overflow, and dimensions near tile boundaries.
- Verify optimizer-state restoration and actual device checkpoint mechanisms
  if exposed. Timing (if later requested) must separate transfer and compute.
- Metal adapter should wait for a usable supported Metal interface and test
  against real hardware. The existing GPU-related Blood changes were not
  relied on here.
