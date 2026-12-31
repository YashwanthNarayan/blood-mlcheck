# macOS ARM64 native validation (v0.3.0)

User-supplied terminal result for the pinned framework integrations.

- Blood 0.0.28 (#43475fb3, store vintage #b6a0044a)
- Apple clang version 21.0.0 (clang-2100.0.123.102)
- Target: arm64-apple-darwin25.6.0
- BloodSpark revision 63490acdc23c0e99bac8cf8aa87589d7ae541046
- BloodTorch revision 63ac3f7127c3d1bcff22587ac282985673de2a7b

```text
$ bash validate.sh integration native
ok listed=0 picked=53 executed=53 passed=53 failed=0 skipped=0 refused=0
ok: check
ok: 0 lint findings
```

Four seeded roots are excluded from native validation by the runner. The
characterization test detecting incorrect cross entropy at the pinned BloodTorch
revision is included among the passing native tests. The proposed upstream fix
has been validated only in an isolated Linux VM experiment.
