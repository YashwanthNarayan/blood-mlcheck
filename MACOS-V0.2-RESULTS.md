# User-reported macOS v0.2.0 validation (2026-12-30)

User supplied terminal output from Apple Silicon:
- Blood 0.0.28, compiler #43475fb3, store #b6a0044a.
- Apple clang 21.0.0, arm64-apple-darwin25.6.0.
- Core native 31/31 passed, check passed, lint zero findings.
- Integration native 39/39 passed, using the exact upstream pinned revisions.
- Integration VM 43/43 passed; 4 seeded roots with 128 cases each.
- Expanded stress campaign: 4 seeded roots with 1,024 cases each (4,096
  total executions); all passed, check passed, lint zero findings.
- These runs were for v0.2.0, not v0.3.0. v0.3.0 needs fresh macOS tests.
