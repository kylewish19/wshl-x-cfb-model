# WSHL_X College Football

**Start with [HANDOFF.md](HANDOFF.md) for the current state.** The notes below are from November 28.

Recovered original v0.2.0 project; production models remain frozen. This repository is public. Original historical archives, fitted artifacts, and wager ledgers are intentionally kept in the separate local recovery backup.

## November 28, 2026 checkpoint

- Original targets: home margin (including moneyline), total points, team offensive yards.
- Original training seasons: 2014–2025. Latest recovered frozen slate: September 5, 2026.
- Joint-score residual and Ridge challengers are research-only; neither was promoted.
- Stage A odds-free forecasts, Stage B FanDuel-only pricing, 10,000 simulations, chronological validation, and original quality gates remain in force.
- 2026 data recovery and isolated shadow retraining are pending. No new prospective picks or model promotion.

## Restore and run

Upload the exact recovered `cfb-source-2026-11-28.zip` at the repository root. SHA-256: `3d7eb8d6a795bc6cf056739935af2e4e75b3c59b4faffac6c344c5e15864ec53` (verify against workflow's authoritative checksum). The workflow will verify the ZIP, install dependencies, run tests, pin the upstream data commit, retrieve the 2014–2026 source data, and train isolated shadow models. Review coverage and test output before promotion. No betting records or predictions are changed by the workflow.

The cutoff is exclusive; default is 2026-11-28T05:00:00Z (midnight Eastern). The 500-game floor is a provisional sanity check, not independently verified coverage. Reconcile all recovered finals before using any new model.
