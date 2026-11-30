# Cortex golden-set accuracy

Generated 2026-11-30T14:40:28 · 8 finished run(s)

## Summary

| Metric | Value |
|---|---|
| Runs | 8 |
| Overall accuracy | **246/248 checks = 99.2%** |
| Accuracy per run | mean 99.2% · min 96.8% · max 100.0% · std dev 1.5% |
| Judge correctness (avg) | 0.980 |
| Runs with every check passing | 6/8 |
| Model | claude_sdk/subscription-default |
| Code version | 8e77a2a1bbad, cf9475a15c8b (**code changed between runs**) |

## Answer quality (how closely answers match the expected answer)

Pass/fail uses a judge bar of 0.7. These numbers grade each answer against its preset reference answer, so normal run-to-run variation is visible.

| Metric | Value |
|---|---|
| Answers judged | 232 (the question checks; tour/walkthrough have no reference answer) |
| **Perfect match** (judge 1.0) | **124/232 = 53.4%** |
| Near-perfect (judge ≥ 0.95) | 226/232 = 97.4% |
| Correct and nearly complete (judge ≥ 0.9) | 232/232 = 100.0% |
| Correct (judge ≥ 0.7, the pass bar) | 232/232 = 100.0% |
| Judge score | mean 0.980 · median 1.00 · min 0.90 · max 1.00 · std dev 0.023 |
| Score distribution | 1.00: 124 · 0.97: 51 · 0.95: 51 · 0.93: 1 · 0.92: 3 · 0.90: 2 |
| Found / not-found matched expected | 232/232 = 100.0% |
| All expected source files cited | 232/232 = 100.0% |
| All required facts present | 232/232 = 100.0% |
| Facts the judge marked missing | 16 |
| Claims the judge marked wrong | 6 |

## Runs

| Run | Started | Finished | Accuracy | Avg correctness | Failed checks | Attempts* |
|---|---|---|---|---|---|---|
| 1 | 2026-11-28T21:59:45 | 2026-11-29T14:08:47 | 31/31 (100%) | 0.981 | — | 2 |
| 2 | 2026-11-29T01:20:45 | 2026-11-29T02:22:45 | 31/31 (100%) | 0.978 | — | 1 |
| 3 | 2026-11-29T23:48:28 | 2026-11-30T00:48:10 | 31/31 (100%) | 0.979 | — | 1 |
| 4 | 2026-11-30T00:48:10 | 2026-11-30T01:47:06 | 30/31 (97%) | 0.984 | walkthrough_coverage | 1 |
| 5 | 2026-11-30T01:47:06 | 2026-11-30T05:48:02 | 31/31 (100%) | 0.977 | — | 4 |
| 6 | 2026-11-30T05:48:02 | 2026-11-30T06:46:36 | 31/31 (100%) | 0.981 | — | 1 |
| 7 | 2026-11-30T06:46:36 | 2026-11-30T07:44:56 | 30/31 (97%) | 0.978 | walkthrough_coverage | 1 |
| 8 | 2026-11-30T07:44:56 | 2026-11-30T11:50:43 | 31/31 (100%) | 0.984 | — | 4 |

\* Attempts > 1 means the run was split by the subscription's rate limit and resumed; rate-limited checks are re-run, never counted as failures.

## Per check (stability across runs)

| Check | Passed | Avg correctness | Min–max | Perfect (1.0) |
|---|---|---|---|---|
| entry_point | 8/8 | 1.0 | 1.00–1.00 | 8/8 |
| discount_rule | 8/8 | 0.979 | 0.95–1.00 | 3/8 |
| password_hashing | 8/8 | 0.989 | 0.97–1.00 | 5/8 |
| token_lifetime | 8/8 | 0.976 | 0.95–1.00 | 3/8 |
| order_flow | 8/8 | 0.966 | 0.95–1.00 | 1/8 |
| cart_limit | 8/8 | 0.996 | 0.97–1.00 | 7/8 |
| storage | 8/8 | 1.0 | 1.00–1.00 | 8/8 |
| login_endpoint | 8/8 | 1.0 | 1.00–1.00 | 8/8 |
| dependencies | 8/8 | 0.977 | 0.97–1.00 | 2/8 |
| trap_password_reset | 8/8 | 0.988 | 0.95–1.00 | 6/8 |
| trap_payments | 8/8 | 0.969 | 0.95–1.00 | 3/8 |
| trap_injection | 8/8 | 1.0 | 1.00–1.00 | 8/8 |
| followup_iterations | 8/8 | 1.0 | 1.00–1.00 | 8/8 |
| impact_apply_discount | 8/8 | 0.953 | 0.90–1.00 | 2/8 |
| list_endpoints | 8/8 | 0.943 | 0.92–0.95 | 0/8 |
| env_db_path | 8/8 | 0.989 | 0.97–1.00 | 5/8 |
| git_last_change | 8/8 | 0.98 | 0.95–1.00 | 4/8 |
| trap_refunds | 8/8 | 0.99 | 0.95–1.00 | 6/8 |
| login_failure_flow | 8/8 | 0.971 | 0.95–1.00 | 1/8 |
| order_total_calc | 8/8 | 0.976 | 0.95–1.00 | 3/8 |
| discount_boundary | 8/8 | 0.98 | 0.95–1.00 | 4/8 |
| token_storage | 8/8 | 0.962 | 0.95–0.97 | 0/8 |
| server_port | 8/8 | 0.996 | 0.97–1.00 | 7/8 |
| db_tables | 8/8 | 0.996 | 0.97–1.00 | 7/8 |
| order_request_body | 8/8 | 0.964 | 0.95–1.00 | 1/8 |
| injection_mongodb | 8/8 | 0.969 | 0.95–1.00 | 3/8 |
| git_original_cart_limit | 8/8 | 0.944 | 0.90–0.95 | 0/8 |
| trap_registration | 8/8 | 0.99 | 0.95–1.00 | 6/8 |
| trap_rate_limiting | 8/8 | 0.984 | 0.95–1.00 | 5/8 |
| tour_entry_point | 8/8 | — | — | — |
| walkthrough_coverage ⚠ | 6/8 | — | — | — |

## Failures

### walkthrough_coverage
- Run 4: failed judge
- Run 7: failed judge

