# Background-safe reliability fixes and performance preparation

October 16, 2026, starting from `8d5ecf37`. Mac app/lab scope. The user authorized work that can run alongside other computer activity. All tests run sequentially at reduced CPU priority. No native build, model load, GPU test, provisioning, package install, large download, model hash scan, service change or power-mode change was performed.

## Implemented reliability changes

- **D3, helper-verifier lease and cleanup:** the parent leaves the exclusive model lease to `run.py`. The verifier defaults to a printed plan; `--run` is required to start it. Child references are published before termination can unwind. Both the launcher and integration checker have owned, bounded cleanup. Readiness failures still discover the owned runtime; failed postflight saves a failed receipt and retains the original error. Passing status follows cleanup and resource checks.
- **D4, Q2 comparison:** require observed model identity, bound engine artifacts, clean pinned sources, full planned workloads and finite positive measurements. Check emitted tokens against the recorded native count and compare published rates with their timing evidence. Both launches of an engine must use the same identity.
- **D5, tuning coverage:** require the synthetic 512/2,048 workloads, one code and one prose workload, each declared repetition, and both cached-history budgets including excluded warmups. Reject extras, duplicate repeats and missing cohorts, even when every arm omitted the same cohort.
- **D6, comparison acceptance:** Q2 and tuning now share complete resource and answer-check validation. Require a healthy monitor, prelaunch baseline, live samples, clean child exit, normal pressure and exactly zero new swap. Require the exact basic/extended/cached answer-check inventory and normal-EOS checks. Their future launch settings request a quiet host, continuous normal-pressure observation and a 1 GiB running floor. Historical receipts missing this evidence are preserved and cannot establish a new adoption decision.
- **D7, Q2 proof binding:** schema-2 proofs hash the operation tester before and after checking, reverify the engine, and require both Q2 and Q4 check groups with valid counts and resource evidence. The comparison consumes only an exact matching proof and rechecks artifacts before each future launch. Cancellation records rejection and reaps the owned synthetic-test child.

The initial receipt fixtures reproduced 45 accepted-invalid cases and four missing-field exceptions across the new subtests. They now pass. A later full-inventory run caught a cleanup change that rejected a killed launcher before copying its available memory evidence; collection now retains that evidence before rejecting the exit. The failed run remains in ignored local evidence. These fixtures do not establish physical GPU correctness or a new model speed.

## N15 sampling preparation

`scripts/qualification_sampling.py` is a pure JSON analyzer for a **prospective** three-round A/B/B/A protocol per app. It requires three distinct round IDs, complete workloads, exact output parity and passing quality across every round. First exposure has six independent launches per arm; replay uses each launch's median. It reports median changes alongside every wall-time sample, maximum latency and slow-reply counts. A single slow reply remains visible without setting the six-launch median.

This analyzer deliberately cannot return `qualified: true`. It is not connected to automatic adoption or the existing launchers. A future test must freeze a complete acceptance rule covering latency tails, lifecycle, memory and independent confirmation before collecting data. The October 14 N15 rejection and its original rule remain unchanged. No old raw measurements were rescored.

## Separate prefetch candidate

[The candidate patch](prefetch-cold-only.patch) applies **on top of the existing `m5-advise` source**, not the baseline or the kept engine. [CANDIDATE.json](CANDIDATE.json) records the parent patch identity, source hashes before/after and candidate patch hash. A read-only `git apply --check` passed on that source. No vendor file was edited and no engine manifest, native receipt or app profile was changed.

With a future scratch build and `GGML_M5_LAB_ADVISE_COLD_ONLY=1`, the patch checks residency after the existing page alignment/256 MiB cap. It coalesces only nonresident page runs for the existing advice calls. A failed residency query retains its original span. It keeps no permanent residency cache: eviction after the query follows the ordinary demand-fault path. Disabled behavior uses the original spans. Additional trace records expose filter cost, errors and requested/advised pages.

**Status: uncompiled and unmeasured.** Residency queries and fragmented advice calls may cost more than they save. Before any model trial: build in a separate clone; test all-warm/all-missing/mixed residency, failed queries, alignment/end-of-file/caps, unchanged disabled behavior and both advice modes. Then compare first exposure and warm replay with tracing off, fresh controls, complete output checks and zero new swap. Do not combine it with N15, a loader change or another prefetch strategy.

## Code investigation and next instrumentation

- **Router:** `src/llama-graph.cpp`'s `build_moe_ffn` includes the logits projection, gating, optional selection bias, expert selection and weight processing. The earlier 42.4 ms figure describes a whole timed segment, not the cost of any one dispatch. Next, attribute those existing operations while preserving normal fusion; measure tracing overhead separately before proposing a kernel change.
- **N15 first draft:** `common/speculative.cpp` defers helper processing only for chunks with no output, copies target rows into owned batches, and flushes the pending helper before drafting. The final output-bearing chunk follows the immediate path. These are instrumentation sites; source reading does not establish which causes the measured 2–3 ms penalty. No ordering/state change was prepared on that assumption.
- **N07 checkpoint copies:** `server-context.cpp::create_checkpoint` saves target and helper state with `PARTIAL_ONLY`, plus speculative state. Measure those three byte counts separately before omitting anything. Retain regenerate/edit/cancel/restore coverage and account for N06's checkpoint-memory findings.

## Setup and documentation review

The documented default chain reaches baseline, derived/shared/packed helper, MMA and `m5-small-stack`. Provisioning uses the two hash-frozen locks, checks source/Python prerequisites, and records external native libraries in new receipts. This was a source/documentation review, not execution of that chain. Fresh-directory builds, helper-hash reproduction and a new host's dependencies remain unverified.

The README now dates current preparation separately from measured speeds, links this report and documents the helper verifier's explicit `--run`. The recreation recipe's SSD status now distinguishes the measured N02 diagnostic from this uncompiled follow-up. The historical B− audit remains historical; there is no new grade.

## Validation

- Local validation passes 604 native/network-denying offline tests, 32 separate process/socket checks and 46 browser tests, plus browser lint and Python lint/format/types. Coverage passes for 40 modules; every previous floor is preserved or raised (total floors: 94% lines, 88% branches). Exported-source validation is recorded in the final verification for this commit.
- The new validator, helper verifier and prospective sampling analyzer join the maintained lint/type/coverage scope. The helper termination fixture is separate from the offline inventory and is wired into CI.
- Hosted CI/Sonar, fresh provisioning, native candidate compilation, GPU correctness and model qualification were not run in this background pass. There is no new TPS or latency claim.
