# Mac upstream refresh and remaining gaps

October 16, 2026 (PDT). Research snapshot: October 17, 00:09 UTC. Local starting commit: `d4808b96` on `mac-m5-lab`.

The most useful new native candidates are checkpoint reuse and a Metal HC gate fusion. MLX also provides concrete router and decode-fusion ideas, but its latest memory study does not establish a faster replacement for our 48 GiB M5 Pro. The maintained Mac adapter still lacks tool calls and the Responses API, and clean provisioning and larger-context qualification remain unfinished.

This pass used source reads, GitHub metadata/diffs and five read-only patch checks. It did not build an engine, load a model, run the GPU, install dependencies, provision a directory, scan model hashes or change a service. No performance candidate was adopted. The rankings below are recommendations; they do not silently replace the existing experiment queue or its acceptance rules.

## Exact upstream snapshot

| Repository / branch | Head examined | What changed since the October 14 review |
| --- | --- | --- |
| [Niko1221/Strata, main](https://github.com/Niko1221/Strata/commit/296b59d2f73c8f04a805df29c2fa97655adace78) | `296b59d2f73c8f04a805df29c2fa97655adace78` | No new main commit; open Mac PRs have advanced. |
| [ggml-org/llama.cpp, master](https://github.com/ggml-org/llama.cpp/commit/6420cf5dd588c68e48657a0bbd82bb3bd5ac7209) | `6420cf5dd588c68e48657a0bbd82bb3bd5ac7209` | Checkpoint, cache, loader and Metal work. |
| [jinzy0623/Strata-macOS, main](https://github.com/jinzy0623/Strata-macOS/commit/2cc4153409edb3f859187bdf10f13e34972d6ffb) | `2cc4153409edb3f859187bdf10f13e34972d6ffb` | Unchanged; this remains our API-shell pin. |
| [yibie/strata-mlx, main](https://github.com/yibie/strata-mlx/commit/1fca8253df55decab9d0bfa803bc34525fe402da) | `1fca8253df55decab9d0bfa803bc34525fe402da` | Decode fusions, table warming and revised 48 GB memory experiments. |
| [liangxiwei/Strata-for-mac, metal-mac](https://github.com/liangxiwei/Strata-for-mac/commit/9299db2833b61a8044a61c6d9017c55abb97eee4) | `9299db2833b61a8044a61c6d9017c55abb97eee4` | Unchanged. |
| [ml-explore/mlx, main](https://github.com/ml-explore/mlx/commit/b6642e604843776705b57b1eaecb6f57e519b793) | `b6642e604843776705b57b1eaecb6f57e519b793` | Runtime/docs updates; the current app has no MLX runtime dependency. |

Our native base remains llama.cpp `d81235049384534c167caea52b85a694f6103d14`, with kept `m5-small-stack` patch identity `5249164949d0757c16bdc9fa92f61a9f20859fb5fabc3254650e95024458dac0`. It runs the full Q2_0 model with the packed shared Q3 helper, MTP depth three, F16 KV, Tensor API, one slot and a 4K context. The server disables the separate RAM prompt cache (`--cache-ram 0`); ordinary same-process prefix reuse is enabled.

The review covered 74 llama.cpp commits in the pinned-base time window, recent matching PRs/issues, the relevant Mac forks and their changed source. Search results were bounded; this is not a census of every fork. Raw API responses, patches and apply-check output remain ignored under `bench/features/20261016-upstream-refresh/`. This report retains the source links, revisions and conclusions needed without those local files.

## Ranked upstream opportunities

### U01 — Reuse an existing checkpoint before serializing it again

[llama.cpp #30683](https://github.com/ggml-org/llama.cpp/pull/30683) was open at head `aea631747092bdc6422d1462cb609647b104b4a5`. It checks for an existing valid checkpoint at the same token position and memory range before copying state again. The patch passes `git apply --check` against our kept source.

This is a small, directly relevant candidate for regeneration, edited follow-ups and shared-prefix requests. It need not help a fresh forward-growing chat. Upstream timings use a different model and an NVIDIA GPU; no percentage transfers to this Mac.

Next: prepare an isolated engine with reused/created checkpoint counts, serialized bytes and elapsed time. Preserve target, helper and speculative-state ownership. Check regeneration, edits, cancellation, eviction and restores with full output/acceptance checks, including N06's state cases. Then time the uninstrumented candidate against fresh controls. Do not combine it with the larger reference-counted checkpoint proposal [#30137](https://github.com/ggml-org/llama.cpp/pull/30137), which changes overlapping code.

### U02 — Fuse the HC gate chain in Metal

[llama.cpp #30680](https://github.com/ggml-org/llama.cpp/pull/30680) was open at head `0df3a2db84655f928f1f3741d140042a364f6d18`. It combines scale, sigmoid, scale and `DSV4_HC_POST` into one dispatch, with type, layout and alias checks.

Our `src/models/qwen4exp.cpp::build_hc_combine` constructs that chain when the existing HC fusion is enabled. The kept engine has HC post support but lacks this gate-chain matcher. This is different from the earlier HC projection-matrix trials. The patch fails the read-only apply check at the existing Metal fusion changes, so it needs adaptation rather than a direct cherry-pick. Its author's M2 Ultra result is not M5 Pro/Q2 evidence.

Next: preserve eligibility/fallback checks; verify the fused math against the reference for decode batches one through eight, prompt chunks 512/1,536, tails and supported layouts. Require complete output checks and independent timing confirmation before adoption. Keep it separate from checkpoint reuse and other kernel changes.

### U03 — Attribute the router, then borrow the relevant MLX fusions

[strata-mlx #9](https://github.com/yibie/strata-mlx/pull/9), merged October 15 at head `7b9e161d84d36630a25f65518aa334a3cbd92963`, replaces a full expert sort with top-ten selection and combines several small decode operations. Its testing used a 96 GB M5 Ultra; MLX precision and layouts differ from our native path.

The top-ten idea matches selecting ten of 512 MoE experts. It is separate from W02's helper vocabulary selection and from P07. Our measured 42.4 ms router segment includes projection, gating, selection and weight processing; it does not attribute that time to sorting. First split those costs while preserving normal fusion. Port only a demonstrated bottleneck. The MLX selector's repeated maximum, lower-index tie rule, index type and shape limits need explicit native equivalents, including exceptional-value and fallback behavior. Small decode-batch results do not establish prompt-chunk benefits. Other fused paths also require full reply and draft-acceptance checks, not an assumption of identical intermediate bits.

[Parent Strata #2652](https://github.com/Niko1221/Strata/pull/2652), open at `dd7a07fb6e9aab42721cf6f161fdd20f566a0dd1`, offers a useful pattern for recording actual expert routes. Our N01 sweep used synthetic routes. A bounded, default-off histogram of active experts and reuse would connect its costs to real prompts. The parent uses a different Metal engine, so this is an instrumentation design reference, not a patch for our runtime. Score performance with tracing off.

### U04 — Observe the native process's physical footprint and compression

The [new MLX 48 GB study](https://github.com/yibie/strata-mlx/blob/1fca8253df55decab9d0bfa803bc34525fe402da/docs/wiki/experiments/e48-wired-as-48gb.md) holds 80 GiB wired on a 128 GiB M4 Max with a busy desktop. It records a 36.12 GB engine footprint and 31.34 GB compressed or swapped over the run; replay answers are about 10–15 tokens/s. This is a constrained-memory simulation with substantial competing use, not an actual quiet 48 GiB M5 Pro comparison. It does not prove MLX faster or slower than our app under matched conditions.

The useful adoption is better observation: our monitor has RSS/VMS, available memory, global swap and pressure, but no native-process compression/physical-footprint series. MLX's [memory helper](https://github.com/yibie/strata-mlx/blob/1fca8253df55decab9d0bfa803bc34525fe402da/bench/memory.py) distinguishes PID-based footprint from self-process task memory. Calling its self-process collector in the Python coordinator would measure the coordinator. Add a supported native-PID collector or native-child instrumentation, expose unavailable readings honestly, and retain all existing pressure/zero-new-swap gates. Do not reproduce the wired-memory stress experiment on this busy Mac.

### U05 — Refresh the separate parent-engine trial before comparing again

The [October 13 parent Metal trial](../20261013-parent-metal-trial/REPORT.md) tested `ed4773eb7c8f1f1531ba2bc70e0e1987de2661af`. Current parent main is eleven commits later, despite being unchanged since the October 14 audit. In particular, [commit 5ce9994](https://github.com/Niko1221/Strata/commit/5ce999455b302722abec1900b85d3c9c604e83e8) adjusts a GDN launch limit, checks pipeline thread limits and fixes a macOS Metal-header build incompatibility. These are concrete portability fixes for that engine.

Update the isolated trial pin before any future parent comparison. Its streaming layout, precision and lack of MTP in the previous trial remain different from the resident kept engine. Historical timings do not qualify current parent main, and its open streaming/cache PRs do not establish bugs or improvements in our llama.cpp path. A whole-engine replacement is a separate project.

## Missing Mac capabilities and validation

| ID | Current gap and evidence | Concrete next deliverable |
| --- | --- | --- |
| G01 | **Tool calls and Responses API.** `scripts/native_backend.py::NativeTemplate.render` rejects tools; the pinned Mac shell exposes chat/messages, not `/v1/responses`. The inherited parent server already has more API features, but it is not the maintained Mac adapter. | Add text tool-call and Responses protocol support in the Mac path, starting with mock lifecycle/streaming/error checks, followed by actual model/tool-call acceptance. An unchanged shell pin alone cannot supply this. |
| G02 | **Fresh-directory recreation.** The source provisioning chain is documented, but a clean directory has not reproduced the default engine/helper chain. Existing local artifacts are not that proof. | Recreate the frozen default from a clean source export, verify external libraries, helper identities and launch behavior, then record a receipt. This needs a separate build window. |
| G03 | **Larger useful context.** Long Documents uses 1,536-token processing chunks and still a 4K total context budget. There is no qualified everyday 8K profile. | Test an isolated 8K profile for full-budget retrieval, edits, lifecycle, memory and time to first text. Do not raise the default from a short-prompt speed result. |
| G04 | **Cross-session/multi-chat native state.** The app currently reuses a prefix in one process/slot, with no separate RAM cache or persisted native slot state. | Define a bounded cache budget and restore target plus helper/draft state together before adding persistence. Include restore/eviction/cancel tests; do not enable an unbounded RAM cache on 48 GiB. |
| G05 | **Existing candidates remain unqualified.** N15 still has a first-draft penalty and failed its original adoption rule; the cold-page N02 follow-up is only an uncompiled patch. | Use the [prospective sampling preparation](../20261016-background-safe/REPORT.md) after freezing complete acceptance rules. Keep N15 and prefetch separate; retain their historical decisions. |

Vision is also unavailable: the native template rejects list content. Supporting it requires a compatible model/projector, backend and memory plan in addition to an API change. It is lower priority than text tools and a reproducible default.

## Improvements screened out or deferred

| Upstream change | Why it is not a new win for the current app |
| --- | --- |
| [llama.cpp #30514](https://github.com/ggml-org/llama.cpp/pull/30514), merged: partial-only KV checkpoint handling | Our Qwen4exp target/helper use hybrid/index wrappers whose current partial-only paths already skip attention/index data. The helper recurrent filter is empty. Source inspection does not establish another large copy to remove. Carry the correctness fix forward during a rebase or for other models; measure actual checkpoint bytes before N07. It supersedes the narrower omission proposal #30488. |
| [#30532](https://github.com/ggml-org/llama.cpp/pull/30532), merged: split range merging from prefetch | Primarily a loader refactor/Windows warning fix. Our advisory candidate already aligns/merges/caps spans; this is not an independent measured Mac gain. Its diff conflicts with our loader changes. |
| [#30061](https://github.com/ggml-org/llama.cpp/pull/30061), merged: avoid nested ngram-cache copies | Applies cleanly, but Code Editing uses `ngram-mod,draft-mtp`, not `ngram-cache`. Its CPU drafting result does not describe our app throughput. |
| [#30491](https://github.com/ggml-org/llama.cpp/pull/30491), merged: BF16 Tensor API attention | The kept profile already uses Tensor API, flash attention and F16 KV. This adds another precision path; it does not automatically speed the current one. |
| [#30574](https://github.com/ggml-org/llama.cpp/pull/30574), merged: save draft state in slot files | Relevant to future G04 persistence. Current profiles do not use saved slot files. |
| [#30498](https://github.com/ggml-org/llama.cpp/pull/30498) and [#30567](https://github.com/ggml-org/llama.cpp/pull/30567), merged: RAM-cache restore/slot reuse | Current `--cache-ram 0` and one-slot setup do not exercise the reported multi-slot/RAM-cache benefits. |
| [#30137](https://github.com/ggml-org/llama.cpp/pull/30137), open: share checkpoint buffers | More invasive than U01, overlaps its code, and reported RAM-cache/context scenarios differ. Evaluate separately if copies remain material. |
| [#30373](https://github.com/ggml-org/llama.cpp/pull/30373) and [#30047](https://github.com/ggml-org/llama.cpp/pull/30047): routed expert kernels | #30373 already lost 1.4% in our synthetic 512-token matrix sum; #30047 remains a shape-dependent lead from the prior review. Neither gets promoted merely because it reappears in search. |
| [strata-mlx #10](https://github.com/yibie/strata-mlx/pull/10), merged: whole-table background warming | Its 28.8 GB table-warming path requires enough memory left for that table and was reported on a 96 GB Mac. Our roughly 38 GB model on 48 GiB does not have that headroom. Bounded cold-row advice remains the relevant experiment. |

MLX core updates would matter to a separately built MLX backend. Updating that dependency cannot change the current llama.cpp engine. Source-level ideas can be reused without committing to a backend migration.

## Adoption sequence and verification boundary

While the computer is busy, the remaining useful work is source preparation: specify router counters, draft a separate U01 candidate, adapt U02 in isolated source, design native-PID memory collection and write API contracts. None of those preparations authorizes a speed claim.

In a quiet test window, preserve the kept engine and freeze exact model, engine, patch, settings and workload identities. First attribute the router, as already queued. Then test one checkpoint or kernel candidate at a time with fresh A/B/B/A controls, full answer/token checks, cancellation/restoration checks, zero new swap and explicit stop criteria. Repeat promising findings independently. Use tracing only for diagnosis and report its overhead. Keep fresh provisioning and any MLX/parent-engine comparison as separate validation lanes.

Five read-only `git apply --check` results against the kept source:

| PR | Result |
| --- | --- |
| #30683 | Clean apply. |
| #30680 | Conflict in `ggml-metal-fusion.cpp`. |
| #30514 | Conflict in `llama-memory-hybrid-idx.cpp`; new upstream test file absent locally. |
| #30061 | Clean apply, inactive drafting strategy in maintained profiles. |
| #30532 | Conflict in `llama-mmap.cpp`. |

An apply check establishes text compatibility only. No compile, numerical correctness, runtime memory or performance qualification was performed. This documentation-only change was checked for local links and whitespace; the 604 offline tests and other checks recorded in the [preceding reliability commit](../20261016-background-safe/REPORT.md) were not rerun for this report. No new grade, TPS, latency improvement, hosted CI or deployment result is claimed.
