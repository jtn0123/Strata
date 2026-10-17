# Strata Mac Lab

Local, measured experiments for an Apple M5 Pro with 48 GiB unified memory. This workspace keeps Strata's existing Mac interface and uses a revision-pinned native llama.cpp Metal server behind it. All inference stays on the Mac.

## Current status — October 16, 2026

Three maintained launchers run the full Qwen3.8-Flash-Next Q2_0 model on the `m5-small-stack` engine with the packed shared Q3 helper: MTP depth three, mixed helper placement, eight helper CPU workers, Tensor API, F16 KV cache and 4K context. [Adoption decisions and validation](bench/PERMANENT-PROFILES.md).

| Launcher | Profile | Status |
| --- | --- | --- |
| `Start Strata.command` | Balanced P07: 512-token prompt chunks, conversation caching | Default since October 10 ([rollout](bench/results/20261010-small-gains-stack/REPORT.md)) |
| `Start Strata - Code Editing.command` | Balanced plus bounded lookup, for edits to files supplied in the prompt | Broader validation October 13 (E01 in the [ledger](bench/EXPERIMENT-LEDGER.md)) |
| `Start Strata - Long Documents.command` | Optional 1,536-token prompt chunks for long pasted text | Optional since October 13 ([measurements](bench/research/20261013-prompt-chunks/REPORT.md)) |
| `Start Strata - Original Baseline.command` | Original prediction-off profile | Rollback |

On October 14 all three maintained profiles passed the real-model API and integration checks again. Persistent MTP helper pools showed no qualified speed gain and stay off by default.

### Measurements by workload

Each row is a different workload, profile or phase, so do not compare TPS across rows or add their percentages. All rows are English text or code on this 48 GiB M5 Pro on AC power; TPS is generated tokens per second.

| Workload | Profile | Generation TPS | Other timing | Measured | Source |
| --- | --- | ---: | --- | --- | --- |
| Short prompt (48/53 tokens), fixed 256-token answer: code / prose | Balanced P07 | 60.08 / 40.38 | — | October 10, independent confirmation | [P07 confirmation](bench/results/20261010T035543Z-m5-small-gains-p07-confirmation-short/REPORT.md) |
| Longer prompt (859/1,004 tokens), 256-token answer: code / prose | Balanced P07 | 46.19 / 47.14 | One safety bracket, not independently confirmed | October 10 | [P07 rollout](bench/results/20261010-small-gains-stack/REPORT.md) |
| Edit a supplied file, first exposure: Python / JavaScript / JSON | Code Editing | 87.35 / 88.02 / 86.93 | First text 0.67–0.75 s; full reply 3.4–3.8 s | October 14 (R0) | [R0/R1 report](bench/research/20261014-baseline-and-helper-pool/REPORT.md) |
| The same edits, replayed in the same process | Code Editing | 90.23 / 90.01 / 90.22 | Shares learned lookup, kernel and OS state | October 14 (R0) | [R0/R1 report](bench/research/20261014-baseline-and-helper-pool/REPORT.md) |
| Long pasted text, first exposure: prose / retrieval answer | Code Editing, 512-token chunks | 55.67 / 62.10 | First text 4.52 / 4.65 s | October 14 (R0) | [R0/R1 report](bench/research/20261014-baseline-and-helper-pool/REPORT.md) |
| Long pasted text, repeat replies, 1,536- vs 512-token chunks | Long Documents vs Balanced | — | Replies 8.53–10.03% sooner; about 0.6 GiB more process memory | October 13 | [Prompt chunks](bench/research/20261013-prompt-chunks/REPORT.md) |

The 60 TPS code result is a fixed-length answer to a short prompt. The 87–88 TPS results are complete-file edits, where lookup can reuse text from the supplied file; they are not a general chat rate. The October 14 rows were measured through the Code Editing app's native endpoint after functional validation, so they are not cold launches. Their short-prose result (36.76 TPS) used the Code Editing drafting policy and is not a Balanced-chat benchmark.

### Latest qualification reports

- October 14: [N15 qualification as an app setting](bench/research/20261014-n15-qualify/REPORT.md), [N06 MTP draft state across checkpoint restores](bench/research/20261014-n06-mtpstate/REPORT.md), [N02 advisory reads for lazy lookup rows](bench/research/20261014-n02-advise/REPORT.md), [N15 helper overlap during prompt reading](bench/research/20261014-n15-helper-overlap/REPORT.md), [N00b fixed per-chunk cost by part](bench/research/20261014-n00b-segments/REPORT.md), [N00 prompt-chunk operations and GPU time](bench/research/20261014-n00-prompt-ops/REPORT.md), [post-merge baseline and MTP helper pool (R0/R1)](bench/research/20261014-baseline-and-helper-pool/REPORT.md), and the [repo audit with ranked research cards](bench/research/20261014-repo-audit/REPORT.md) and its [grade report](.Codex/grade-report-20261014.md).
- October 13: [prompt chunks (E05)](bench/research/20261013-prompt-chunks/REPORT.md), [Long Documents mode](bench/research/20261013-long-documents-mode/REPORT.md) and the [bug and polish pass](bench/research/20261013-bug-polish/REPORT.md).
- October 10: [P07 validation and rollout](bench/results/20261010-small-gains-stack/REPORT.md).
- Every decision, failure and retry condition: [experiment decision ledger](bench/EXPERIMENT-LEDGER.md).

### Background preparation — October 16

[The background-safe pass](bench/research/20261016-background-safe/REPORT.md) hardens the older Q2 and helper-tuning comparisons and the helper app verifier. It adds a prospective repeated-bracket N15 analyzer and a separate, uncompiled prefetch candidate. These are preparation and reliability changes; model speeds above retain their original measurement dates. Fresh-directory provisioning, native candidate builds and model/GPU qualification remain to be done.

[The October 16 upstream refresh](bench/research/20261016-upstream-refresh/REPORT.md) compares six current repositories with the pinned Mac stack. It ranks checkpoint reuse, a new Metal HC gate fusion, router work and native-process memory observation, and records missing tool/Responses API support. These are source-reviewed leads; no candidate was built or adopted during the refresh.

[The lightweight integration pass](bench/research/20261016-safe-integration/REPORT.md) adds optional native-process footprint observations to the monitor/metrics panel and a read-only setup plan. RSS and footprint overlap; neither is total model memory, and process compression remains unreported. A disconnected Responses request converter and two independent engine patches are prepared for later qualification. The live server and normal model profiles were not restarted or changed.

### Next experiment queue

As of October 14, model and GPU runs are authorized by the user, one at a time in this order.

1. Done:
   - the October 14 audit fixes;
   - N00 (R3), which [attributes prompt-chunk time](bench/research/20261014-n00-prompt-ops/REPORT.md). The largest measured items are a per-chunk cost of about 171 ms of GPU time and 427–463 ms per long prompt of GPU idle time while the MTP helper's experts run on the CPU;
   - N00b, which [splits that per-chunk cost by part](bench/research/20261014-n00b-segments/REPORT.md). With the segment timer on, the routed experts take 89.4 ms of a 164.0 ms per-chunk cost, the router 42.4 ms, the recurrent mixers 27.9 ms and attention 7.5 ms;
   - N15, which [runs the helper's prompt work while the target reads the next chunk](bench/research/20261014-n15-helper-overlap/REPORT.md), in a diagnostic engine. With the default 512-token chunks, long prompts were read 10.6–10.8% faster and GPU idle time fell from 517–536 to 110–119 ms per long prompt. Outputs and memory were unchanged, and so was the speed of each decode step. The first draft after a long prompt took 2.5–3.5 ms longer;
   - N02 (R4), which [asks macOS to read a chunk's lookup-table rows before the gather](bench/research/20261014-n02-advise/REPORT.md), in a diagnostic engine. The first read of a 2,088-token document cost 333 ms more than its replay without advice, 189 ms with `MADV_WILLNEED` and 168 ms with `F_RDADVISE`. Warm replays took 0.9–1.3% longer; reply text and memory were unchanged;
   - N06, which [restores the MTP draft's saved row on checkpoint restores](bench/research/20261014-n06-mtpstate/REPORT.md) as llama.cpp PR 30141 does, in a diagnostic engine. In 16 restores per mode (regenerated replies and edited follow-ups), the row left in use was stale, yet the drafts, accepted counts (1,082 of 1,604) and reply text were identical with the saved row restored or not. The PR's saved verification rows make a checkpoint up to 19.9 MiB larger.
   - the N15 qualification, which [tested the overlap as an app setting](bench/research/20261014-n15-qualify/REPORT.md) in the default, Code Editing and Long Documents apps. Long prompts showed first text 9.5–12.6% sooner at 512 and 4.6–7.1% sooner at 1,536. Outputs were identical, memory was clean, and cancel, resume and checkpoint-restore checks passed. It did not qualify: two rows lost reply speed, each through one slow reply, and replies after long prompts at 512 took 2.3–3.3 ms longer. The app is unchanged.
   - N01, which [timed llama.cpp #30373's expert scheduling on the model's matrices](bench/research/20261014-n01-sizing/REPORT.md) without the model. Summed over 48 layers with random routes, it made the expert matrices 1.4% slower at 512-token chunks and 1.7% faster at 1,536. About half the matrix time at 512 tokens grows with the number of experts in use (1.90–2.04 µs per expert per matrix), and neither #30373 nor the kept engine's compact tiles change that. Not ported.
2. Router: split the router's 42.4 ms fixed cost per chunk further, to find the dispatch that carries it.
3. N15 follow-up: find and remove the first-draft cost after a long prompt, then qualify again. Before that run, fix a rule that one slow reply cannot decide.

R2, a helper-only QoS trial, stays conditional, and so do N02's two follow-ups (skip pages already advised; advise one chunk ahead). N07 (omit the helper-only checkpoint copy) may follow N06, once the bytes it would remove are measured. Persistent helper pools are not adopted; W02 and prompt-local drafting (E02/E02-M) are parked. [All research cards](bench/research/20261014-repo-audit/REPORT.md) and [R0/R1 remaining work](bench/research/20261014-baseline-and-helper-pool/REPORT.md).

## Mac workspace

The maintained [Mac web interface](web/README.md) adds prompt shortcuts, responsive light/dark layouts and keyboard-accessible settings over the pinned API shell. It hides unavailable GPU readings instead of implying they are zero. Preview it without loading a model using `.venv/bin/python scripts/strata_server.py --engine mock --port 8116` from this directory. Mock response speeds are not benchmarks.

The [October 13 bug and polish pass](bench/research/20261013-bug-polish/REPORT.md) corrects launcher shutdown, failed-request telemetry, benchmark acceptance and chat/settings behavior. It preserves partial interrupted replies, identifies files that need reattaching after reload and keeps wide replies within narrow screens. This pass adds no new model-speed claim.

[Code quality checks](QUALITY.md) document the maintained scope and commands for Ruff, mypy and ESLint. CI enforces these alongside coverage, offline, termination, socket and browser regression checks. Maintenance is Mac-only; inherited PC code is retained outside this scope. Model performance has separate validation.

## Maintained profiles

`Start Strata.command` runs the balanced P07 profile. `Start Strata - Code Editing.command` uses confirmed lookup plus MTP for edits to supplied files. Both verify provenance and use the strict app memory policy. [Adoption decisions and validation](bench/PERMANENT-PROFILES.md).

`Start Strata - Long Documents.command` selects an optional 1,536-token prompt-chunk mode for reading long pasted text. It uses the same model and 4K total context budget. Stop the current server before selecting another launcher; choose Code Editing for changes to supplied files. Matched long-document trials finished replies about 8.5–10% sooner, with roughly 0.6 GiB more reported process memory. Sustained editing validation is mixed, so the ordinary chat/editing launchers keep 512-token chunks. The Monitor and metrics export include the actual batch and chunk settings. [Measurements and limitations](bench/research/20261013-prompt-chunks/REPORT.md). [Real app checks and hardware investigation](bench/research/20261013-long-documents-mode/REPORT.md).

## Run

From this folder:

```sh
"./Start Strata.command"
```

Open **http://127.0.0.1:8095**. OpenAI-compatible clients use **http://127.0.0.1:8095/v1**; the native engine is on **http://127.0.0.1:8096/v1**. Ctrl-C stops both processes. Double-click `Start Strata.command` to launch the full model, or `Stop Strata.command` to release its memory. The normal no-argument launcher uses P07 with the packed shared Q3 helper, depth-three MTP, mixed placement, eight helper CPU workers, Tensor API enabled, F16 KV, 4K context, processing batch 512 and conversation caching. Explicit arguments retain the generic `scripts/run.py` behavior. The rollback launcher retains the original prediction-off profile. To use the small development model:

```sh
.venv/bin/python scripts/run.py small
```

Use `scripts/run.py flash --no-prompt-cache` to restore v1's uncached conversation behavior. Caching reuses the common prefix in one engine slot; switching to a different conversation may replace it. It adds no separate multi-chat RAM cache. It can change rounding and generated token choices, so semantic answer checks accompany the timing comparison.

The optional `Start Strata - Prediction Test.command` uses the measured smaller Q3 helper, with its body on CPU and output projection on GPU. Stop the current app before switching profiles. This is an experiment: at temperature 0 it wrote 11-13% faster, but at temperature 0.6 the fixed-length writing gain disappeared. Cached record-lookup replies finished 4-10% sooner, while fresh replies took longer. The current normal-launcher validation is recorded above. [Exact comparisons](bench/PREDICTION.md).

`Start Strata - Shared Prediction Test.command` selects the isolated shared-weight engine and packed helper layout. It removes 521 MiB of duplicated helper tables and keeps helper experts on CPU while placing small dense operations on GPU. [Sharing, layout and comparison evidence](bench/SHARED-HELPER.md) records its scope. The separate [smaller word-list experiment](bench/DRAFT-VOCAB.md) stays optional: it helps some writing generation but slows cached replies compared with the full helper.

The packed mixed comparison measured writing generation 7.7-11.6% faster and cached complete replies 7.0-11.0% sooner than the old helper. All eight passes completed 240 answer checks with no new swap; the actual Strata app passed nine API checks. Fresh long-input replies still take longer than ordinary prediction-off operation, which is a limitation of those historical comparisons; the current normal-launcher configuration has separate validation above.

No login service or system-wide Python packages are installed. Native and Strata source checkouts are under `vendor/`; model files and virtual environment stay outside git.

## Recreate the environment

These commands rebuild what `Start Strata.command` needs on a fresh clone, in order. They compile native code on the CPU and download or transform model files; none of them loads a model. Starting the app afterwards is the first step that runs the model on the GPU. [The preparation recipe](bench/M5-PREPARATION-RECIPE.md) explains each step, the optional diagnostic engines and what has not yet been checked in a fresh directory.

Prerequisites: native ARM64 macOS, Apple's Command Line Tools, Git, `curl`, `uv` and Python 3.12. The build embeds Metal source for runtime compilation, so the standalone Metal compiler is not required. This does not establish that every optional Metal 4 tensor optimization is enabled.

For a lightweight check while the Mac is busy, run `.venv/bin/python scripts/provision.py --plan` with an existing Python 3.12 environment. It checks small configuration/patch/lock files, installed package versions and model file sizes. It prints JSON and never installs, builds, downloads, launches a server or hashes model contents. Missing assets/dependencies are warnings; invalid configuration or size mismatches fail. A passing plan always reports `ready_to_launch: false`; use the existing `--check-only` for strict source/build-receipt validation. Fresh provisioning still needs a separate build window.

<!-- default-profile-chain -->
```sh
uv run --python 3.12 --no-project python scripts/provision.py --jobs 1
.venv/bin/python scripts/download_models.py flash
.venv/bin/python scripts/download_models.py mtp_bf16
.venv/bin/python scripts/prepare_draft.py q3
.venv/bin/python scripts/prepare_shared.py --jobs 1
.venv/bin/python scripts/prepare_shared_layout.py
.venv/bin/python scripts/prepare_mma.py --jobs 1
.venv/bin/python scripts/prepare_m5.py --engine m5-small-stack --build --jobs 1
.venv/bin/python scripts/validate_offline.py
```

Provisioning builds the baseline engine. The helper is quantized from BF16 to Q3, its copies of the main model's embedding and output tables are removed, and its tensors are reordered for the mixed CPU/GPU placement. The launcher's `m5-small-stack` build (`prepare_m5.py`) needs the operation build from `prepare_mma.py`, which in turn needs the shared-weight checkout from `prepare_shared.py`. `tests/test_recreate_recipe.py` checks this order against the scripts and `config/`.

New engine build receipts also record the non-system libraries `llama-server` loads from outside its `build/bin` folder: resolved path, SHA256, install names and the versions `otool` reports. Launch, benchmark and preparation checks then refuse a changed, missing, duplicated or newly linked library. On this Mac, read-only `otool` inspection on October 14 found Homebrew OpenSSL 3.6.4 `libssl` and `libcrypto` in that set for the baseline, `mtp-mma` and `m5-small-stack` builds. Receipts written before this record existed, including every engine receipt on this Mac as of October 14, have none. They stay accepted, `provision.py --check-only` reports their external libraries as unrecorded, and nothing adds a record to them; that needs a deliberate rebuild. `provision.py --local-http-only` builds the baseline without OpenSSL, and `prepare_shared.py`, `prepare_mma.py` and `prepare_m5.py` read that choice from the baseline's CMake cache and build the same way. [The preparation recipe](bench/M5-PREPARATION-RECIPE.md#source-and-baseline-provisioning--cpu-build-no-inference) gives the details.

Sources, dependencies and model revisions are pinned in `config/`, `requirements.txt` and its hashed lock `requirements-ci.lock`. Downloads resume and verify exact byte count and SHA256 before a model becomes available; each download also needs 20 GiB spare beyond what is left to fetch. By registered byte count the model files in this chain total 78.5 GB: 66.4 GB for Flash, the 7.77 GB BF16 helper source and 1.80, 1.25 and 1.25 GB for the Q3, shared and packed helpers. The first launch or benchmark reads the 67.7 GB of Flash and packed-helper files in full to check their SHA256, then keeps the result in `bench/runtime/model-verification.json`. Smaller helpers are quantized from verified BF16, not re-quantized from the compressed Q4 file. `prepare_draft.py` records source/tool pins, output SHA256 and native quantization logs. The experiments also retain Q2_K and Q2_0 variants; they are not the chosen profile.

`scripts/run.py small`, the small-model benchmarks and the older helper comparisons also need `download_models.py small` (2.74 GB) and the original Q4 helper, `download_models.py mtp` (2.79 GB). The default launcher uses neither.

Provisioning installs the runtime lock `requirements-ci.lock` and the development
quality lock `requirements-quality.lock` with one policy, `--require-hashes
--only-binary :all:`, the same two files CI installs. The runtime lock holds the six
versions in `requirements.txt` with wheel hashes; `tests/test_provision_receipt.py`
checks that they agree, and a failed install stops provisioning before any checkout
or build. The quality tools let the mandatory offline inventory run its coverage
contracts. To add them to an already provisioned environment without rebuilding
native code:

```sh
uv pip install --python .venv/bin/python --only-binary :all: --require-hashes -r requirements-quality.lock
.venv/bin/python scripts/validate_offline.py
```

Saved derived-model entries do not require the local files to exist already: the preparation tools regenerate missing outputs and check them against the registered byte count/SHA256 before accepting them. Recreated files preserve the registry and its original pins. Existing corrupted or unexpected partial files still require review; a mismatch is not silently re-pinned.

## Test and track

Before proposing or rerunning a speed experiment, read the [experiment decision ledger](bench/EXPERIMENT-LEDGER.md). It records settings, matched results, accuracy and memory evidence, rejection reasons and specific revisit conditions, including older failed helper layouts and interrupted runs. [Machine-readable index](bench/experiment-ledger.json). New results append to this history; previous failures stay preserved.

```sh
.venv/bin/python scripts/benchmark.py small --label small-baseline
.venv/bin/python scripts/benchmark.py small --label small-ubatch512 --ubatch 512
.venv/bin/python scripts/benchmark.py flash --label flash-baseline
.venv/bin/python scripts/benchmark.py flash --label flash-mtp-cpu --ubatch 512 --spec draft-mtp --draft 3 --draft-placement cpu
.venv/bin/python scripts/benchmark_cache.py flash
.venv/bin/python scripts/benchmark.py flash --label prediction-q3 --ubatch 512 --spec draft-mtp --draft-model mtp_q3 --draft 2 --draft-placement output --extended-checks
.venv/bin/python scripts/report.py
```

Run one configuration at a time on AC power, with no downloads during speed measurements. Each run starts and stops its own engine on an unused local port. Results include exact commands, model hashes/revisions, hardware/power snapshots, load time, first-token delay, input/output token speeds, raw responses, memory/swap samples, native logs and CSV. A failed attempt also leaves a result record. Existing records are never replaced. [Scoreboard](bench/RESULTS.md).

Stop the web app with `Stop Strata.command` before benchmarking. The conversation benchmark refuses to start a second lab model. It compares caching off and on through the real adapter, using identical follow-up prompts. It alternates pair order, excludes warm-up pairs, checks ledger recall and changed/new conversations, and records percentage changes. Its baseline uses the same working v1 settings: full Metal, 4K context, batch 512, F16 cache and no MTP. These results are separate from the synthetic fresh-prompt benchmark, which continues to disable prompt reuse.

With the web app running, verify the real API and adapter:

```sh
.venv/bin/python scripts/verify_integration.py
# With Flash-Next running instead:
.venv/bin/python scripts/verify_integration.py --model flash
```

Checks cover greedy native/adapter token parity, Unicode, streaming, OpenAI and Anthropic answers, EOS, overflow rejection, cancellation and disconnect recovery. Text chat is the verified interface scope. Tool calls and vision require their own validation and are rejected by this adapter.

Before the pinned shell sees a chat request, `scripts/api_requests.py` checks its shape. Malformed JSON, wrong types (for example `messages: null` or `max_tokens: true`), NaN or Infinity, and sampling values outside their ranges get a 400 error naming the field, instead of a dropped connection or a silently changed value. Stop sequences (`stop`, `stop_sequences`) are refused because no engine path applies them yet.

## Why the full model can exceed RAM on disk

The selected full Flash-Next Q2_0 files contain 37.6 GB of model weights and a separate 28.8 GB lookup table. The table is read lazily from SSD; the entire 66.4 GB download does not need to stay in RAM. That does not make SSD equivalent to RAM: model weights, working buffers, context and macOS still need memory. [Header inventory](bench/results/flash-gguf-inventory.json).

This experiment preserves all 512 experts per layer in the selected compressed model. It does not use the separate Coder variant that drops experts. It also does not port the upstream CUDA expert scheduler: Metal reads resident weights through unified memory, while the existing lazy lookup path uses SSD.

The full files do not include an MTP block. The original optional 2.79 GB self-contained Q4_K_M draft head is downloaded separately; the selected Q3 helper is 1.80 GB. The untouched pinned runtime requires the helper's own embeddings/output projection. A separate weight-sharing build borrows these tables from the main model; the normal launcher uses it, through the `m5-small-stack` engine and the packed shared helper.

The original self-contained Q4 GPU draft exceeded the default GPU memory budget on this Mac. Its CPU variant produced 43-45 output tokens/s but added 1.85 GiB of swap and longer startup. The later selected Q3 split profile avoided new swap; its measured tradeoffs are in [PREDICTION.md](bench/PREDICTION.md). No system GPU memory limit was changed.

## Isolated prediction experiments

Build and prepare without loading the main model:

```sh
.venv/bin/python scripts/prepare_vocab.py --jobs 2
.venv/bin/python scripts/prepare_shared.py --jobs 2
.venv/bin/python scripts/prepare_shared_layout.py
```

The vocabulary build keeps a multilingual 106K helper word list, while the main model still verifies against all 248K tokens. The compact head adds about 111.5 MiB and is explicitly marked as weights so a CPU helper body can retain GPU output placement. The sharing build derives a helper with two duplicated tables removed, validates every retained byte, and borrows the main model's existing tables. It keeps its own conversation state. The layout preparation groups CPU experts ahead of GPU dense tensors, reducing the mixed helper's mapped GPU-weight span from 1,183 MiB to 45.6 MiB without changing its weights. Each engine uses a separate checkout, binary, source hash and build receipt.

The comparison commands below print a RAM snapshot and plan without loading models. Add `--run` to execute them. Feature checks do load the full model and terminate it afterward.

```sh
.venv/bin/python scripts/verify_vocab.py
.venv/bin/python scripts/benchmark_vocab.py --predict 128
.venv/bin/python scripts/verify_shared.py --mixed-only
.venv/bin/python scripts/benchmark_shared.py --include-mixed
```

To manually try the compact vocabulary in the web app, after stopping the current model:

```sh
.venv/bin/python scripts/run.py flash --engine draft-vocab --draft-vocab 106k --spec draft-mtp --draft-model mtp_q3 --draft 2 --draft-placement output
```

Full-GPU helper placement failed at batch 512 and was very slow at batch 128. It is not the recommended path. The mixed profile keeps helper expert tables on CPU and disables automatic CPU-op offload. Cross-session caching remains deferred.

To run the packed mixed profile manually:

```sh
.venv/bin/python scripts/run.py flash --engine mtp-shared --spec draft-mtp --draft-model mtp_shared_packed_q3 --draft 2 --draft-placement mixed
```

The [helper tuning results](bench/HELPER-TUNING.md) compare prediction depth and CPU workers against fresh controls in the earlier shared engine. The later [few-row GPU math comparison](bench/METAL-MMA.md) upgraded the optional writing launcher to the `mtp-mma` engine and three predicted tokens: about 49 TPS for synthetic writing and 56 TPS for code. The fast follow-up launcher uses that engine with four predicted tokens: about 69 TPS on the longer cached-ledger test. At that earlier checkpoint the ordinary launcher retained prediction off; it now selects the P07 profile described above. The original shared launcher remains at two tokens. Stop the active model before switching launchers.

`Start Strata - Short Structured Follow-ups Test.command` is an optional depth-six trial for short cached structured answers. It passed nine real API checks. Its 75.50 TPS result comes from 25-token ledger answers with 512 tokens of cached history; it is not a general chat or writing rate. The ordinary, writing and existing fast-follow-up launchers keep their settings. [Matched comparisons and limits](bench/M5-RESULTS.md).

`Start Strata - M5 Two-Tile Trial.command` is a separate optional depth-three writing trial using the isolated engine. Its matched code result is 56.46 to 56.68 TPS (+0.39%); synthetic generation improves about +0.59%. It passed nine real API check groups. The gain is small, so existing launchers keep their settings. [GPU tuning results](bench/M5-GPU-TUNING.md).

`Start Strata - Twelve Helper Workers Trial.command` and `Start Strata - Prose Confidence Trial.command` expose separate depth-three trials using the current `mtp-mma` engine. Each passed nine real API check groups with zero new swap. Their settings have not been tested together or combined with other trials. [Matched results and interruption history](bench/M5-HELPER-RESULTS.md).

To reproduce the separate tuning sweeps, first print their plans, then add `--run` to benchmark:

```sh
.venv/bin/python scripts/benchmark_tuning.py --axis depth
.venv/bin/python scripts/benchmark_tuning.py --axis threads
# Functional app checks load the model; these timings are not speed results:
.venv/bin/python scripts/verify_helper_tuning.py --run
```

`--draft-threads N` changes the helper's generation and input-processing workers; the main model stays at eight CPU threads. The measured depth profiles use eight helper workers. Thread and depth gains are separate experiments and must not be added together.

The separate few-row dense Metal experiment combines the existing shared helper with the pinned patch from llama.cpp PR #30065. It uses the same model/helper files and its own native build. Preparation compiles code without loading weights; math checks use synthetic tensors. The trace and app checks load the full model. The comparison prints its plan unless `--run` is supplied.

```sh
.venv/bin/python scripts/prepare_mma.py --jobs 2
.venv/bin/python scripts/verify_mma.py
.venv/bin/python scripts/trace_mma.py
.venv/bin/python scripts/benchmark_mma.py
.venv/bin/python scripts/verify_helper_tuning.py --run --engine mtp-mma
```

The writing upgrade improves short synthetic generation 11.5% over this suite's freshly remeasured prior one-token profile; it changes both the kernel and prediction depth. The kernel alone improves three-token writing/code roughly 17%. The four-token cached comparison improves output speed 20.0% and complete reply time 11.1%. Twelve speed passes pass 360 answer checks with zero new swap; all 27 real app checks and 1,076 synthetic GPU math checks pass. These are focused checks, not a broad model-quality evaluation. [Full measurements and limits](bench/METAL-MMA.md).

## History

Dated checkpoint summaries, newest first. Each describes the lab on its own date; the current settings and queue are in [Current status](#current-status--october-16-2026). Failed and parked results stay in the [experiment decision ledger](bench/EXPERIMENT-LEDGER.md).

**October 10, 2026 — P07 adopted.** [P07 is validated and installed in the normal launcher](bench/results/20261010-small-gains-stack/REPORT.md). Its prior independent confirmation adds +0.61% code/+0.79% prose generation over the direct-copy profile. New longer-prompt and 32-token answer safety checks pass; 12 full-model launches, 312 answer/cache checks and 192 exact output signatures have zero new swap. The actual Strata API passes 16 English answer checks plus streaming and clean shutdown. W02 adds +0.58–0.71% TPS but exceeds the declared 10 ms startup ceiling on prose, so stacking remains untested. Double-click `Start Strata.command` for P07; `Start Strata - Original Baseline.command` restores the earlier profile. No model server is left running.

**October 10, 2026 — upstream refresh.** The short-prompt/256-output confirmation at that date was **60.08 TPS English code / 40.38 TPS English prose**; longer-prompt safety results are a separate workload. [October 10 upstream and fork refresh](bench/research/20261010-upstream-refresh/REPORT.md) screens 1,811 public fork listings and records seven future investigations. The new full-model MLX engine is the strongest source lead; its 128 GB M4 measurements and F16 numerical changes are not a verified upgrade for this 48 GiB M5. [That date's queue and prerequisites](bench/research/20261010-upstream-refresh/NEXT-EXPERIMENTS.json). No new model benchmark ran during that review.

**October 9, 2026 — draft-cap pass.** [Actual draft-cap early stopping and fixed two guesses](bench/results/20261009-draftcap/REPORT.md) are complete. The tail repair removes discarded helper work but has no useful measured gain: code59.482→59.464TPS (-0.030%), English prose39.931→40.007 (+0.191%), both below control drift. Fixed two passes short checks but changes the228th token in a longer English writing fixture and is parked; no controller added. All attempted launches have zero new swap;121 load-free checks pass,21 engine receipts validate and all20 preexisting engines/ordinary launcher defaults remain unchanged. Future benchmarks and native diagnostic prompts use English prose and code only. [Decisions and retry conditions](bench/EXPERIMENT-LEDGER.md), [queue at that date](bench/research/20261009-astra-future-queue.md).

**October 7, 2026 — preparation.** [Six future experiment templates](bench/M5-FUTURE-TEMPLATES.md) are prepared: expert reuse, broader GPU timing, 8K context, bounded Mac SSD prefetch, one measured GPU kernel and larger-model paging. The [October 7 preparation update](bench/M5-AUDIT-PREPARATION.md) adds launch/monitor/provenance safeguards, 72 passing offline tests and a bounded 4B split smoke with three matching response pairs and zero new swap. On October 7, full Flash routing/split behavior was untested and full-model testing was held while OpenTaskManager's VM and builds ran. That hold ended: user-authorized testing completed cards 1–7 by October 9, as the templates' October 9 update records. Later templates label remaining implementation work. Empty result sheets track matched TPS/latency percentages, quality and memory. No background trigger resumes testing.

**October 6, 2026 — first M5 measurements** (UTC artifact names fall on October 7). [The first M5 measurements are complete](bench/M5-RESULTS.md). Twenty full-model benchmark passes record zero swap growth. Keep Tensor API enabled and writing at depth three. Depth six raises the short cached-ledger result from 68.98 to 75.50 TPS (+9.44%) over a fresh depth-four control, with complete replies 4.88% quicker; long cached replies are essentially tied and fresh writing is slower.

The subsequent [M5 GPU tuning batch](bench/M5-GPU-TUNING.md) completes another 24 passes with zero new swap: two-tile limits add only +0.39% code TPS and about +0.59% synthetic TPS; threshold and worker overrides do not help.

The [helper/confidence batch](bench/M5-HELPER-RESULTS.md) completes all twelve comparisons: twelve helper workers add +0.94% code TPS and finish the long fresh-input reply 2.21% sooner; confidence 0.4 adds +1.83% on one prose prompt but regresses other tasks. Both have separate optional launchers; existing defaults remain. The [M5 plan](bench/M5-NEXT.md) records the completed tests and next diagnostics. `M5 Experiment Plan.command` displays the plan without starting inference. The [phase/shape diagnostic](bench/M5-PHASE-PROFILE.md) separates prompt and generation: main-model GPU-buffer intervals cover 68-73% of generation wall time on four diagnostic requests. All matched control/trace outputs agree, and the six prior engines remain unchanged.

The [expert/output-table measurement](bench/M5-OPERATION-PROFILE.md) passes 23 full-size CPU-reference checks and measures 5520 matrix buffers. Expert math is the larger tested matrix family, but the selected operations project to only 34-42% of the recorded main GPU interval. Actual expert reuse and the remaining work need evidence before choosing a shader. One clean unchanged writing launch measures 47.6-48.9 synthetic TPS and 54.2 code TPS; the second launch is excluded for 60.3 MiB new swap during overlapping build activity. This is an incomplete baseline refresh and no new speed gain. All seven engines and launchers remain unchanged. The [Astra research plan](bench/research/20261006-astra-future-plan.md) records later candidates.

**October 6, 2026 — first next-steps list.** The [October 6 parent/fork review](bench/UPSTREAM-SCAN.md) ranks specific Mac experiments and records which improvements are already in this runtime. The isolated Q2_0 Metal candidate passed 124 small GPU correctness checks and 54 full-model answer checks; six baseline/candidate benchmark passes completed. Final writing gains were +0.3% / +3.7% for short/long prompts, while input processing slowed 6-7% and full replies changed little. Background work affected earlier passes. The normal launcher keeps the original engine. [Measured results, evidence and commands](bench/Q2-METAL.md).

1. Conversation caching is implemented, benchmarked and enabled. Its matched follow-up results are in [the scoreboard](bench/RESULTS.md) and [experiment notes](bench/NOTES.md).
2. The smaller prediction helper is implemented and benchmarked. Keep it optional: its benefit depends on sampling and workload. [Prediction results](bench/PREDICTION.md).
   The later [draft vocabulary](bench/DRAFT-VOCAB.md) and [shared helper/layout](bench/SHARED-HELPER.md) experiments use independent controls and retain the normal engine.
   [Helper depth and worker tuning](bench/HELPER-TUNING.md) adds optional writing and cached-follow-up profiles.
3. Treat larger contexts and higher-precision full models as separate capacity experiments. Porting Strata's expert scheduler to Metal is a larger engineering project.
4. Investigate two-device execution later. The AMD desktop's memory does not automatically merge with Mac unified memory; networking and GPU support must be tested separately.

## References

The attached port plan predates native MTP support in the runtime pinned here. Avoid rebuilding those kernels or a custom draft loop until current upstream behavior has been tested. References: [Strata Mac fork](https://github.com/jinzy0623/Strata-macOS), [llama.cpp v0.6.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.6.0), [full model](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), [draft files](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/MTP).
