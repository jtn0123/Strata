# Lightweight Mac integration and isolated candidates

October 16, 2026 (PDT), from `a46ad5bd` on `mac-m5-lab`. The user authorized work that can run while heavy background processes continue. All checks ran sequentially at reduced CPU priority. No native compilation, model load, GPU run, package install, large download, model hash scan, service restart or power-mode change occurred.

## Integrated: optional process footprint observation

`scripts/process_memory.py` reads the requested PID through macOS `proc_pid_rusage(RUSAGE_INFO_V4)`. The structure matches the public [Apple header](https://github.com/apple/darwin-xnu/blob/main/bsd/sys/resource.h) and was checked against the installed SDK. The binding is cached; sampling does not spawn a process or request a privileged task port. A read-only observation of a small Python process succeeded on this Mac.

The existing owned-process monitor records current footprint, process-lifetime peak footprint, source/status and unavailable/error information alongside RSS/VMS. Its summary separates the peak observed during monitoring from the process-lifetime peak. Exit samples do not query a potentially reused PID. Unsupported systems, missing symbols, denied access and exited processes leave the optional values unavailable; they do not invent zeros or disable the existing pressure, swap, headroom or cleanup guards.

The metrics endpoint reuses the guard's bounded fresh-file read; it starts no second sampler. The Monitor UI displays footprint separately and clears it when a newer sample omits it. Exported numeric resources include footprint, lifetime peak and a null compressed-byte field.

**Limits:** footprint and RSS overlap and must not be added. Kernel footprint accounting can omit clean mapped model pages, so it is not a total-model memory gauge. The PID rusage API does not expose compressed bytes separately. Compression stays explicitly unavailable; the coordinator's own task memory is never labeled as the engine's. This does not measure the full model's memory or sampler overhead during inference. Existing servers keep their loaded code until the user next launches them normally.

## Integrated: read-only setup plan

```sh
.venv/bin/python scripts/provision.py --plan
```

The new mutually exclusive mode returns before the strict provisioning preflight and every mutating action. `scripts/setup_preflight.py` checks:

- native ARM64 macOS and the executing Python 3.12 interpreter;
- runtime revision/repository/build-flag settings and the default engine's patch identity;
- bounded metadata paths, modified-source path references and helper feature compatibility;
- hash-frozen dependency locks against direct requirements, plus installed distribution versions;
- tool path presence and default model file existence/sizes, using stat only.

Metadata reads are capped at 2 MiB per file. No source directory or native binary is executed. Intentional external `vendor` directory links are accepted as source references; metadata files that would escape the lab are refused. Missing model files/dependencies/tools are warnings; invalid metadata, patch drift, lock drift and model-size mismatches fail. JSON always reports `ready_to_launch: false` and `model_bytes_read: false`. The check passed on the current linked lab layout without reading weights.

This plan does not replace the existing `--check-only` source/build-receipt checks, model SHA256 verification, Metal compiler checks or clean provisioning. A matching size is not proof of model identity. A fresh clone still requires the documented build/download/derivation chain in a separate window.

## Prepared: experimental Responses input contract

`scripts/responses_contract.py::prepare_chat_request` is a pure, disabled-by-default converter requiring explicit `experimental=True`. It is not imported by the live handler and does not register `/v1/responses`.

It preserves text-message order and instructions, maps a narrow sampling/output-limit subset, converts custom function definitions, and retains function-call IDs and matching tool outputs. It refuses unknown fields, unsupported modalities/stateful controls, strict schema enforcement, malformed JSON arguments, unmatched or repeated tool outputs and duplicate calls/tools. The source contract uses [official OpenAI migration guidance](https://developers.openai.com/api/docs/guides/migrate-to-responses); Responses also has a separate [streaming event protocol](https://developers.openai.com/api/reference/resources/responses/streaming-events).

This is request preparation, not a working Responses endpoint or qualified tool support. Next steps are response envelopes/SSE events, queue/error/disconnect/cancel ownership, native template/tool-result parsing and real model acceptance. The normal Mac template still refuses tools/images. No HTTP route or launcher setting was added to suggest otherwise.

## Prepared: two independent native candidates

[CANDIDATES.json](CANDIDATES.json) binds the parent base revision, kept patch identity, upstream PR heads, candidate hashes and every changed file's before/after SHA256. The kept engine's source provenance was checked before and after preparation. The candidates are separate patches, each applied on top of `m5-small-stack`; do not stack them during qualification. Their upstream code uses the repository's `patches/LLAMA-LICENSE.txt` license.

- [Checkpoint reuse](checkpoint-reuse.patch), from [llama.cpp #30683](https://github.com/ggml-org/llama.cpp/pull/30683), head `aea631747092bdc6422d1462cb609647b104b4a5`: upstream logic unchanged, diff regenerated against the kept source. It reuses an existing valid checkpoint at the same token position and memory range before serializing again.
- [Metal HC gate fusion](hc-gate-fusion.patch), from [#30680](https://github.com/ggml-org/llama.cpp/pull/30680), head `0df3a2db84655f928f1f3741d140042a364f6d18`: adapted the declaration context around our existing ten-expert reduction. Upstream eligibility/math logic is unchanged, and the kept reduction declaration remains intact.

Both patches pass forward apply checks against the kept source and reverse apply checks in temporary source copies. No vendor file, registered engine manifest, build receipt or maintained profile was edited. They are **uncompiled and unmeasured**. Text compatibility does not establish compile correctness, output parity, memory behavior or speed.

Before adopting either, build it alone in a separate source directory. Check checkpoint target/helper/speculative state, restore/edit/regenerate/eviction/cancel behavior for the first candidate; check eligibility, fallback, decode/prompt/tail shapes and CPU-reference math for the Metal candidate. Then use the frozen, quiet-host model protocol in the [upstream refresh](../20261016-upstream-refresh/REPORT.md). Router attribution remains first in the existing measurement queue; MLX top-ten selection is not ported on the assumption that sorting owns the entire router cost.

## Validation

- 630 guarded offline tests pass. The gate denies network/socket/native-tool execution apart from local temporary Git fixtures. The new reader, planner and converter have 100% line/branch coverage in that run.
- All existing per-file coverage floors and the 94% line / 88% branch aggregate floors are preserved, with 43 maintained modules. Ruff lint/format and mypy pass with no size warnings.
- 32 separate tiny-process/loopback checks pass, covering owned cleanup and HTTP intake with a mock engine. The 47 browser tests and browser lint pass, including footprint display and stale-value clearing.
- A staged-source export passes the same 630 guarded offline tests, coverage gate, 43-module lint/format/type checks and 47 browser tests. Its source fingerprint matches the working tree. It reuses installed dependencies and the existing pinned vendor shell/GGUF library; this is not fresh provisioning. Final read-only checks confirm the kept engine's source provenance and both candidate patch identities. Hosted CI, native compilation, physical browser/device rendering and real model qualification are outside this pass. There is no new TPS, latency or grade claim.
