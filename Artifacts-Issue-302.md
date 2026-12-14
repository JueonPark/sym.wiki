# Issue 302 — Qwen3-4B prefill and decode with repeated KV restores

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts) · [Issue #302](https://github.com/JueonPark/sym/issues/302) · [Baseline #297](https://github.com/JueonPark/sym/pull/297) · [Measured Sym path in PR #307](https://github.com/JueonPark/sym/pull/307)

**[한국어 분석 보고서](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results)** · [전체 측정표](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Tables) · [GPU·CPU 병목 분석](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [실험 설계와 구현](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) · [재현 방법](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction) · [오프라인 비교 도구 ZIP](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/explore.zip)

**Reducing repeated KV traffic nearly halved 64K decode time.** For one 62-token response, retaining 18 of 36 layers on the GPU cut CPU-to-GPU reads from 559.9 to 284.4 GiB. Sym took 22.51 s before and 11.59 s after to reach the last token. Both paths read all layers for the first token, which took about 370 ms. A single-restore benchmark misses that difference.

**Sym had no consistent lead over pure PyTorch with the same policy.** Across 18 paired rounds with four 16K requests and redistribution of freed GPU space, each implementation won nine. The median throughputs were 18.32 and 18.69 tokens/s for Sym and PyTorch respectively. Both use asynchronous PyTorch copies on this pinned, packed path.

## Matched comparisons

Each row compares two Sym policies in one experiment. The last column applies the second policy to pure PyTorch. Medians include the first token and final transfer when measuring throughput. Decode cost excludes the first pass. The 16K hit includes 32 new input tokens and reading the first generated ID on the CPU.

| Workload and policy change | Metric | Sym before | Sym after | PyTorch after |
| --- | --- | ---: | ---: | ---: |
| 16K prefix hit, full restore → prefetch one layer ahead | First token, ms | 193.24 | 96.21 | 96.36 |
| 8K × 4, full writeback → save changed rows only | Decode, ms/token | 140.19 | 84.91 | 84.45 |
| 64K × 1, reread all → retain 18 layers, 62 tokens to EOS | Decode, ms/token | 362.88 | 184.00 | 183.13 |
| 32K × 2, reread all → retain 18 each and reassign freed space, 125 tokens to EOS | Tokens/s | 5.38 | 12.11 | 11.75 |
| 16K × 4, staged copy → direct restore into the caller's buffer, 17 tokens each | Tokens/s | 29.99 | 32.82 | 32.92 |
| 16K × 4, prefetch with eager decode → prefetch with CUDA Graphs, 279 tokens to EOS | Tokens/s | 20.53 | 35.60 | 36.01 |
| Six staggered requests, compute misses in place and reuse KV for the same owner, 393 tokens to EOS | Tokens/s | 21.21 | 23.60 | 22.78 |

The last three experiments use a local [experimental patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/slot_restore.patch) on a temporary copy of PR #307. The two 16K rows switch every four tokens. Their setup and validation took 2.53 s and 4.33 s respectively, outside the throughput window. In the final row, each request switches from turns of up to four tokens to turns of up to two after 24 decode steps. Graph preparation took 4.64 s outside the timing window.

Cold prefill is a separate cost. At 64K, pure PyTorch prefill with CPU export and two staging buffers took 40.95 s. Reusing the temporary MLP tensor in inference reduced this to 23.79 s. Packing just the current layer with the same tensor reuse took 24.17 s and left at least 853 MiB free, versus 337 MiB with two buffers. These measurements reflect memory pressure on the test GPU.

## Bottlenecks and next steps

1. **Reduce traffic first.** At 8K × 4, writing only new rows cut device-to-host KV writes per request from 18,520.88 to 6.61 MiB. Budget for the model, temporary tensors, prefetch and graphs before retaining layers. At 32K × 2, holding 18 layers each gave 10.14 tokens/s. Reassigning the freed space raised the median to 12.11 tokens/s and improved all six paired rounds.
2. **Avoid the second device copy.** A separate 16K trace of 32 decode tokens showed 72.18 GiB of staging copies removed. The direct destination improved throughput in all eight paired repeats at four tokens per turn. Before exposing `out=`, validate bounds and ownership, wait on the last consumer's completion event and test cancellation, failure, concurrent callers and different streams.
3. **Measure submission separately from completion.** For an 8K block, Sym and packed PyTorch took 203.60 and 44.50 μs to submit, then 46.14 and 46.00 ms in total. Try validating stable layouts once while checking lifetimes and ownership at each use. In a separate six-request probe, the 27.28 ms difference across 324 submissions was only 0.16% of elapsed time. Instrumentation reversed the ordering. The larger eager-decode gap remains partly unexplained.
4. **Track response gaps alongside throughput.** At 16K × 4, six tokens per turn gave 39.70 tokens/s and raised p95 of the longest gap per request from 343 to 448 ms. With mixed arrivals and two cold 4K misses, direct prefill and reuse cut restores from 164 to 139, while the same p95 rose from 1,138 to 1,472 ms. Test a wait limit and chunked prefill together with reuse.

[Prefill CSV](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/prefill.csv) · [Copy submission CSV](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/launch.csv) · [Policy comparisons](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/effects.csv) · [Paired repeats](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/cohort-pairs.csv) · [Graph setup costs](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/graph-costs.csv) · [Instrumented host timings](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/host-probe.csv) · [Run inventory](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/runs.json)

## Scope and checks

- One RTX 4070 Ti SUPER 16 GiB, Ryzen 7 7800X3D, WSL2, Python 3.14.7, PyTorch 2.14.0+cu126, Transformers 4.57.6, BF16 SDPA, Nsight Systems 2025.6.3. The harness ran Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` with SQuAD v2 development documents extended to 4K–64K prefixes. The dataset SHA-256 is `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.
- The main set contains 2,884 uninstrumented serving trials with 298,040 output tokens. There are separate sets of 2,120 prefill, export and restore records, 11 Nsight profiles and 36 instrumented host trials. Every timed run checked greedy token IDs. Validation runs also checked new K/V tensors in all 36 layers. The 64K reference uses layerwise PyTorch.
- The harness ran real transfers in one process with scheduled arrivals. Production queue saturation, fragmentation over long periods and cancellation remain open. An interrupted 4K pilot was excluded and rerun in full. Two launcher errors after completed trials and the retention criteria are documented in [reproduction notes](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction). The host breakdown excludes unreliable thread CPU times on WSL2.
- The study extends the single-restore workload in #297. The new schedulers, experimental buffer patch and model changes are local to this study. The report distinguishes fixed output budgets from generation to the end-of-sequence token (EOS).

## Immutable package

| Field | Value |
| --- | --- |
| Identifier | `qwen-serving-issue302-2026-12-14-v1` |
| Measured Sym checkout | [8811b1583ad9ac1dbbeb374a819bf32f129673c3](https://github.com/JueonPark/sym/tree/8811b1583ad9ac1dbbeb374a819bf32f129673c3) |
| Runtime and compiler base | [274e4d91e467abae04e2c0c97cc0de569965a6cc](https://github.com/JueonPark/sym/tree/274e4d91e467abae04e2c0c97cc0de569965a6cc) |
| Archive | `sym-issue302-2026-12-14-v1.tar.gz` · 58,335,873 bytes · [part 1](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/sym-issue302-2026-12-14-v1.tar.gz.part-001) and [part 2](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/sym-issue302-2026-12-14-v1.tar.gz.part-002) |
| SHA-256 | `7f2cd68e900bd0db7d39dd2f08bf8308641f148f995e31d6bd0cc1291424ea1e` |

[Download manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/manifest.json) · [Checksums for parts, archive and quick downloads](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/SHA256SUMS) · [Offline explorer ZIP](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/explore.zip)

The archive contains 344 checksummed files plus the inventory. The full report, 87 JSONL files, 103 CSV files, measurement drivers, prototype patch and HTML explorer retain their original bytes. Twelve logs have local paths normalized. Eleven fresh SQLite databases contain the CUDA and NVTX columns used for analysis. Raw Nsight captures and unrestricted exports contain process environment and device metadata and remain private. See `PUBLICATION.md` and `trace_export.py` for the exact scope. For a quick comparison, unzip the explorer and open `explore.html` locally. It contains 63 experiments and 266 policy entries.

## Anonymous download and CPU replay

Run in an empty directory with Python 3.10+ and standard shell utilities. The Wiki helper checks the size and SHA-256 of each part and the assembled archive. The first verification reprocesses all 11 event databases. The final verification checks the regenerated outputs against the file inventory.

```sh
set -eu
curl -fsSL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
printf '%s  %s\n' f8475b9b97513a113037a95a9d508787e74302c93a23fb9489ad735f4c7aabe2 fetch_artifact.py | sha256sum -c -
python3 -B -S fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/manifest.json --output .
printf '%s  %s\n' 7f2cd68e900bd0db7d39dd2f08bf8308641f148f995e31d6bd0cc1291424ea1e sym-issue302-2026-12-14-v1.tar.gz | sha256sum -c -
tar -xzf sym-issue302-2026-12-14-v1.tar.gz
cd qwen-serving
sha256sum -c SHA256SUMS
python3 -X utf8 -B -S verify.py --traces
python3 -X utf8 -B -S summarize.py
python3 -X utf8 -B -S traffic_analysis.py $(cat traffic-cases.txt)
python3 -X utf8 -B -S effects.py
python3 -X utf8 -B -S appendix.py
python3 -X utf8 -B -S explore.py
python3 -X utf8 -B -S verify.py
```

## GPU rerun

Use the [environment, paths and execution commands](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction) in `REPLAY.md`. Supply the pinned model, dataset, compiler, runtime and virtual environment separately. Place the study under `build/qwen-serving` in a separate workspace to preserve existing results. Run `python3 build/qwen-serving/replay.py` to list all 87 commands. Only `--execute` launches a GPU run. The drivers evolved during collection and the packaged versions retain the earlier modes.

## Publication verification

On 2026-12-14 an anonymous download of both pieces reproduced the archive hash. CPU replay with Python 3.10.12 checked all 11 event databases and 448 values in the report tables. All 344 file hashes matched before and after regenerating the summaries, tables and interactive explorer. The 87 JSONL files and 103 CSV files also matched the original study byte for byte. This check used saved measurements.

[Machine-readable publication verification](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v1/verification.json)
