# Sym experiment artifact — 2026-11-04 campaign, version 1

This Wiki artifact shares the evidence referenced by [optimization roadmap #261](https://github.com/JueonPark/sym/issues/261), [full-paper roadmap #262](https://github.com/JueonPark/sym/issues/262), and their sub-issues. It contains the original recorded experiments, including negative results, failed attempts, and OOMs. Packaging does not constitute a new benchmark run.

## Download and verify

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts) · [File manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/manifest.json) · [Original archive/guide checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/SHA256SUMS)

This is the complete original archive, including raw records, runtime binaries,
compiler caches, traces and manifests. Its bytes and SHA-256 are unchanged.
It is stored here in 3 ordered pieces of at most 32 MiB each.
The helper verifies each piece and the assembled archive, and refuses to overwrite
a different existing file. Python 3.10+ and an internet connection suffice to download;
no GitHub login or access to the author's machine is required.

```sh
curl -fL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/manifest.json --output .
tar -xzf sym-experiments-2026-11-04-v1.tar.gz
```

Complete archive: **70,572,047 bytes**. SHA-256:

```text
2c74fb19fb46abff47058ccec9f5ba2bba794e7f93c39fcc4edeb9db6d220328
```

Verify the extracted original inventory before reanalysis:

```sh
python3 sym_experiments_261104/00_protocol/manifest.py sym_experiments_261104 --verify
```

Expected: 17,264 inventoried files, 374,696,434 inventoried bytes and `verified: true`.

## Manual download and provenance

| Piece | Bytes | Download |
| --- | ---: | --- |
| 1 | 33,554,432 | [sym-experiments-2026-11-04-v1.tar.gz.part-001](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/sym-experiments-2026-11-04-v1.tar.gz.part-001) |
| 2 | 33,554,432 | [sym-experiments-2026-11-04-v1.tar.gz.part-002](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/sym-experiments-2026-11-04-v1.tar.gz.part-002) |
| 3 | 3,463,183 | [sym-experiments-2026-11-04-v1.tar.gz.part-003](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/sym-experiments-2026-11-04-v1.tar.gz.part-003) |

If downloading the pieces manually, verify them with [PARTS-SHA256SUMS](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/PARTS-SHA256SUMS), then concatenate them in numeric order with `cat sym-experiments-2026-11-04-v1.tar.gz.part-* > sym-experiments-2026-11-04-v1.tar.gz` and check the complete SHA-256 above. The original `SHA256SUMS` covers both the assembled archive and the [historical ARTIFACT_GUIDE.md](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/experiments-2026-11-04-v1/ARTIFACT_GUIDE.md); download that historical guide too if using `sha256sum -c SHA256SUMS`.

The archived guide and documents inside the archive are preserved historical bytes.
Their old Release URLs or private-repository instructions are superseded by this page
and the [artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts). The source Git tag `experiments-2026-11-04-v1` is retained;
[its pinned commit](https://github.com/JueonPark/sym/commit/2617ba166f98a7476a5f472d829a573317fc0cfb) is independent
of the retired GitHub Release. This migration does not change measurements or claims.

## Evidence index

All paths below are relative to the extracted `sym_experiments_261104/` directory.

| Directory | Contents and accepted coverage |
| --- | --- |
| `00_protocol/` | Environment, build and source provenance, hardware records, baseline validation, manifests, and `final-campaign-audit.json`; 59 baseline GPU tests |
| `01_folding/` | True materialization, folded execution, and manual fusion; 36 configurations, five rounds, 129,600 checked timed outputs |
| `02_fp16_attribution/` | Matched kernels, KV grouping, and weight-prefetch windows; 42 configurations, five rounds, 12,600 checked timed outputs |
| `03_dynamic_shapes/` | Shape revisits, automatic capture, explicit caches, and live parameters; four workloads × six paths, five rounds, 7,200 checked outputs |
| `04_memory_budget/` | Physical VRAM budgets and resident/partial/full-offload controls; 120 main and six accepted supplemental processes, 2,160 checked outputs; OOMs preserved |
| `05_lifecycle_concurrency/` | Cold/setup/warm/revision/retirement costs and fixed-burst concurrency; 24 lifecycle and 36 concurrency processes, three rounds, 11,520 checked outputs |

There are **163,080 accepted output checks** in total; pilots are excluded. Each experiment's README explains numerical tolerances, exact-equality checks, exclusions, aggregation, and limitations. Start with the per-experiment READMEs, `review.md` where present, and the summary/contrast CSVs. The original top-level `README.md`, `PLAN.md`, `progress.md`, and `sym-benefit-assessment.md` include Korean text; they are retained verbatim as provenance. This guide provides an English overview.

## What the evidence supports

- **Folding:** Lower paired median than true materialization in 35/36 configurations. However, manual fusion has a lower median-of-process-medians in 31/36; materialization removal does not establish superior generated-kernel quality.
- **Matched FP16:** Sym is 4.6–10.9% slower in all eight primary comparisons when kernels, grouping, and prefetch opportunities are matched. Kernel and scheduling improvements must not be added as independent causal shares.
- **Dynamic shapes:** No further compile callback occurs after the first shape cycle, and explicit shape caching helps some workloads. The automatic path is still more expensive than eager Torch; explicit fast-path reuse is a separate result.
- **Memory budgets:** Both full-offload paths succeed when 768 MiB of weights exceed a 512 MiB physical budget. Sym's observed GPU peak is 12 or 32 MiB higher in successful matched pairs, and one partial-residency condition succeeds only with Torch. The packed resident supplement preserves both its successful short-context and failing long-context cases.
- **Lifecycle/concurrency:** Sym's total lifecycle cost is higher in all 12 paired rounds; burst throughput is lower and p95 is higher in all 18 paired rounds. Output ownership and native-resource cleanup were validated, but do not establish a general performance or memory advantage.

These findings concern the measured synthetic workloads on an AMD EPYC 7351/RTX 2080 Ti system. They do not establish performance on another GPU architecture, full BF16 models, or sustained open-loop serving. Sampled memory peaks are lower bounds on transient peaks, not exact allocation decompositions.

## Source and environment provenance

- Sym source: [`2617ba166f98a7476a5f472d829a573317fc0cfb`](https://github.com/JueonPark/sym/commit/2617ba166f98a7476a5f472d829a573317fc0cfb). The artifact tag points to this commit.
- Paper snapshot used for the assessment: `81baf945df226722db891cd74751287e4593178f`. The separate paper repository is not bundled here.
- Recorded environment and binary/frontend hashes: `00_protocol/provenance.json`, `final-runtime-verification.json`, `build.log`, and the hardware text files.
- Original protocols and commands: `00_protocol/README.md` and each experiment's `README.md`.

## Reanalysis and fresh benchmark runs

Downloading, reading raw records/CSVs, and checking hashes require no GPU. Analysis and plotting have their own dependencies documented in the experiment sources and `00_protocol/plot-environment.log`. Run analyses on a working copy: some scripts regenerate summaries in place, which changes the verified snapshot.

Fresh GPU measurements require a compatible Linux/CUDA/Torch environment and a build of the pinned Sym commit. Follow the [pinned build instructions](https://github.com/JueonPark/sym/blob/2617ba166f98a7476a5f472d829a573317fc0cfb/docs/getting-started.md) and the recorded experiment commands, rebuilding native helpers for the target environment. The shipped compiler caches and helper binaries are provenance, not portable substitutes for that build.

The recorded harness contains machine-specific paths and CPU affinity. Before a fresh run, adapt a **working copy** of `00_protocol/env.sh`, `run_gpu.sh`, `serial.py`, experiment build scripts, and any hardcoded repository paths to your checkout, Python interpreter, LLVM/CUDA installation, GPU, and CPU topology. In particular, the original `/home/jueonpark/sym` and `/tmp/sym-210-venv/bin/python` paths are historical configuration, not requirements to access this artifact. Search the working scripts for these paths before execution. This Wiki publication makes the complete evidence accessible; it does not claim an already-qualified, one-command portable benchmark environment.

Preserve the original paired controls, numerical contracts, physical memory budgets, process isolation, and acceptance protocols. Write new runs to a separate output directory and compare the new environment/provenance explicitly. Do not overwrite the recorded accepted data or relabel new measurements as the original campaign.

## Versioning

Cite the tag `experiments-2026-11-04-v1` and the archive's SHA-256 from `SHA256SUMS`. Treat this as a frozen evidence snapshot; publish corrected or extended data under a new artifact version. This is an experiment archive, not a new Sym software version. No DOI is assigned.
