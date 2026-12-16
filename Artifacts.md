# Artifacts

This page contains artifacts. It is the canonical catalog for Sym experiment data,
results and reproduction instructions. Artifacts are hosted in this Wiki's separate
Git repository; GitHub Releases are reserved for software versions.

The historical packages and current qualification evidence are available below
without authentication. Original archives, manifests, source revisions and unfavorable
results are preserved. Choose one package to download; cloning the whole Wiki also
downloads every archive piece. New packages explicitly pin any shared dependencies.

| Artifact | Immutable identifier / source tag | Archive size | Download pieces |
| --- | --- | ---: | ---: |
| [November E1–E5 experiments](https://github.com/JueonPark/sym/wiki/Artifacts-Experiments-2026-11-04) | `experiments-2026-11-04-v1` | 70.6 MB | 3 |
| [Issue 263: completed-request attribution](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-263) | `profile-issue263-2026-11-07-v1` | 244.6 MB | 8 |
| [Issue 264: prepared native groups](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-264) | `prepared-groups-issue264-2026-11-07-v1` | 202.5 MB | 7 |
| [Issue 265: automatic guarded preparation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-265) | `automatic-prepared-issue265-2026-11-07-v1` | 150.4 MB | 5 |
| [Issue 266: budgeted output lifetimes](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-266) | `memory-issue266-2026-11-08-v1` | 21.4 MB | 1 |
| [Issue 267: automatic ordered-chain specialization](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-267) | `chains-issue267-2026-11-08-v1` | 42.8 MB | 2 |
| [Issue 268: bounded GPU-region replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-268) | `replay-issue268-2026-11-08-v1` | 178.8 MB | 6 |
| [Issue 269: consumer-aware KV layout elimination](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-269) | `consumer-layout-issue269-2026-11-09-v1` | 217.2 MB | 7 |
| [Issue 274: matched application evaluation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-274) | `evaluation-issue274-2026-11-28-v1` | 3.1 MB | 1 |
| [Issue 302 — Qwen3-4B KV offload and serving, English edition](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) | `qwen-serving-issue302-2026-12-14-v2` | 58.3 MB | 2 |
| [Issue 311: completed caller and review evidence](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311) | `sym-issue311-2026-12-16-v1` | 1.7 MB | 1 |

Each package page provides a standard-library download command, per-piece and full
archive SHA-256 checks, original-file verification and reproduction instructions.
Archives are split into pieces of at most 32 MiB. Historical assembled files
remain byte-identical to their former release assets, and their source Git tags
remain available. New artifacts identify their source commits directly.

[Machine-readable catalog](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/catalog.json) · [Download helper](https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py) · [Artifact management](https://github.com/JueonPark/sym/wiki/Artifact-Management)

## Interpretation

These packages describe different stages of the research. The November baseline
contains matched regressions and negative memory/concurrency results; #263 attributes
overheads; #264 qualifies targeted prepared-group improvements; #265 adds guarded
automatic execution but remains slower than matched Torch and stays opt-in.
Use each version's report and protocol when interpreting measurements. Migration
changes hosting, not experiment membership, results or scientific claims.

[Migration verification](https://github.com/JueonPark/sym/wiki/Artifacts-Migration-2026-11-07) — public downloads, original file checks and exact saved-data reanalysis.

The [issue 266 qualification](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-266) recovers a failing partial-residency cell and reduces selected memory peaks, with higher latency and unchanged MoE peaks. Its full 360-job matrix retains 24 actual OOMs; use the matched controls and reported setup/lifetime costs when interpreting the capacity benefit.

The [issue 267 qualification](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-267) improves all 36 original E1 completed medians and wins 28 comparisons against the fastest alternative. It retains held-out losses and a 7.5% dequant-consumer regression; read its setup boundaries and canonical-analysis interpreter pin.

The [issue 268 qualification](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-268) confirms reduced launch overhead but no qualified end-to-end Sym win. It preserves all 288 arms, six OOMs, shape/budget fallbacks and setup/memory costs. Replay remains opt-in.
