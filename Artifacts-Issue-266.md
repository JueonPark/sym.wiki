# Issue 266: budgeted output lifetimes

[Artifact catalog](Artifacts) · [Issue #266](https://github.com/JueonPark/sym/issues/266) · [PR #279](https://github.com/JueonPark/sym/pull/279)

**Qualification passed: 360 jobs, 336 successes and 24 preserved actual OOMs.**
No terminal admission refusals or contaminated acceptance attempts occurred.
This is evidence for opt-in capacity control with latency costs.

| Result | Observation |
| --- | --- |
| E4 L32/context512/512 MiB, partial residency | Sym fresh fails 3/3; packing, recycling and adaptive each succeed 3/3. Adaptive reaches 444 MiB at 48.27 ms; fixed recycling reaches 484 MiB at 38.52 ms. |
| Matched E4 adaptive Torch | Also reaches 444 MiB, at 46.76 ms. Ordinary Torch fits at 504 MiB and 33.56 ms. |
| E5 decode, four callers | Sym fresh → adaptive: 956 → 526 MiB, but p95 157.82 → 243.97 ms. Matched adaptive Torch: 566 MiB and 192.13 ms p95. |
| Negative/neutral cases | MoE has no sampled memory reduction. Small Sym group delivery rises from 0.260 to 0.474 ms with no sampled memory reduction. All 24 policy OOMs remain in analysis. |

[Full results and limitations](https://github.com/JueonPark/sym/blob/6fb30b68e394a394fac74f74c002667d5105f249/bench/issue266/RESULTS.md) · [All 120 arms](https://github.com/JueonPark/sym/blob/6fb30b68e394a394fac74f74c002667d5105f249/bench/issue266/TABLES.md) · [Frozen protocol](https://github.com/JueonPark/sym/blob/6fb30b68e394a394fac74f74c002667d5105f249/bench/issue266/PROTOCOL.md) · [Ownership contract](https://github.com/JueonPark/sym/blob/6fb30b68e394a394fac74f74c002667d5105f249/docs/budgeted-transfer-memory.md) · [Review disposition](https://github.com/JueonPark/sym/blob/6fb30b68e394a394fac74f74c002667d5105f249/bench/issue266/REVIEW.md)

The E4 packed/recycle/adaptive arms also use packed resident preload, so
their difference from fresh includes both output packing and preload strategy.
E5/groups isolate packing without resident preload.

Physical peaks are sampled NVML increments, not exact transient maxima. E4 uses
the deployment window excluding the oracle; E5/groups use the warm loop including
checks. E5 p95 is request sojourn in finite eight-request bursts. Three rounds,
one GPU type and targeted fixed-policy ablations do not establish generality.
Group timing excludes the iterator's initial submission; the report preserves
that deferred review limitation. All preparation/first-call/retirement costs,
scoped counters, negative cases and excluded pilots are included.

## Immutable package

- Identifier: `memory-issue266-2026-11-08-v1`
- Archive: `sym-issue266-2026-11-08-v1.tar.gz`
- Archive bytes: `21429678`; download pieces: `1` (each at most 32 MiB)
- Archive SHA-256: `02279f5593c68370ffbb382ee36ba8f9aad753419d288857a6c28f5d37a89806`
- Measurement revision: `119bd7f587213967c1c3fd770dd6a71dcd14cc33`
- Final source/report revision: `6fb30b68e394a394fac74f74c002667d5105f249`
- [Download manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/memory-issue266-2026-11-08-v1/manifest.json) · [Part/archive checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/memory-issue266-2026-11-08-v1/SHA256SUMS)

The archive contains complete raw results, physical traces, process audits,
excluded pilots and exact measurement source inventories, final source/report,
regression/build/CI evidence, and a five-file runtime overlay. Unchanged large
runtime files are provided by a pinned existing Wiki artifact. No experiment
Release is used.

## Anonymous download and CPU reanalysis

Python 3.10+ and its standard library are sufficient for download and saved-data
analysis. The download helper checks every piece and the complete archive:

```sh
python3 -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py', 'fetch_artifact.py')"
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/memory-issue266-2026-11-08-v1/manifest.json --output .
python3 -m tarfile -e sym-issue266-2026-11-08-v1.tar.gz .
cd sym-issue266-2026-11-08-v1
python3 -X utf8 -B -S scripts/verify.py .
python3 -X utf8 -B -S source/bench/issue266/analyze.py evidence/acceptance > reanalysis-output.json
python3 -c "import hashlib,pathlib; assert hashlib.sha256(pathlib.Path('evidence/acceptance/analysis.json').read_bytes()).hexdigest() == '1b72b8138d08eb3ba43b32f765a21bf5edaed1903e35718ad353cb3aed4d4f09'; print('Byte-identical accepted analysis')"
```

The internal `SHA256-MANIFEST.json` covers every packaged file except itself;
the archive hash covers the inventory too. Reanalysis validates all 360 jobs,
executed settings, matching provenance, actual trace samples and reconstructed
peaks, correctness/held-output checks and retirement. CUDA and Torch are not
needed for this step. Use UTF-8 mode for consistent report bytes across locales.

## Qualified GPU rerun and shared dependencies

Read the archive's `README.md` for full reconstruction/rerun instructions. GPU
reruns require the qualified Linux x86_64 environment: Python 3.14.7, Torch
2.14.0+cu126, RTX 2080 Ti, GPU0, CPUs 4–7,20–23, and the original CUDA 12.5
reservation-helper library. The original numerical/control extension and
archived native bridge are ABI-specific.

| Dependency | Required for | Archive SHA-256 |
| --- | --- | --- |
| [Original E1–E5 artifact](Artifacts-Experiments-2026-11-04) | GPU inputs and numerical/Torch controls | `2c74fb19fb46abff47058ccec9f5ba2bba794e7f93c39fcc4edeb9db6d220328` |
| [Issue 265 artifact](Artifacts-Issue-265) | Base `runtime/reviewed` | `6b115c6a6aa7aff1b03191bf9e383a5ceb9849ffe3e7bac5e5a2ed130704e0e9` |

Copy the #265 runtime to a new directory and apply this package's
`runtime-overlay/`. The overlay changes the Torch storage bridge and four
Python files; compiler/conversion runtime bytes remain unchanged. Run
`scripts/verify.py` with `--runtime` and `--inputs` to verify reconstructed
measurement dependencies. Fetch source ref `refs/pull/279/head` and check out
the recorded measurement revision before invoking the runner. The runner
requires a Git checkout; the source snapshot alone supports CPU reanalysis.

`--wait-for-idle` requires 60 quiet seconds and detects foreign build/GPU work
and sustained CPU activity. Clean OOM/admission results are retained. A
contaminated completed attempt is preserved with checksums before retry;
unexpected worker errors stop execution. Pilot data never enters acceptance.

## Publication verification

Verified on 2026-11-08 using fresh anonymous downloads of this archive and both
pinned dependencies: all 3,465 packaged files, 72 measurement source files,
53 reconstructed runtime files and 24 original input files match their hashes.
Standard-library-only CPU reanalysis reproduces both `analysis.json` and
`tables.md` byte for byte. All seven CI checks pass on final source `6fb30b6`.

[Machine-readable publication verification](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/memory-issue266-2026-11-08-v1/verification.json)
records checksums, commands, dependencies and CI links. This verifies the
published evidence; it does not constitute a new GPU campaign. Issue #266 closes
only when PR #279 merges.
