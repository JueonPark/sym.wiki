# Issue 267: automatic ordered-chain specialization

[Artifact catalog](Artifacts) · [Issue #267](https://github.com/JueonPark/sym/issues/267) · [PR #280](https://github.com/JueonPark/sym/pull/280)

**Qualification passed: 36 processes, 93,600 timed output checks and 3,600 additional consumer-output checks.** No failed or contaminated acceptance attempt occurred.

| Result | Observation |
| --- | --- |
| Original E1 completed H2D | All 36 medians improve over the matched old folded runtime; candidate beats materialization in 36/36, manual fusion in 30/36 and the fastest manual/Torch alternative in 28/36. |
| Large rank3 | One worker: 79.065 → 9.089 ms (8.70×). Eight workers: 16.745 → 5.590 ms (3.00×). |
| Large padding | 3.76×/3.94× completed speedups with one/eight workers. |
| Held-out cases | 14/16 completed medians improve. Quantize/dequantize fallback regresses 1.4%/1.9%. BF16 and long roundtrips retain losses to alternatives. |
| GPU consumers | Padding improves 3.31×/3.23×. Eight-worker dequantization regresses 7.5%, with direction varying across rounds. |
| Bounded costs | Runtime ELF `.text` grows 3,328 bytes; stage descriptor is 40 bytes; no per-shape executable cache. |

[Full results and limitations](https://github.com/JueonPark/sym/blob/d0004d8e41063deaa0ed4a5ccc79c7e2219ae715/bench/issue267/RESULTS.md) · [All 1,040 warm rows and setup/total tables](https://github.com/JueonPark/sym/blob/d0004d8e41063deaa0ed4a5ccc79c7e2219ae715/bench/issue267/TABLES.md) · [Frozen protocol](https://github.com/JueonPark/sym/blob/d0004d8e41063deaa0ed4a5ccc79c7e2219ae715/bench/issue267/PROTOCOL.md) · [AI review disposition](https://github.com/JueonPark/sym/blob/d0004d8e41063deaa0ed4a5ccc79c7e2219ae715/bench/issue267/REVIEW.md)

The source compiler is unchanged. Checked plan information selects bounded AOT
register pipelines and batches existing short transpose rows; fixed-width stores
reduce padding-fill overhead. Every requested numerical stage is retained.
The preserved manual roundtrip control simplifies repeated idempotent casts,
which explains part of its advantage on longer chains. No handwritten DLRM
producer is counted as automatic-codegen evidence.

Consumer tests cover one transferred weight matrix plus batch-32 linear+GELU,
not full-model/server throughput. Consumer activation/storage setup is outside
derived totals, and first calls share a process rather than separate cold GPU
contexts. Three rounds on one machine do not establish universal performance.
All remaining losses, setup costs, p95s and per-round variation are retained.

## Immutable package

- Identifier: `chains-issue267-2026-11-08-v1`
- Archive: `sym-issue267-2026-11-08-v1.tar.gz`
- Archive bytes: `42782635`; download pieces: `2` (at most 32 MiB each)
- Archive SHA-256: `6374e1cf4e637a32a6d411d976350c2b0aeb2337908e710ded41a3b57ee85330`
- Measurement revision: `18e12e30218a736bdbec121300f1eac97af9498a`
- Final source/report revision: `d0004d8e41063deaa0ed4a5ccc79c7e2219ae715`
- [Download manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/chains-issue267-2026-11-08-v1/manifest.json) · [Part/archive checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/chains-issue267-2026-11-08-v1/SHA256SUMS)

The archive includes 14,206 inventoried files plus their checksum manifest: final and baseline source, both exact host
runtimes, all accepted raw samples/audits/generated plans/Inductor caches,
excluded pilots, diagnostic profiles, original E1 control sources and regression
logs. All 2,520 measured plans match their hashes and materialization boundaries;
paired plans are identical across runtimes, workers and rounds. All final cache
inventories match recorded byte/file counts. No experiment Release is used.

## Anonymous download and CPU reanalysis

Download and file verification use Python's standard library. **Use CPython
3.10.12 for canonical byte-identical JSON reanalysis.** A Python 3.14 replay
changes 411 last-bit derived-cost JSON fields but reproduces all rendered tables
exactly; both outputs are preserved. Raw measurements and conclusions are unchanged.

```sh
python3 -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py', 'fetch_artifact.py')"
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/chains-issue267-2026-11-08-v1/manifest.json --output .
python3 -m tarfile -e sym-issue267-2026-11-08-v1.tar.gz .
cd sym-issue267-2026-11-08-v1
python3 -X utf8 -B -S scripts/verify.py .
python3.10 -X utf8 -B -S source/bench/issue267/analyze.py evidence/acceptance
python3 -c "import hashlib,pathlib; assert hashlib.sha256(pathlib.Path('evidence/acceptance/analysis.json').read_bytes()).hexdigest() == '6d158bb9e0480de2f0278ba1cd48dc035a1a96a72877c7b0aa414ad51b2dd59d'; assert hashlib.sha256(pathlib.Path('evidence/acceptance/tables.md').read_bytes()).hexdigest() == 'ed02a49cb19443f08ea4ce74be955cad3450dbd809ad864133502bd915f0bae2'; print('Byte-identical accepted analysis and tables')"
```

CUDA and Torch are unnecessary for saved-data verification/reanalysis. The
internal `SHA256-MANIFEST.json` covers every packaged file except itself; the
archive hash covers that inventory. The validator checks full membership,
source/runtime/input provenance, settings, correctness counts, cost fields,
process audits and observed cooldowns.

## Qualified GPU rerun

Follow the archive's `README.md`. Both measured runtimes are included; no runtime
overlay reconstruction is needed. The only external rerun dependency is the
unchanged compiler from the [issue 265 artifact](Artifacts-Issue-265), archive
SHA-256 `6b115c6a6aa7aff1b03191bf9e383a5ceb9849ffe3e7bac5e5a2ed130704e0e9`.
Verify its compiler binary with this package's `scripts/verify.py --compiler`.

Qualified environment: AMD EPYC 7351, RTX 2080 Ti, Python 3.14.7,
Torch 2.14.0+cu126, NumPy 2.5.3, pytest 9.1.1; helper builds use pybind11 3.0.4.
The CPU mask 4–7,20–23 contains four physical cores and eight SMT threads on
NUMA node 1. The binary bindings are ABI-specific. Other builds need their own
qualification. Source snapshots and runtime/library hashes are included.

The runner enforces 60 observed quiet seconds before each qualification job,
serializes jobs and audits foreign CPU/build/GPU activity. Clean regressions
are retained. Contaminated attempts are preserved before an idle retry;
unexpected worker failures stop execution.

## Publication verification

Verified on 2026-11-08 using fresh anonymous downloads of this archive and the
pinned compiler dependency. All 14,206 inventoried files, 236 measurement source
files, both runtimes (48 baseline / 52 candidate files), and 2,520 plans match
their hashes. CPython 3.10.12 standard-library reanalysis reproduces
`analysis.json`, `tables.md` and the comparison summary byte for byte. Both
relocated runtimes pass two CPU numerical smoke cases with their loaded library
paths checked. All seven CI checks pass on final source `d0004d8`.

[Machine-readable verification](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/chains-issue267-2026-11-08-v1/verification.json)
links the public logs and records commands, hashes, dependency and CI results.
These checks verify the published evidence; they are not a new GPU campaign.
Issue #267 closes only when PR #280 merges.
