# Sym #264: prepared groups qualification artifact

This artifact accompanies [issue #264](https://github.com/JueonPark/sym/issues/264) and the [versioned Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-264). Start with [the results page](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-264-Results) or `source/bench/issue264/RESULTS.md` and `GROUPS.md`. The production optimization reuses validated native group structure and moves completion aggregation into native counters. It preserves validation, accounting, fresh/held outputs, and failure handling.

All eight E2 conditions improve completed p50 by 2.24–10.28% versus frozen Sym; four beat matched Torch and four remain slower. E5 includes cold/revision costs, three caller counts, sampled memory increases, and inconclusive/regressive results. This is a targeted runtime improvement on one machine, not a general Sym or sustained-serving claim.

## Download and verify

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts) · [File manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/manifest.json) · [Original archive/guide checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/SHA256SUMS)

This is the complete original archive, including raw records, runtime binaries,
compiler caches, traces and manifests. Its bytes and SHA-256 are unchanged.
It is stored here in 7 ordered pieces of at most 32 MiB each.
The helper verifies each piece and the assembled archive, and refuses to overwrite
a different existing file. Python 3.10+ and an internet connection suffice to download;
no GitHub login or access to the author's machine is required.

```sh
curl -fL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/manifest.json --output .
tar -xzf sym-issue264-2026-11-07-v1.tar.gz
```

Complete archive: **202,537,327 bytes**. SHA-256:

```text
3d0a3a8c5dd70a6a54f37bbc9ac555eb59f1e0f005b66fd61e9d7adb9d7ccdd3
```

Verify the extracted original inventory before reanalysis:

```sh
cd sym-issue264-2026-11-07-v1
python3 - <<'PYVERIFY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('SHA256-MANIFEST.json').read_text())
for row in manifest['files']:
    path = Path(row['path'])
    assert path.stat().st_size == row['bytes'], path
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    assert h.hexdigest() == row['sha256'], path
print('Verified', len(manifest['files']), 'files')
PYVERIFY
```

## Manual download and provenance

| Piece | Bytes | Download |
| --- | ---: | --- |
| 1 | 33,554,432 | [sym-issue264-2026-11-07-v1.tar.gz.part-001](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-001) |
| 2 | 33,554,432 | [sym-issue264-2026-11-07-v1.tar.gz.part-002](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-002) |
| 3 | 33,554,432 | [sym-issue264-2026-11-07-v1.tar.gz.part-003](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-003) |
| 4 | 33,554,432 | [sym-issue264-2026-11-07-v1.tar.gz.part-004](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-004) |
| 5 | 33,554,432 | [sym-issue264-2026-11-07-v1.tar.gz.part-005](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-005) |
| 6 | 33,554,432 | [sym-issue264-2026-11-07-v1.tar.gz.part-006](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-006) |
| 7 | 1,210,735 | [sym-issue264-2026-11-07-v1.tar.gz.part-007](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/sym-issue264-2026-11-07-v1.tar.gz.part-007) |

If downloading the pieces manually, verify them with [PARTS-SHA256SUMS](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/PARTS-SHA256SUMS), then concatenate them in numeric order with `cat sym-issue264-2026-11-07-v1.tar.gz.part-* > sym-issue264-2026-11-07-v1.tar.gz` and check the complete SHA-256 above. The original `SHA256SUMS` covers both the assembled archive and the [historical ARTIFACT_GUIDE.md](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/prepared-groups-issue264-2026-11-07-v1/ARTIFACT_GUIDE.md); download that historical guide too if using `sha256sum -c SHA256SUMS`.

The archived guide and documents inside the archive are preserved historical bytes.
Their old Release URLs or private-repository instructions are superseded by this page
and the [artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts). The source Git tag `prepared-groups-issue264-2026-11-07-v1` is retained;
[its pinned commit](https://github.com/JueonPark/sym/commit/93bd3b85dfb26e708e96d064f0c8d42cb864d64c) is independent
of the retired GitHub Release. This migration does not change measurements or claims.

## Contents and accepted evidence

- `source/bench/issue264/`: final report, grouped ablation, protocol, compact result index, measurement scripts, standard-library analysis, and analysis tests. `source/` is the tracked Sym checkout; Git metadata and submodule contents are not included. No SVG was added to this PR.
- `evidence/groups-v1/`: all 25 accepted processes, 75 case/policy/process rows, raw completed and separate CPU-submission samples, diagnostics, audits, and frozen matrix/contract. Five independent rounds cover frozen baseline, legacy/eager, legacy/native, prepared/eager, and prepared/native. There are 22,500 completed samples, 7,500 CPU-submission samples, and 750 diagnostic requests.
- `evidence/acceptance-v1/`: all 135 accepted model processes (15 E2, 48 lifecycle, 72 bursts), 360 derived rows, numerical and held-output checks, audits, sampled physical-memory traces, and generated compiler caches. The 37,440 primary model requests comprise 14,400 E2, 5,760 lifecycle, and 17,280 burst requests.
- `evidence/groups-analysis.json` and `acceptance-analysis.json`: all 129 paired comparisons, including unfavorable controls, plus per-process summaries. The source `INDEX.json` pins these analyses and contracts by hash.
- `evidence/e2-accounting-checks.json`: 20 case/round checks of equal group/transfer/payload/dispatch accounting across the three Sym arms. `e5-retention-checks.json`: all 54 Sym burst processes retain stable native scratch; 18 prepared processes also retain stable group/view/cache/slot counts after warmup.
- `evidence/bootstrap/`: build/test logs, environment, original issue snapshot, and failure-test evidence. `final-verification.json` and `review-resolution.md` document the final validation and independent review. Test counts represent distinct recorded runs, not a single combined suite count.
- `runtime/baseline/`, `runtime/candidate/`: exact measured Linux binaries and Python package files. `runtime/reviewed/` contains the same native binaries with the final Python binding-error compatibility fix and the test fault shim. The only changed production file is `python/reloc_torch/prepared_group.py`; this later package was correctness-tested separately and was not used for the reported performance campaign. `RUNTIME_MANIFEST.json` binds them to each recorded campaign. `build-provenance/` includes CMake caches, compile commands, and build graphs when available.
- `dependency263/`: exact measured #263 Python/JSON harness files for inspection. It is not a full Git checkout; use the repository tag below for a new campaign.
- `licenses/`: Sym's Apache 2.0 license and LLVM/pybind11 notices. Torch, CUDA, and other third-party Python distributions are not bundled.

Only jobs in each `*-v1/matrix.json` contribute to acceptance. Pilots, provisional/interim analyses, and development scripts/logs are retained for audit but excluded from conclusions. Historical absolute paths identify the original launch/build; they are not required to read or reanalyze results. Launch environments were restricted to the runner's explicit environment allowlist.

## CPU-only reanalysis

No GPU, CUDA installation, native binary loading, or frozen-input download is needed. Use Python 3.14 for exact agreement with the recorded aggregation. Python 3.10+ can run the standard-library analyzer; differing floating-point summation may affect final digits. Analysis verifies every registered job's provenance, workload counts, oracles, close/resource checks, isolation audit, and E5 physical-trace digest.

```sh
python3 source/bench/issue264/analyze.py evidence/groups-v1 \
  --output reanalyzed-groups.json
python3 source/bench/issue264/analyze.py evidence/acceptance-v1 \
  --output reanalyzed-acceptance.json
```

Expected outputs: `75 rows; 21 comparisons; 0 missing jobs` and `360 rows; 108 comparisons; 0 missing jobs`. With Python 3.14, compare JSON objects:

```sh
python3 - <<'PY'
import json
for suite in ('groups', 'acceptance'):
    assert json.load(open(f'reanalyzed-{suite}.json')) == json.load(open(f'evidence/{suite}-analysis.json'))
print('Both complete analyses match')
PY
```

Optional analysis regression tests need pytest:

```sh
python3 -m pytest -q source/bench/issue264/test_analysis.py
```

The analyzer reads original records without rewriting them. The original campaign contracts remain unchanged even when the extracted files live at different paths.

## Run a new campaign

Two versioned source/input dependencies from the same public repository are required:

1. [Frozen E1–E5 input artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Experiments-2026-11-04). Download and verify its archive and manifest using its guide. Archive SHA-256: `2c74fb19fb46abff47058ccec9f5ba2bba794e7f93c39fcc4edeb9db6d220328`. Use the extracted `sym_experiments_261104` directory as `--artifact`.
2. [Published #263 harness tag](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-263), commit `351c4664b6796ae7cd58fed0854e56ec2e9fbecd`. Clone the tag because its existing provenance helper reads Git metadata. Its Python/JSON measurement helpers match the copies in this bundle. The optional #263 evidence archive SHA-256 is `d2df704545ff2a95f646dacaaef09683b03dca68e67d0e8e3ff71693f6dde5ab`; downloading that larger archive is unnecessary for this campaign.

```sh
git clone --branch prepared-groups-issue264-2026-11-07-v1 \
  https://github.com/JueonPark/sym.git sym-264
git clone --branch profile-issue263-2026-11-07-v1 \
  https://github.com/JueonPark/sym.git sym-263
cd sym-264
python3 bench/issue264/run.py \
  --artifact /path/to/sym_experiments_261104 \
  --harness /path/to/sym-263 \
  --baseline-build /path/to/sym-issue264-2026-11-07-v1/runtime/baseline \
  --candidate-build /path/to/sym-issue264-2026-11-07-v1/runtime/reviewed \
  --python /path/to/qualified-venv/bin/python \
  --suite groups --output /path/to/empty-groups-directory
```

The command uses the final reviewed package for a new qualification. To repeat the exact measured implementation instead, choose `runtime/candidate`. Use a separate empty output directory and `--suite acceptance --candidate prepared-native` for the 135-job E2/E5 matrix. Both source checkouts must contain Git metadata. A source archive alone supports saved-data analysis, not the new-run provenance helper.

The recorded binary environment is Linux x86-64, Python 3.14.7, Torch 2.14.0+cu126, CUDA runtime 12.6, CUDA compiler 12.5, EPYC 7351, and RTX 2080 Ti. GPU 0 and CPU affinity `4-7,20-23` are fixed; E5 subdivides CPU/thread budgets in its frozen workload. Interop threads are one, TF32 is disabled, and Inductor precision casts are emulated. Match the Python/Torch/CUDA ABI to load the bundled runtime and frozen control helper. These binaries are research artifacts, not portable installation packages.

To rebuild, initialize the Sym checkout's submodules and follow the repository build instructions, using `build-provenance/*/CMakeCache.txt` and `compile_commands.json` as the recorded configuration rather than copying their absolute paths. The candidate enables CUDA and the native Torch bridge, uses Release mode and disables NVTX. The optional all-target `bench/rtrack/dma_engine.cu` double-atomicAdd benchmark does not compile for the recorded sm_52 configuration; runtime/compiler/test targets built and passed. Changing the architecture, dependencies, workload topology, or runtime creates a new qualification; do not relabel it as the frozen baseline. The registered baseline rejects changed hashes. Candidate hashes are recorded anew.

Each output directory freezes the complete matrix, settings, input hashes, runtime files, and measurement helpers before measurement. Resume rejects contract changes. Work is serialized with fresh compiler caches and three-second GPU/build interference audits. Preserve and investigate incomplete or contaminated jobs before retrying. Do not combine campaigns with different contracts.

## Version and interpretation limits

Frozen runtime baseline: `2617ba166f98a7476a5f472d829a573317fc0cfb`. Measured prepared runtime implementation: `a351b0f7f2ce0673145374a7a734217c1d7045bd`. Acceptance harness at launch: `416c43b4888789ac2ddc58b25f2d606fad20a300`. The final source revision includes reporting, extra tests, and an error-only translation of native binding rejection to the existing `RuntimeError` contract; exact measured runtime and measurement-source hashes remain in each contract. See `review-resolution.md` for any review-stage changes and their relationship to the measured implementation.

Effects use process-paired bootstrap uncertainty; requests within a process are not independent replicates. With only three/five processes and one system, intervals are exploratory. Break-even is a steady-state extrapolation charging setup and first-request premiums, not a guarantee for all revision patterns. Native scratch, Torch allocator counters, sampled device memory, and RSS have overlapping scopes. In particular, decode's two/four-caller sampled application memory increases even when native scratch is unchanged. Metadata retention is bounded by handle/slot counts, without a separate host-byte budget. Current direct `TypedProgram.execute` and `PreparedWireWeights` paths retain their previous behavior. Broader automation/generality work in #248/#272/#274 remains open.
