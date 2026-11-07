# Sym #263: completed-request attribution artifact

This artifact accompanies [issue #263](https://github.com/JueonPark/sym/issues/263) and the [versioned Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-263). Start with [the results page](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-263-Results) or `source/bench/issue263/RESULTS.md`. The complete campaign has 150 processes (110 unprofiled and 40 diagnostic), 36,480 accepted timed requests, 570 process/arm summary rows, 122 comparisons, and 23 Nsight traces. It identifies a measurable report/accounting cost, but does not establish a general Sym advantage or introduce a production optimization.

## Download and verify

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts) · [File manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/manifest.json) · [Original archive/guide checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/SHA256SUMS)

This is the complete original archive, including raw records, runtime binaries,
compiler caches, traces and manifests. Its bytes and SHA-256 are unchanged.
It is stored here in 8 ordered pieces of at most 32 MiB each.
The helper verifies each piece and the assembled archive, and refuses to overwrite
a different existing file. Python 3.10+ and an internet connection suffice to download;
no GitHub login or access to the author's machine is required.

```sh
curl -fL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/manifest.json --output .
tar -xzf sym-issue263-2026-11-07-v1.tar.gz
```

Complete archive: **244,626,351 bytes**. SHA-256:

```text
d2df704545ff2a95f646dacaaef09683b03dca68e67d0e8e3ff71693f6dde5ab
```

Verify the extracted original inventory before reanalysis:

```sh
cd sym-issue263-2026-11-07-v1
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
| 1 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-001](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-001) |
| 2 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-002](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-002) |
| 3 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-003](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-003) |
| 4 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-004](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-004) |
| 5 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-005](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-005) |
| 6 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-006](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-006) |
| 7 | 33,554,432 | [sym-issue263-2026-11-07-v1.tar.gz.part-007](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-007) |
| 8 | 9,745,327 | [sym-issue263-2026-11-07-v1.tar.gz.part-008](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/sym-issue263-2026-11-07-v1.tar.gz.part-008) |

If downloading the pieces manually, verify them with [PARTS-SHA256SUMS](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/PARTS-SHA256SUMS), then concatenate them in numeric order with `cat sym-issue263-2026-11-07-v1.tar.gz.part-* > sym-issue263-2026-11-07-v1.tar.gz` and check the complete SHA-256 above. The original `SHA256SUMS` covers both the assembled archive and the [historical ARTIFACT_GUIDE.md](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/profile-issue263-2026-11-07-v1/ARTIFACT_GUIDE.md); download that historical guide too if using `sha256sum -c SHA256SUMS`.

The archived guide and documents inside the archive are preserved historical bytes.
Their old Release URLs or private-repository instructions are superseded by this page
and the [artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts). The source Git tag `profile-issue263-2026-11-07-v1` is retained;
[its pinned commit](https://github.com/JueonPark/sym/commit/351c4664b6796ae7cd58fed0854e56ec2e9fbecd) is independent
of the retired GitHub Release. This migration does not change measurements or claims.

## Contents

- `source/bench/issue263/`: English report, protocol, runner, interventions, analysis, tests, compact index, and SVG timelines. The source archive contains the tracked Sym checkout; Git submodule contents are not included.
- `evidence/campaign/`: all accepted process JSON, isolation audits, logs, sampler data, generated compiler caches, and 23 original `.nsys-rep`/SQLite exports. `matrix.json` defines acceptance membership. Diagnostic processes have `accepted: false` in their campaign job and are retained for attribution/overhead analysis.
- `evidence/summary.json`: all 570 process/arm rows, process-paired bootstrap intervals, definitions, and compact trace summaries. Each SQLite has a `.trace.json.gz` correlated request analysis.
- `evidence/matched-trace-checks.json`: all 24 E2 representative activity signatures, copy-byte counts, and group counts match their controls.
- `evidence/campaign/historical-qualification.json`: post-campaign review audit binding 150 original records, 150 isolation audits, and the matrix by hash. It validates execution settings and separately documents the retrospective workload-source check. Original records were not rewritten. New runs freeze an execution contract before launch; this sidecar authorizes offline analysis only.
- `evidence/bootstrap/`: hardware/software settings, tests, and probes. `evidence/excluded-runner-restart/`, pilots, and provisional summaries are excluded from acceptance. Read the final report/summary for conclusions.
- `evidence/final-input-verification.json`: original 17,264-file artifact and 41-file runtime verification. `runtime/` additionally includes the two Python package entry points checked against baseline source after the campaign; `RUNTIME_MANIFEST.json` distinguishes those checks.
- `evidence/review-resolution.md`: independent review findings and the validation applied to the fixes.
- `licenses/`: Sym's Apache 2.0 license and included LLVM/pybind11 notices. Third-party Python/Torch/CUDA/Nsight packages are not distributed here.

Accepted traces retain their original bytes and use a minimal launch environment. Pilot native Nsight reports with unrelated workstation/session metadata are omitted; copied pilot SQLite files have only their `DeviceEnvironment` row replaced. `METADATA_REDACTIONS.json` records original/published digests and verifies that all other tables retain identical content. Absolute paths in historical metadata identify the original run; readers do not need access to those paths.

## CPU-only reanalysis

No CUDA installation, original input download, or runtime binary loading is needed to inspect or recompute the saved results. Use Python 3.14 for exact agreement with the recorded aggregation. Python 3.10+ can run the standard-library analyzer; changes in floating-point summation can produce tiny last-digit differences (observed maximum absolute scalar difference 2.55e-11 between 3.10 and 3.14).

```sh
python3 source/bench/issue263/analyze.py evidence/campaign \
  --output reanalyzed-summary.json --traces
```

This regenerates derived `*.trace.json.gz` files beside the SQLite inputs, so perform file-manifest verification first or analyze a working copy. It leaves original process records and traces unchanged. SVG plots are already included. Re-rendering them with `timeline.py` additionally requires matplotlib; it is not a benchmark dependency. Nsight Systems can open the native reports for interactive inspection.

## Run a new campaign

The original frozen input artifact is a separate public Wiki artifact: [experiments-2026-11-04-v1](https://github.com/JueonPark/sym/wiki/Artifacts-Experiments-2026-11-04). Download and verify its archive and manifest using its guide. Its archive SHA-256 is:

```text
2c74fb19fb46abff47058ccec9f5ba2bba794e7f93c39fcc4edeb9db6d220328
```

New runs need a Git checkout because provenance reads the Git revision:

```sh
git clone --branch profile-issue263-2026-11-07-v1 https://github.com/JueonPark/sym.git sym-263
cd sym-263
python3 bench/issue263/run.py \
  --artifact /path/to/sym_experiments_261104 \
  --build /path/to/sym-issue263-2026-11-07-v1/runtime \
  --python /path/to/qualified-venv/bin/python \
  --nsys /path/to/nsys \
  --output /path/to/empty-campaign
```

The recorded binary environment is Linux x86-64, Python 3.14.7, Torch 2.14.0+cu126, CUDA runtime 12.6, and Nsight Systems 2024.2.3.38. Exact installed packages and machine settings are in `evidence/bootstrap/`. The GPU is an RTX 2080 Ti and CPU is an EPYC 7351, with GPU 0 and CPU affinity `4-7,20-23`. Match the Python/Torch/CUDA ABI to use the bundled binaries and frozen control extension. They are environment-specific research artifacts, not portable installation packages.

The frozen concurrency program also sets its internal caller CPU partition to this topology. A different machine/topology requires a separately qualified protocol. Rebuilding the runtime/native control helper produces new hashes; record that as a new qualification instead of overriding the strict baseline checks. Individual benchmark CLIs offer `--allow-new-build` for separate experiments, but the registered campaign/analyzer require the baseline inputs.

The runner fixes a launch/source contract before measuring and rejects changes on resume. It serializes jobs, rotates variants, uses fresh compilation caches, and samples foreign GPU/build activity every three seconds. Investigate and preserve incomplete/contaminated jobs before rerunning. Do not combine output directories with different contracts.

## Interpretation limits

Use unprofiled process-paired estimates for performance claims; counter/profiler runs have substantial measured overhead. Report materialization bypass intentionally drops detailed accounting and is diagnostic only. The intervals use three or five independent processes and are exploratory. Fixed eight-request bursts are not sustained serving. Native CPU internals remain partly opaque, and memory counters have distinct scopes. No sum of overlapping host/GPU durations is presented as removable latency. See the report for negative results, residual costs, and follow-ups #264–#269, #271, and #274.
