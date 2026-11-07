# Sym #265: automatic guarded prepared execution

This artifact accompanies [issue #265](https://github.com/JueonPark/sym/issues/265) and the [versioned Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-265). Start with [the results page](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-265-Results) or `source/bench/issue265/RESULTS.md`, its protocol and `source/docs/automatic-prepared-execution.md`.

The new opt-in backend connects captured compiler artifacts to bounded, guarded preparation and live binding. E3 repeated-window changes versus legacy automatic execution range from an 8.44% regression to an 18.70% reduction. The selected path takes 1.52–7.04 times as long as matched Torch; none of the eight E3 conditions beats its matched Torch control. Live dequantization gains are original-region fallback/admission effects. The default remains disabled. Held-out gains and small-request costs are reported separately; this is not a universal performance or full-paper claim.

## Download and verify

[Artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts) · [File manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/manifest.json) · [Original archive/guide checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/SHA256SUMS)

This is the complete original archive, including raw records, runtime binaries,
compiler caches, traces and manifests. Its bytes and SHA-256 are unchanged.
It is stored here in 5 ordered pieces of at most 32 MiB each.
The helper verifies each piece and the assembled archive, and refuses to overwrite
a different existing file. Python 3.10+ and an internet connection suffice to download;
no GitHub login or access to the author's machine is required.

```sh
curl -fL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/manifest.json --output .
tar -xzf sym-issue265-2026-11-07-v1.tar.gz
```

Complete archive: **150,367,629 bytes**. SHA-256:

```text
6b115c6a6aa7aff1b03191bf9e383a5ceb9849ffe3e7bac5e5a2ed130704e0e9
```

Verify the extracted original inventory before reanalysis:

```sh
cd sym-issue265-2026-11-07-v1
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
| 1 | 33,554,432 | [sym-issue265-2026-11-07-v1.tar.gz.part-001](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/sym-issue265-2026-11-07-v1.tar.gz.part-001) |
| 2 | 33,554,432 | [sym-issue265-2026-11-07-v1.tar.gz.part-002](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/sym-issue265-2026-11-07-v1.tar.gz.part-002) |
| 3 | 33,554,432 | [sym-issue265-2026-11-07-v1.tar.gz.part-003](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/sym-issue265-2026-11-07-v1.tar.gz.part-003) |
| 4 | 33,554,432 | [sym-issue265-2026-11-07-v1.tar.gz.part-004](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/sym-issue265-2026-11-07-v1.tar.gz.part-004) |
| 5 | 16,149,901 | [sym-issue265-2026-11-07-v1.tar.gz.part-005](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/sym-issue265-2026-11-07-v1.tar.gz.part-005) |

If downloading the pieces manually, verify them with [PARTS-SHA256SUMS](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/PARTS-SHA256SUMS), then concatenate them in numeric order with `cat sym-issue265-2026-11-07-v1.tar.gz.part-* > sym-issue265-2026-11-07-v1.tar.gz` and check the complete SHA-256 above. The original `SHA256SUMS` covers both the assembled archive and the [historical ARTIFACT_GUIDE.md](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/automatic-prepared-issue265-2026-11-07-v1/ARTIFACT_GUIDE.md); download that historical guide too if using `sha256sum -c SHA256SUMS`.

The archived guide and documents inside the archive are preserved historical bytes.
Their old Release URLs or private-repository instructions are superseded by this page
and the [artifact catalog](https://github.com/JueonPark/sym/wiki/Artifacts). The source Git tag `automatic-prepared-issue265-2026-11-07-v1` is retained;
[its pinned commit](https://github.com/JueonPark/sym/commit/b61fe92d278c594dbdbbee93acb64b24f62c0014) is independent
of the retired GitHub Release. This migration does not change measurements or claims.

## Contents

- `source/`: tracked source, documentation, report, fixed policy, measurement scripts and analysis tests. Git metadata and submodule contents are excluded. No SVG was added by this change.
- `evidence/selection-v1/`: 48 independent processes, 2,400 exact outputs, four disjoint selection chains, six arms and two rounds. This exploratory set alone chose the frozen 64 KiB/one-prior-occurrence policy. Selection is excluded from acceptance.
- `evidence/e3-v1/`: 96 processes (four cases, eight arms, three rounds), 5,760 exact outputs using the original 12-shape sequence repeated five times. Controls include Torch, Inductor, current automatic eager/Inductor and explicit fast reprepare/cache.
- `evidence/heldout-v1/`: 48 processes (four new chains, four arms, three rounds), 2,880 exact outputs; selected policy, always-prepared device-row control, legacy automatic and Torch. Shapes/chains were fixed before selection.
- Each campaign includes its immutable contract, all job records and isolation audits, logs, and compiler caches. The three `*-analysis.json` files contain complete comparisons, per-process costs, coverage and memory. Pilots/development logs are retained but excluded from acceptance.
- `runtime/baseline/` and `runtime/candidate/`: exact measured Python packages and native/compiler binaries. `RUNTIME_MANIFEST.json` binds all files to the campaigns. `runtime/reviewed/` contains the same binaries with the final constructor guard rejecting injected prepared adapters. Only `python/reloc_torch/backend.py` differs from the measured candidate; it was correctness-tested separately. See `evidence/final-verification.json` and `evidence/review-resolution.md`.
- `inputs/sym_experiments_261104/`: the exact E3 source and original provenance JSON from the [frozen input artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Experiments-2026-11-04). These are all external input files the #265 runner reads. `frozen-input-verification.json` verifies both against the original release manifest; original full archive SHA-256 is `2c74fb19fb46abff47058ccec9f5ba2bba794e7f93c39fcc4edeb9db6d220328`.
- `build-provenance/`: original native CMake cache, compile commands and build graph. All ten native/compiler/test binaries are byte-identical between the measured baseline and candidate. Only Python changes implement #265.
- `licenses/`: Sym, LLVM and pybind11 licenses. Python distributions, Torch and CUDA are not bundled. `evidence/environment/` records the qualified toolchain and Python package versions.

## CPU-only reanalysis

No GPU, native binary loading or third-party Python package is required. Use Python 3.14 to match recorded floating-point aggregation exactly. Python 3.10+ runs the standard-library analyzer; final digits can differ due to Python's summation behavior.

```sh
python3 source/bench/issue265/analyze.py evidence/selection-v1 --output reanalyzed-selection.json
python3 source/bench/issue265/analyze.py evidence/e3-v1 --output reanalyzed-e3.json
python3 source/bench/issue265/analyze.py evidence/heldout-v1 --output reanalyzed-heldout.json
python3 - <<'PY'
import json
for suite in ('selection', 'e3', 'heldout'):
    assert json.load(open(f'reanalyzed-{suite}.json')) == json.load(open(f'evidence/{suite}-analysis.json'))
print('All three complete analyses match')
PY
```

Analysis validates the full registered matrix, source/runtime/input/policy/environment provenance, exact and held-output oracles, resource retirement, native counts, cache bounds and interference audits. Expected matrices are 48/96/48 processes. Optional CPU regression tests require pytest:

```sh
PYTHONPATH=source python3 -m pytest -q source/bench/issue265/test_analysis.py
```

## Run a new campaign

The extracted source and input subset are sufficient; no original absolute paths or extra source checkout are required. Match the bundled binary ABI: Linux x86-64, Python 3.14.7, Torch 2.14.0+cu126, CUDA runtime 12.6, CUDA compiler 12.5, RTX 2080 Ti, EPYC 7351. The measured settings use GPU 0, affinity `4-7,20-23`, eight CPU threads, one interop thread, TF32 disabled and emulated Inductor precision casts. Change `--affinity` and `--device` for a different machine and record it as a new qualification.

From the extracted artifact root, set `QUALIFIED_PYTHON` to the matching interpreter and `NEW_RESULTS` to a new output directory:

```sh
"$QUALIFIED_PYTHON" source/bench/issue265/run.py \
  --artifact "$PWD/inputs/sym_experiments_261104" \
  --baseline-build "$PWD/runtime/baseline" --candidate-build "$PWD/runtime/candidate" \
  --python "$QUALIFIED_PYTHON" --suite e3 --rounds 3 --epochs 5 \
  --selected-policy admit_64k --output "$NEW_RESULTS/e3"
"$QUALIFIED_PYTHON" source/bench/issue265/run.py \
  --artifact "$PWD/inputs/sym_experiments_261104" \
  --baseline-build "$PWD/runtime/baseline" --candidate-build "$PWD/runtime/candidate" \
  --python "$QUALIFIED_PYTHON" --suite heldout --rounds 3 --epochs 5 \
  --selected-policy admit_64k --output "$NEW_RESULTS/heldout"
```

To qualify the final reviewed package, change `--candidate-build` to `"$PWD/runtime/reviewed"`; this creates a new campaign. To reproduce selection, use `--suite selection --rounds 2 --epochs 5` with a separate output directory. Do not retune from E3/held-out results and call them held out. Reanalysis reads saved evidence without rewriting original contracts. New runs freeze their own hashes and settings; resuming rejects changes.

For rebuilding, clone the retained source Git tag, initialize submodules and follow repository instructions with the recorded CMake settings. Release mode, CUDA and the native Torch bridge were enabled; NVTX was disabled. Do not copy absolute paths from the recorded build. The optional all-target `bench/rtrack/dma_engine.cu` double-atomicAdd benchmark has a pre-existing sm_52 build failure; the runtime/compiler/test targets built and passed. Bundled binaries are research artifacts tied to the recorded ABI.

## Interpretation and limits

The measured implementation is `09db6b4771fa509e8c4ead9057503c655f550fbe`; the measured harness is `975e854829a3ac0b564c707d0c8b38fdcd1485c0`; the baseline is merged main `ce0bbe3b2451737ec35765bb1051841f5d19fc3d`. Review-stage changes, if any, are documented separately, and measured runtime files remain immutable.

All primary times are completed calls. Cold first includes launch/import/configuration, CUDA initialization, owner setup and first call; full/repeated windows sum completed calls, while accounted-full adds setup and retirement. Input generation, oracle and diagnostic work are separately recorded. All arms import the frozen E3 module, including its unused Sym imports for Torch controls, so cold/RSS measurements include shared harness overhead. OS and CUDA driver JIT caches are retained. No concurrent GPU/build/packaging activity was accepted.

Process-paired 95% bootstrap intervals use 10,000 resamples and seed 265. Three independent process pairs on one machine are weak uncertainty evidence. Requests within one process are not independent replicates. Memory consists of phase snapshots of CUDA free memory, RSS and Torch counters, plus exact native retained-byte accounting; it is not a transient physical peak measurement. Captured-region exclusions and invocation fallback events have different denominators and must not be added into an invented coverage percentage.

Index execution still binds live indices every call and reports that cost; it does not claim native group reuse. Exact parameter snapshots guard native row legality; continually changing dequantization revisions fail reuse admission and run the saved original region. Source-byte admission can admit an indexed operation with a tiny output. Small selected operations remain 281–558 microseconds slower than Torch in the held-out examples. See the full report for every unfavorable control and acceptance mapping.
