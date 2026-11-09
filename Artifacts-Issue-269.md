# Issue 269: consumer-aware KV layout elimination

[Artifact catalog](Artifacts) · [Issue #269](https://github.com/JueonPark/sym/issues/269) · [Issue #251](https://github.com/JueonPark/sym/issues/251) · [PR #282](https://github.com/JueonPark/sym/pull/282)

**Qualification is complete; no qualified end-to-end Sym performance win is established.**

This default-off optimization removes private inverse KV layout copies before
fresh concatenation. It provides a guarded FX rewrite, an explicit packed wire
restore API, and immutable eligibility/cost records. Torch controls receive the
same lowering and replay opportunities. Existing Inductor fusion is not a
Sym-specific benefit.

| Completed campaign | Result |
| --- | --- |
| Model arms | 162 across three independent rounds |
| Successful model arms | 162 |
| Actual model OOMs | 0 |
| Supplementary shape/variant/round rows | 90 |
| Actual supplementary OOMs | 6 |
| Matched-mode parent targets passing in all three rounds | 0/24 |
| Qualification contamination exclusions | 0 |
| Separate diagnostic jobs / retained contaminated diagnostic attempts | 17 / 12 |

[Full results](https://github.com/JueonPark/sym/blob/fc2c1bf5099f9cfe0fe8e5a2d923b331a494a45e/bench/issue269/RESULTS.md) · [Complete tables](https://github.com/JueonPark/sym/blob/fc2c1bf5099f9cfe0fe8e5a2d923b331a494a45e/bench/issue269/TABLES.md) · [Protocol](https://github.com/JueonPark/sym/blob/fc2c1bf5099f9cfe0fe8e5a2d923b331a494a45e/bench/issue269/PROTOCOL.md) · [Review disposition](https://github.com/JueonPark/sym/blob/00ea42e50238c9a7e9d06776bde0abccfd2b7433/bench/issue269/REVIEW.md)

The full report compares the lowered candidate with both transparent copies and
the stronger existing native batched inverse conversion, then with the fastest
observed Torch offload alternative. It reports resident execution separately.
Matched-mode wins alone do not qualify a benefit over the strongest alternative.
Kernel/allocation profiles, unchanged wire traffic, consumer losses, setup and
compilation, p95, memory pressure, replay admission and unfavorable outcomes remain
available. Three rounds on one machine do not qualify other hardware or runtimes.

## Immutable package

- Identifier: `consumer-layout-issue269-2026-11-09-v1`
- Archive: `sym-issue269-2026-11-09-v1.tar.gz`
- Archive bytes: `217212575`; parts: `7` (at most 32 MiB each)
- SHA-256: `65a412945300825929c82022620ebbee88cd2449a7882439b95761d655ac52f9`
- Frozen measurement/runtime/diagnostic revision: `510889bbc9a8060e914a8ec0ac3f22fd4e2ce208`
- Packaged source/report revision: `fc2c1bf5099f9cfe0fe8e5a2d923b331a494a45e`
- [Manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/consumer-layout-issue269-2026-11-09-v1/manifest.json) · [Archive and part checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/consumer-layout-issue269-2026-11-09-v1/SHA256SUMS)

The archive contains 46,036 inventoried files: final source,
exact executed sources/runtime, original controls, every accepted record and
audit, compiler caches, separate diagnostic profiles, excluded attempts and
development pilots, analysis, and regression logs. The native runtime is unchanged
from #267, SHA-256
`28de8f98dd0f3f6d2f842de11e039c848641e5f2d375963fe37ebdd175c2cc58`.

## Anonymous download and saved-data reproduction

Use **CPython 3.10.12** for canonical byte-identical analysis. Torch/CUDA are not
needed for download, inventory verification or saved-data reproduction.

```sh
python3 -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py', 'fetch_artifact.py')"
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/consumer-layout-issue269-2026-11-09-v1/manifest.json --output .
python3 -m tarfile -e sym-issue269-2026-11-09-v1.tar.gz .
cd sym-issue269-2026-11-09-v1
python3 -B -S scripts/verify.py .
python3.10 -B -S source/bench/issue269/analyze.py evidence/qualification --output reproduced
python3.10 -B -S scripts/profile_summary.py evidence/diagnostics reproduced/profile-summary.json
python3.10 -B -S scripts/render_tables.py reproduced reproduced/TABLES.md
python3.10 -B -S scripts/render_results.py reproduced reproduced/profile-summary.json reproduced/RESULTS.md
```

Compare the four generated analysis JSON files against `evidence/analysis/`,
the profile summary against `evidence/profile-summary.json`, and both Markdown
reports against `source/bench/issue269/`. The strict analyzer checks membership,
provenance, settings, numerical and held-output checks, observed eligibility,
stable warm compilation/capture, quiet gates and process audits. Diagnostic
profiles are verified separately and never used as qualification timings.
The inventory covers every packaged file except itself; the archive checksum
covers that inventory.

## GPU rerun and functional verification

The archive README provides portable commands. Qualified environment:
Python 3.14.7, Torch 2.14.0+cu126, NumPy 2.5.3, pytest 9.1.1, RTX 2080Ti,
AMD EPYC 7351 and driver 595.71.05. CPU mask 4–7,20–23 is four physical cores
and eight SMT threads. Native bindings are ABI-specific; other environments
need separate qualification.

The external compiler is from the [issue265 artifact](Artifacts-Issue-265),
archive SHA-256
`6b115c6a6aa7aff1b03191bf9e383a5ceb9849ffe3e7bac5e5a2ed130704e0e9`.
Keep its `sym-reloc-export` and sibling `sym-opt` together. The verifier's
`--compiler` option checks the compiler hash against measured provenance.

Set `LD_LIBRARY_PATH=ROOT/runtime/libreloc` and `CUDA_VISIBLE_DEVICES=0`, then run:

```sh
python scripts/verify_runtime.py ROOT --compiler COMPILER/sym-reloc-export --receipt receipt.json
```

Write the receipt outside the immutable package. This runs focused layout/wire
correctness tests and verifies that the loaded Python and native runtime paths
belong to the extracted package. It is separate from a new performance campaign.

## Publication verification

Anonymous download and the complete 46,036-file inventory passed. Four analysis
JSON files, the profile summary and both reports reproduced byte-for-byte using
CPython 3.10.12. The relocated CUDA runtime passed 39 correctness tests with one
expected skip, and its loaded Python/native paths belong to the extracted package.
The external launcher's initial interpreter-path error and corrected rerun are
both retained in the receipt logs; no packaged or measured source changed.

[Machine-readable receipt and verification logs](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/consumer-layout-issue269-2026-11-09-v1/verification.json)

Local source validation passed 1,571 Python tests (16 skips), 30 analyzer tests,
and a separate two-GPU device guard. The same independent reviewer completed
the source, evidence and public-artifact assessments with no remaining material
findings. The reviewer independently checked all 13 public receipt evidence files,
the archive checksum/size, the inventory and all seven reproduced outputs.
Issues #269 and #251 close only when PR #282 merges.

PR #282 is ready for review, with all seven CI checks passing on `00ea42e`.
That final commit records publication/review status only; the measured runtime and
archived reports are unchanged. The receipt includes the delivery checks and final
implementation ledger. No issue was manually closed and no PR was merged.
