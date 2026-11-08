# Issue 268: bounded GPU-region replay

[Artifact catalog](Artifacts) · [Issue #268](https://github.com/JueonPark/sym/issues/268) · [PR #281](https://github.com/JueonPark/sym/pull/281)

**Qualification is complete; no qualified end-to-end Sym performance win is established.**
This opt-in API captures explicit pure GPU regions with refreshed inputs/parameters,
bounded slots/private pools, copied outputs and safe retirement. CPU transforms,
transfers and routing remain outside capture; automatic FX partitioning is not provided.

| Observation | Result |
| --- | --- |
| Complete main campaign | 288 fresh-process arms, three rounds; 282 successes, six actual OOMs, no contamination exclusions |
| Numerical and retained-output checks | 41,760 main plus 5,400 supplemental checks of each kind; 1,248 main outputs checked after close |
| Sym on versus slots-off | All 45 successful per-round comparisons improve |
| Sym on versus unwrapped | Only 4/48 per-round wins; 1/16 positive cross-round medians |
| Parent E2 performance target | 0/8 replay variants and 0/24 tested variants pass |
| Four-caller decode | Slots-off OOMs in all six Torch/Sym rounds; on admits zero graphs and falls back; plain already fits |
| Eager launch-heavy supplement | On 0.246 ms versus off 0.541 ms and plain 0.308 ms |
| Fused Inductor supplement | On 0.246 ms versus unwrapped 0.120 ms; replay loses |

[Full results](https://github.com/JueonPark/sym/blob/e98be074f960e5ae5b5610798eebeaadf9136c8d/bench/issue268/RESULTS.md) · [Complete tables](https://github.com/JueonPark/sym/blob/e98be074f960e5ae5b5610798eebeaadf9136c8d/bench/issue268/TABLES.md) · [Protocol](https://github.com/JueonPark/sym/blob/e98be074f960e5ae5b5610798eebeaadf9136c8d/bench/issue268/PROTOCOL.md) · [Review disposition](https://github.com/JueonPark/sym/blob/e98be074f960e5ae5b5610798eebeaadf9136c8d/bench/issue268/REVIEW.md)

Setup/capture/first costs, p95s, memory, fallback, break-even and unfavorable cases
remain reported. E5 measures finite eight-request bursts, not steady server throughput.
Supplemental rows share a disk cache and include shape JIT spikes. Physical peaks are
sampled lower bounds; owner admission does not guarantee physical OOM avoidance.
The decode profile reduces ordinary launch calls but adds 160 copy-kernel events;
identical total work is not claimed. Three rounds on one machine do not qualify
other hardware, broader callables or an optimal slot/admission policy.

## Immutable package

- Identifier: `replay-issue268-2026-11-08-v1`
- Archive: `sym-issue268-2026-11-08-v1.tar.gz`
- Archive bytes: `178821395`; download pieces: `6` (at most 32 MiB each)
- SHA-256: `937ff44c7d3b8759000595c19360c91ad6adff03bf559617e23cdfdfc2893ecc`
- Frozen measurement/runtime/diagnostic revision: `1f0578c8eb5089eff807f96907a32dc1cc5fdaf1`
- Source/report revision: `e98be074f960e5ae5b5610798eebeaadf9136c8d`
- [Manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/replay-issue268-2026-11-08-v1/manifest.json) · [Archive and part checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/replay-issue268-2026-11-08-v1/SHA256SUMS)

The archive contains 30,146 inventoried files: complete source, exact executed
sources/runtime, original controls, all main/supplemental raw records and audits,
caches, profiles, excluded development campaigns, analysis and regression logs.
The unchanged #267 native runtime hash is
`28de8f98dd0f3f6d2f842de11e039c848641e5f2d375963fe37ebdd175c2cc58`.
No experiment Release or SVG in the source PR is used.

## Anonymous download and saved-data reproduction

Use **CPython 3.10.12** for canonical byte-identical analysis. CUDA and Torch are
unnecessary for download, inventory verification, analysis or table rendering.

```sh
python3 -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py', 'fetch_artifact.py')"
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/replay-issue268-2026-11-08-v1/manifest.json --output .
python3 -m tarfile -e sym-issue268-2026-11-08-v1.tar.gz .
cd sym-issue268-2026-11-08-v1
python3 -B -S scripts/verify.py .
python3.10 -B -S source/bench/issue268/analyze.py evidence/qualification --output reproduced/measurements.json
python3.10 -B -S scripts/render_tables.py reproduced reproduced/TABLES.md
python3.10 -B -S scripts/render_results.py reproduced reproduced/RESULTS.md
```

Compare the five generated analysis files against `evidence/analysis/` and both
rendered reports against `source/bench/issue268/`. The analyzer checks complete
membership, provenance, numerical/retention counts, matched settings, quiet gates,
audits and sampled-memory observations. The internal inventory covers every
packaged file except itself; the complete archive hash covers the inventory.

## Qualified GPU rerun

The archive README provides portable paths and commands. Environment: Python3.14.7,
Torch2.14.0+cu126, NumPy2.5.3, pytest9.1.1, RTX2080Ti, AMD EPYC7351, driver595.71.05.
CPU mask4–7,20–23 is four physical cores/eight SMT threads. Native bindings are
ABI-specific; other environments need separate qualification.

The sole external binary dependency is the unchanged compiler from the
[issue265 artifact](Artifacts-Issue-265), archive SHA-256
`6b115c6a6aa7aff1b03191bf9e383a5ceb9849ffe3e7bac5e5a2ed130704e0e9`.
Keep its `sym-reloc-export` and sibling `sym-opt` together. The verifier's
`--compiler` argument checks its hash against measurement provenance.

`python scripts/verify_runtime.py ROOT --compiler COMPILER/sym-reloc-export --receipt receipt.json`
runs the replay correctness suite against the relocated package and checks loaded
Python/native paths. Set `LD_LIBRARY_PATH=ROOT/runtime/libreloc` and
`CUDA_VISIBLE_DEVICES=0`; write the receipt outside the immutable package.
This functional check is separate from a new performance campaign.

## Publication verification

Verified on 2026-11-08 from fresh anonymous downloads of this archive and its pinned
compiler dependency. All 30,146 inventoried files, 77 measurement source files,
77 diagnostic source files, 43 runtime files and 23 original control files match.
CPython 3.10.12 reproduces five analysis files and both rendered reports byte for byte.
The downloaded runtime passes 54 replay tests (two explicit skips) and loads its own
Python/native files, verified by module paths and process mappings.

[Machine-readable receipt](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/replay-issue268-2026-11-08-v1/verification.json)
links the download, inventory, analysis and functional-check logs. These checks verify
published bytes and correctness; they are not another timing campaign.

Source validation passed 1,502 Python tests (15 skips), 54 replay tests (two skips),
a separate two-GPU guard and 30 analyzer tests. The independent whole-change review
found no remaining findings. All seven GitHub CI checks pass on source/report
`e98be074f960e5ae5b5610798eebeaadf9136c8d`. Issue #268 closes only when PR #281 merges.
