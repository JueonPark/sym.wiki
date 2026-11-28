# Issue 274 — matched application evaluation

[Artifact catalog](Artifacts) · [Issue #274](https://github.com/JueonPark/sym/issues/274) · [Sym PR #290](https://github.com/JueonPark/sym/pull/290)

This version preserves the prospective FP32 SqueezeNet 1.1 campaign, its two untimed smoke attempts, the 19 host and 44 CUDA correctness records for region forwarding, and the retrospective E1–E5 reanalysis. The original E1–E5 archive remains separately versioned. [Fixed baseline](Artifacts-Experiments-2026-11-04) · [Prespecified application protocol](https://github.com/JueonPark/sym/blob/9a986f34a1ef9e14d693e5236a49a7567e1cd130/bench/issue274/APPLICATION_PROTOCOL.md)

On one Ryzen 7 7800X3D and RTX 4070 Ti SUPER, all six paired process rounds gave lower completed warm p95 with Sym + Inductor than with Inductor alone (4.154 vs 5.022 ms, medians of process percentiles). The geometric mean paired ratio was 0.795 with 95% bootstrap interval 0.634–0.904. One p50 pair regressed. All 2,016 outputs passed the eager-logit and top-1 checks. Eager Torch had the shortest 112-call lifecycle at 1.907 s, versus 7.893 s for Sym + Inductor and 14.238 s for Inductor. The application evidence covers one pretrained model, one image, batch-one FP32 and this device. The historical controls retain losses, OOMs and their distinct hardware and load limits. [Application report](https://github.com/JueonPark/sym/blob/513b779e791c955a063fc983c736718339d8cb56/bench/issue274/APPLICATION_RESULTS.md) · [Historical replay](https://github.com/JueonPark/sym/blob/513b779e791c955a063fc983c736718339d8cb56/bench/issue274/BASELINE_RESULTS.md)

## Download and verify

| Field | Value |
| --- | --- |
| Artifact identifier | `evaluation-issue274-2026-11-28-v1` |
| Source snapshot | [513b779e791c955a063fc983c736718339d8cb56](https://github.com/JueonPark/sym/tree/513b779e791c955a063fc983c736718339d8cb56/bench/issue274) |
| Archive | `sym-issue274-2026-11-28-v1.tar.gz`, 3,145,580 bytes, one piece |
| Archive SHA-256 | `f0bd9b5a13520c81907b625955a4bcf456fd7fee27471f242925310bca3361ff` |
| Original application receipt archive SHA-256 | `10d9fb8fd82f2189445e5f75409a15755f6d3935569a3add8f0bc0cba8881014` |

[Download manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue274-2026-11-28-v1/manifest.json) · [Archive and part checksums](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue274-2026-11-28-v1/SHA256SUMS) · [Archive piece](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue274-2026-11-28-v1/sym-issue274-2026-11-28-v1.tar.gz.part-001)

Run in a fresh directory with Python 3.10+ and standard shell utilities. This verifies the 195-file inventory and reproduces the application summary from the downloaded archive on CPU.

```sh
curl -fsSL https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py -o fetch_artifact.py
printf '%s  %s\n' f8475b9b97513a113037a95a9d508787e74302c93a23fb9489ad735f4c7aabe2 fetch_artifact.py | sha256sum -c -
python3 fetch_artifact.py https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue274-2026-11-28-v1/manifest.json --output .
tar -xzf sym-issue274-2026-11-28-v1.tar.gz
cd sym-issue274-2026-11-28-v1
sha256sum -c SHA256SUMS
work=$(mktemp -d)
tar -xzf source/bench/issue274/application-records.tar.gz -C "$work"
cd source
python3 -B -m bench.issue274.verify_application "$work/application-records/accepted"
python3 -B -m bench.issue274.verify_catalog
```

## Contents and dependencies

- The archive README provides CPU replay and GPU rerun commands. The original receipt archive contains per-request timings and output checks, process logs, resource records, the frozen runner hash and the corrected smoke failure. The package includes the measured native library, CPython extensions and Torch frontend. Its runtime checksum list also identifies the exact two compiler tools shared with [issue 265](Artifacts-Issue-265).
- The GPU setup used Python 3.14.7, Torch 2.14.0+cu126, NumPy 2.5.3 and Pillow 12.2.0. The upstream model definition, weights and photo have pinned URLs and digests. Both compiled arms used serial completed requests, CPU affinity 0–7, eight intra-op threads, independent local compiler caches and disabled TF32 and CUDA Graphs. A 4 GiB Torch allocator limit was applied. Device-wide samples and native ownership are reported separately.
- The historical replay includes its generated Markdown and machine-readable JSON. The [original E1–E5 archive](Artifacts-Experiments-2026-11-04) provides the separately pinned 17,264 inputs; Python 3.11+ reproduces the baseline tables. The original benefit assessment and historical failures retain their checksums. The figure uses included #272 process records and Matplotlib 3.10.8. The 117 pinned historical repository files can be verified from the package alone.

The [publication verification record](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue274-2026-11-28-v1/verification.json) records the anonymous download and reproduced CPU outputs.
