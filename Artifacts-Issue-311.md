# Review #311 evidence

On the original caller, **default Sym was slower in every paired process**. The median warm p50 was 0.659 ms versus 0.229 ms eager. The [earlier 0.156 ms result](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue272/CAPTURED_QUALITY.md) measures a different contract, producing into a common pinned buffer with one copy. Neither the 0.467 ms forced-CPU endpoint in that study nor the new caller result measures an additive framework overhead.

| Question | Evidence |
| --- | --- |
| #312, #313 | [Completed calls and application results](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Results) and [observations](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify) |
| #314, #319, #320 | [Process pairs, request phases, lifecycle costs, bursts and exclusions](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Archive) and [archived statistics and input digests](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify) |
| #315–317, #323 | [Numerical boundary, reverse traversal, compilation and ownership](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Contracts) |
| #321 | [Four freshly calibrated sweeps](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Planner), with and without a busy SMT sibling |
| #322, #324, #325 | [Build provenance, tuned GraphSAGE trace and RGB8 controls](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Provenance) |
| #326 | [Unprofiled pairs](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Results#direction-and-staging) and [measured timeline](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/sym-issue311-2026-12-16-v1/timeline.svg) |
| #327 | [Replay components](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Replay), [model controls](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue268/TABLES.md) and [forwarding scope](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Contracts#replay-and-forwarding) |


## Download and verify

The version 1 archive contains the original reports, raw process receipts, build digests, benchmark and scoring scripts, and the timeline for [issue #311](https://github.com/JueonPark/sym/issues/311). The [manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/sym-issue311-2026-12-16-v1/manifest.json) names the single archive part. The [SHA-256 list](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/sym-issue311-2026-12-16-v1/SHA256SUMS) identifies the published files.

To reproduce the tables without a GPU, check out [Sym at c18fc40](https://github.com/JueonPark/sym/tree/c18fc40f0e53bbd996f5326ee99f6698b053a5fb) in a scratch directory and run these commands from that checkout's root. The archive adds only the bench/issue311 directory.

```sh
downloads=$(mktemp -d)
curl -fL 'https://raw.githubusercontent.com/wiki/JueonPark/sym/scripts/fetch_artifact.py' -o "$downloads/fetch_artifact.py"
python3 "$downloads/fetch_artifact.py" 'https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/sym-issue311-2026-12-16-v1/manifest.json' --output "$downloads"
printf '%s  %s\n' '33eedf977ca49657483ac401296b8188cebfd339fb0497d9dca216d7ad50da91' 'sym-issue311-2026-12-16-v1.tar.gz' | (cd "$downloads" && sha256sum -c -)
tar -xzf "$downloads/sym-issue311-2026-12-16-v1.tar.gz"
python3 -m unittest bench.issue311.test_evidence
```

## Reading the new comparisons

The held-out function from [#272](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue272/captured_quality.py) takes a fresh contiguous CPU FP32 tensor of shape (8, 5, 29, 151). It rounds through FP16, permutes, materializes and produces a fresh dense CUDA FP32 tensor. All arms see the same seed and exceptional values. Stock Inductor has precision emulation off. Precise enables it. Each CPU process uses the same allowed CPUs, one intra-op and one interop worker, and a 4 GiB Torch device allocator cap. This cap excludes CUDA context and native allocations. Native worker and staging choices belong to each policy.

- `default` calls `RelocBackend()` with no policy. It executed the CPU row on every request. `prepared` opts into device-preferred specialization with the standard 65,536-byte and previous-occurrence thresholds. `immediate` sets both thresholds to zero.
- `cpu` forces the CPU row under immediate preparation. `pinned` additionally specifies one pinned slot, one stream and one gather worker. `uncached` disables both specialization and group reuse on that configuration. These sequential contrasts bundle the named changes. For separate group, program and executor controls use [#272](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue272/RESULTS.md).
- There are three fresh processes per arm with fresh Inductor and Triton caches, shuffled with seeds 311–313 within each case. Cold includes process launch, common imports, CUDA initialization, workload construction, setup, first compile or preparation and the first completed result. We time through device synchronization. Input clones and validation are outside the measured intervals. The cumulative sums omit harness gaps and process exit. Sym close and synchronization enter the last horizon. We use median p50, nearest-rank p95 and the full range of process statistics. Three pairs cannot establish small effects.
- Each 120-call process checks every transfer against eager bytes, dtype, shape, stride and device. It holds the first output and verifies independence on each later call and equality after close. No mismatches occurred across 6,480 calls. The observer records each captured graph's plan digest and ordered stages during compilation. Warm calls do not reserialize plans.

### Why these images

We chose pretrained SqueezeNet 1.1 to extend [#274](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue274/APPLICATION_RESULTS.md) while fixing the consumer. Its old FP32 photograph variants changed Inductor's graph and had no typed conversion. The GraphSAGE and Real-ESRGAN paths are explicit APIs. Neither qualifies as automatic typed capture. We compile just the actual conversion for FP16 inference. A separate controlled quantization tests revision reuse. Neither experiment samples the frequency of such regions across an entire model population.

Forty distinct COCO val2017 images from the existing workload fixture are sorted by name and replayed three times. Orientation chooses 224 × 256 or 256 × 224. Resize, normalization and optional per-photo quantization happen during setup. The timer begins at the live CPU tensor, includes conversion and upload plus the same eager pretrained FP16 network and ends at synchronized logits. All top-1 predictions match the corresponding eager path and logits pass 0.002 relative and absolute tolerance. We do not compare model accuracy between FP32 and quantized inputs.

| Per process | Candidate graphs / captured / rejected | Calls / native / first-use fallback | Operations and reuse |
| --- | --- | --- | --- |
| Held-out default | 1 / 1 / 0 | 120 / 120 / 0 | Two ordered casts around a permutation |
| Photos default | 2 / 2 / 0 | 120 / 120 / 0 | HWC FP32 to dense CHW FP16 |
| Photos prepared | 2 / 2 / 0 | 120 / 118 / 2 | Two shape preparations and 116 hits |
| Quant prepared | 2 / 2 / 0 | 120 / 94 / 26 | 26 exact shape and parameter keys, 68 hits |
| Quant immediate | 2 / 2 / 0 | 120 / 120 / 0 | 26 preparations and 94 hits |

For quant, each original HWC channel has scale max(abs(x))/127 and zero point zero. Its parameter coordinate is axis zero after permutation. Execution dequantizes INT8 to FP32 then rounds to FP16. The repeated sequence and constructed scale revisions are controlled workloads. [E3](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Archive#dynamic-call-denominators) retains unsuccessful graph cases. We make no online frequency or universal capture claim.

### Pressure, overlap and replay

[Arrivals](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify) is a separate single-server test with three fresh rounds, eight warmups and 120 scheduled arrivals at 4 ms followed by 120 at 1 ms. Arrival is a fixed clock offset. Service starts when the worker begins, sojourn starts at arrival and both end after GPU synchronization. Throughput divides completions by time from first arrival to last completion. All 2,880 scheduled requests in completed trials finish without refusal or OOM. An externally interrupted compiled process in round 2 produced no receipt. It was restarted alone. The two periods share a process and run in fixed order. Peaks cover Torch-allocated device bytes, including held logits. They exclude host staging and other device allocators.

Both Sym controls use the same CPU executor, model and completion rule for all 248 calls. Materialized first builds contiguous FP32 CHW inside the timer. Folded traverses HWC directly while casting. This changes traversal as well as storage. Neither adds grouping, prefetch or a consumer rewrite. Tail deterioration at high load remains substantial. See the [original E4 and E5 outcomes](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue266/RESULTS.md) and [#264 follow-up](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue264/RESULTS.md) for physical reservations, multiple callers, sampled lower bounds and failures. The original E4 had 15 OOMs in 120 processes. Matched Torch won all 12 original E5 lifecycles, with Sym burst throughput 3.33–10.84% lower and sojourn p95 3.16–11.55% higher. A newer prepared-group implementation has its own results.

[Overlap](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify) forces CPU conversion, one worker and one stream under 64 MiB live and retained staging limits, with three warmups and alternating slot order. The 1 MiB chunk limit yields 16 copies for a 16 MiB upload. A single slot serializes reuse. Two can consume one more chunk of pinned capacity. D2H downloads the full FP32 input before CPU conversion. There is no device transform kernel in these paths. The timeline uses relative NVTX and CUPTI intervals from a separate pass. The apparent 66 µs intersection for serialized large H2D shows why timestamps alone cannot establish exact overlap savings. For small D2H the second slot slightly increases median latency.

## Recompute without a GPU

Run at the repository root with Python 3.10 or later. Each command uses checked-in inputs. See [provenance](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Provenance) for fresh measurement instructions.

```sh
python3 -m bench.issue311.score | diff -u bench/issue311/RESULTS.md -
python3 -m bench.issue311.score_planner | diff -u bench/issue311/PLANNER.md -
python3 -m bench.issue311.archive | diff -u bench/issue311/ARCHIVE.md -
python3 -m bench.issue311.timeline | diff -u bench/issue311/timeline.svg -
python3 -m bench.issue311.replay | diff -u bench/issue311/REPLAY.md -
```
