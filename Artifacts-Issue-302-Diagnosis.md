# Where time goes during prefill, restore and decode

[Downloads](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Full report](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) · [Optimization priorities](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) · [All measurements](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Tables) · [Methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) · [Implementation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) · [Replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

File paths refer to `qwen-serving/` inside the [English archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302).

## 1. First-token cost

At 16K, recomputing the full prompt took a median 2,979.99 ms. On the same questions a CPU prefix hit took 193.69 ms with Sym #307 and 194.07 ms with PyTorch views. Weights were already on the GPU. Both paths skip prefix computation. A prefix used only once cannot amortize its first build and export.

The table shows single-request GPU activity from Nsight in ms. Kernel times exclude gaps between host submissions. Wall-clock first-token latency was measured separately.

| Prefix | Restore | KV H2D | Init kernels | Init ms | Model kernels for 32-token suffix, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | PyTorch views | 45.81 | 72 | 6.08 | 50.20 |
| 8K | Sym #307 | 45.81 | 72 | 6.42 | 49.92 |
| 8K | Sym direct binding | 45.80 | 0 | 0 | 49.09 |
| 16K | PyTorch views | 91.44 | 72 | 12.10 | 81.86 |
| 16K | Sym #307 | 91.49 | 72 | 12.43 | 80.94 |
| 16K | Sym direct binding | 91.51 | 0 | 0 | 80.85 |

8K prefill trace (`pretrace8-phases.csv`) · 16K prefill trace (`pretrace16-phases.csv`) · [Uninstrumented measurements](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/prefill.csv)

With transposed views, Transformers 4.57.6 still calls `torch.cat` on each initially empty key and value in `DynamicCache.from_legacy_cache`. That is 72 calls across 36 layers. Direct binding removes this initial copy. Appending the 32-token suffix still runs 72 kernels. Writing into a fixed buffer can limit this second copy to the new rows. The cache must carry its layout and valid length and respect stream lifetimes.

## 2. Submission and copy completion

The test copies part or all of a real 8K cache. One row across all layers occupies 144 KiB. Each size and path ran 40 times with GPU fences separating transfers.

| Size | PyTorch submit μs | Sym submit μs | PyTorch completion ms | Sym completion ms |
| --- | ---: | ---: | ---: | ---: |
| One token | 17.78 | 96.62 | 0.040 | 0.108 |
| 1 layer, 32 MiB | 31.04 | 104.77 | 1.327 | 1.388 |
| 6 layers, 192 MiB | 35.72 | 119.22 | 7.706 | 7.795 |
| 36 layers, 1,152 MiB | 44.50 | 203.60 | 45.995 | 46.140 |

Both paths allocate fresh GPU output. Sym checks the KV format, pinned memory, bounds and transfer budget, manages a completion event and tracks ownership. The final operation is a single asynchronous PyTorch copy. At 8K the difference through completion was about 0.15 ms. Giving Sym a list of 72 views through the existing API took 367.33 μs to submit. Separate PyTorch copies took 596.07 μs. A single packed PyTorch block changes that comparison. Repeated validation and submission are most visible on small units such as a 144 KiB row.

[Copy times and counts](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/launch.csv) · Probe code (`launch_probe.py`)

A CPU profile (`runs/dispatch8.csv`) averaged 24 submissions of one 8K block. Sym's `restore_packed_wire` took 190.02 μs cumulatively per call. `copy_` accounted for 34.27 μs, `torch.empty` for 10.10 μs and `is_pinned` for 7.07 μs. Python self time was 16.31 μs in `restore_packed_wire`, 7.19 μs in `restore_wire` and 29.27 μs in the internal `restore`. PyTorch `to` took 48.80 μs. This cProfile run excluded synchronization and is separate from the uninstrumented medians above. For stable layouts, test moving shape and pinned-range checks to registration while enforcing live ownership and stream ordering on every call.

## 3. Decode with repeated restores

After the first token for each of two 8K requests, we traced four decode steps per request. Rows sum eight decode steps. The final two turns need no writeback for a future switch. All seven paths matched the GPU-resident reference on tokens and new KV.

| Sym path | Cache init kernels ms | Cache growth kernels ms | Export packing kernels ms | KV H2D ms | KV D2H ms | H2D overlap with model kernels ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full restore and writeback | 50.79 | 28.74 | 30.11 | 366.64 | 279.88 | 0 |
| Bind views directly | 0 | 49.09 | 30.13 | 366.61 | 279.82 | 0 |
| Write changes only | 0 | 49.09 | 0.10 | 366.69 | 0.04 | 0 |
| Fixed capacity | 0 | 0 | 0.02 | 368.28 | 0.04 | 0 |
| Fixed capacity with prefetch | 0 | 0 | 0.03 | 414.01 | 0.04 | 156.28 |

Fixed buffers still copy new rows for each of the 72 key and value tensors within the GPU. A zero for a kernel column indicates the absence of `torch.cat` kernels in that phase. Copy records (`trace8-copies.csv`) account for the device copies separately. Direct binding removes 72 initialization kernels but appending to transposed views cost more. Avoiding a second export of data already on the CPU saved much more.

Prefetch can overlap transfer and compute, with some contention. Across 288 calls to `flash_fwd_splitkv_kernel`, cumulative duration increased from 17.47 ms with fixed capacity alone to 62.14 ms with prefetch. The union of GPU activity nevertheless fell from 515.32 to 454.11 ms. Adding CPU synchronization waits to GPU execution would double count time.

Decode trace (`trace8-phases.csv`) · CUDA kernels (`trace8-kernels.csv`) · Host ranges (`trace8-stages.csv`)

### Sending small prompts first

A separate 8K trace (`grouptrace8-phases.csv`) compares the first pass for two requests. `pipe` queued 1,213,267,968 bytes of KV for the next request before uploading the current prompt's 256 bytes. The small input completed behind the large transfer. First-pass H2D overlap with model kernels was 0 ms. `early` sent both ready prompts first and overlapped 36.54 ms. The unions of first-pass GPU activity were 179.54 and 143.30 ms respectively.

In the same trace, Transformers offload issued 576 H2D and 576 D2H copies over eight decodes. D2H alone took 375.56 ms. Grouping three layers and writing only changes in Sym resulted in 104 H2D copies and six D2H copies, with 0.04 ms of D2H. Keeping the first 18 layers on the GPU and reading the rest six at a time cut decode H2D from 370.72 to 185.42 ms. Both group size and residency changed. See the transfer inventory (`grouptrace8-copies.csv`).

## 4. The eleventh decode step at 16K

Two requests alternated one token at a time. After the initial 32-token suffix, the full cache for export grew by 144 KiB per step. Step ten required 2,309.90625 MiB and step eleven required 2,310.046875 MiB. We observed a fresh CUDA allocation during the first request's writeback at this boundary.

| Nsight trace, first request | D2H MiB | New reservation MiB | Total reserved MiB | Export kernels ms | KV D2H ms | Writeback after output ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 10 | 2,309.91 | 0 | 15,058 | 9.64 | 93.47 | 103.34 |
| Step 11 | 2,310.05 | 2,312 | 17,370 | 126.00 | 108.38 | 581.07 |
| Step 12 | 2,310.19 | 0 | 17,370 | 113.75 | 108.22 | 222.50 |

The `cudaMalloc` API took 11.75 ms at step eleven. Subsequent transfer, packing and initialization during the next restore also slowed. Virtual reservations under WSL can exceed physical VRAM. The trace cannot establish which pages the OS moved.

A separate process with `PYTORCH_ALLOC_CONF=roundup_power2_divisions:64` grouped allocation sizes. It made no new allocation at steps ten through twelve and held total reservations at 15,086 MiB in that interval. The table below covers **six uninstrumented rounds**. Each writeback entry is the median of 12 observations across both requests.

| Sym full writeback | Step 10 ms | Step 11 ms | Step 12 ms | Throughput tokens/s | ITL p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default allocator | 109.28 | 297.79 | 216.26 | 3.07 | 995.46 |
| Allocation rounding | 103.21 | 102.75 | 103.10 | 4.07 | 541.41 |

Rounding can waste space for other tensors. This control establishes sensitivity to allocation policy. A more direct product change would separate valid cache length from capacity and avoid repeated full-size temporary outputs.

Default allocator (`boundary16-growth.csv`) · Rounded sizes (`boundary16r-growth.csv`) · Uninstrumented steps (`steps.csv`)

## 5. Memory pressure during initial export

In the first interleaved 16K run, native Sym export took 192.97 ms. PyTorch reservations and transfer-context scratch space persisted together, leaving 0 MiB free according to CUDA. The experiment below isolated paths and recreated the context. Each path ran 20 times across four documents.

| 16K CPU export | p50 ms | p95 ms | Native scratch MiB |
| --- | ---: | ---: | ---: |
| PyTorch per tensor | 111.40 | 114.18 | 0 |
| PyTorch packed | 102.31 | 102.43 | 0 |
| Sym single export | 103.10 | 104.42 | 2,592 |
| Sym four groups of nine | 103.93 | 105.76 | 648 |

The native scratch column excludes PyTorch tensors. Packed PyTorch also creates a full-size GPU output tensor. Exporting nine layers per group saved 75% of native scratch at a median cost under 1 ms. This can still help the initial eviction after adding incremental writes.

Isolated export records (`runs/isolated16.jsonl`) · Shared pool records (`runs/export-16.jsonl`)

## 6. At 64K the dominant cost is bytes read

One 64K Qwen3-4B prefix occupies 9 GiB. The weights and prefix alone exceed device capacity. In the 64K trace (`trace64-phases.csv`), we divided totals by the three decode steps after the first token. One request attends to the full prefix. Layers already on the GPU require no reread.

| Path | Read GiB/token | KV H2D ms | Model kernels ms | Copy overlap with model kernels ms | Elapsed ms/turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial PyTorch | 9.005 | 370.13 | 86.64 | 0 | 468.59 |
| Sym groups of 3, no retention | 9.009 | 370.40 | 34.99 | 31.20 | 375.28 |
| Sym groups of 1, keep 18 | 4.505 | 185.32 | 35.04 | 32.99 | 188.03 |
| Sym groups of 1, keep 24 | 3.003 | 123.55 | 34.89 | 32.83 | 126.30 |

Serial PyTorch also uses `torch.cat` to rebuild each layer's cache. With 24 layers retained, H2D took 123.55 ms/token and uninstrumented decode took 125.99 ms/token. Effective bandwidth was about 26 GB/s. Streaming all layers in groups of three and keeping 24 layers each resulted in 13 H2D copies per decode. Transferred bytes mattered much more than copy count here.

Reads include changed rows and padding. All KV is still required on the first pass. Retaining 24 of 36 layers needs about 6 GiB beyond the model, plus working buffers. CUDA reported as little as 0 MiB free for this setting.

Memory copies (`trace64-copies.csv`) · CUDA kernels (`trace64-kernels.csv`)

## 7. Delays after a single restore

We traced the 16 steps after one 16K request's first token. The initial restore is the only restore. Decode reads zero KV bytes from the host. Times below sum 16 steps, in ms.

| Path | Host elapsed | GPU activity traced | Time outside traced GPU activity | `cudaLaunchKernel` calls | Total host time in calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch dynamic cache | 827.05 | 443.22 | 383.83 | 33,152 | 361.08 |
| Sym dynamic cache | 1,314.65 | 443.39 | 871.25 | 33,152 | 555.86 |
| PyTorch fixed buffer | 829.06 | 328.25 | 500.81 | 32,000 | 342.42 |
| Sym fixed buffer | 816.53 | 328.38 | 488.15 | 32,000 | 339.35 |

The two dynamic-cache paths differ only at initial restore. Decode then uses the same model and cache code. This trace showed about 488 ms of difference in host elapsed time despite similar GPU activity. Most of it fell in the host model-call and submission range. Reading token IDs took about 22 ms. Fixed buffers still required about 2,000 kernel launches per token.

The time outside traced GPU activity subtracts the union of traced kernels and copies for this process from the host interval. Host API time can overlap that interval and GPU execution. This trace alone cannot separate CPU scheduling, driver, profiler and competing workloads. We therefore tested CUDA Graph replay with fixed addresses separately.

Per-token records (`gap16-steps.csv`) · Host APIs (`gap16-host.csv`) · Phase totals (`gap16-phases.csv`)

## 8. Input masks during full prefill

We saw this effect in the **first-ID-only PyTorch control with cache storage disabled**. The speedup cannot be transferred to the cache-hit path in #297 or to ordinary GPU-cache prefill.

With Transformers 4.57.6, Qwen constructs position IDs from the token count. With `use_cache=False` and no input mask, `masking_utils._preprocess_mask_arguments` creates a mask to detect multiple sequences within a single input. `create_causal_mask` uses the result to build four-dimensional attention masking. For one unpadded document, an all-ones input mask allows SDPA to enforce causal attention directly. Future positions remain inaccessible.

During warm-up on both documents, a hook recorded the input to the first attention module. The `torch_no_kv` boolean mask was `[1, 1, 16416, 16416]` at 16K, about 257 MiB, and `[1, 1, 32800, 32800]` at 32K, about 1,026 MiB. `torch_valid` and both CPU export paths passed `None` at this point. Explicit masks remain necessary for inputs requiring padding, packed sequence boundaries, position resets or custom attention rules.

The first 32K study used a shared GPU memory pool. Both warm-up order and document changed between groups. The following medians come from three trials per document.

| First warm-up path | Reserved MiB | Mask omitted ms | All-valid mask ms |
| --- | ---: | ---: | ---: |
| Export on separate stream | 17,076 | 90,874.55 | 8,116.43 |
| No KV, mask omitted | 13,896 | 20,065.25 | 7,978.27 |

Using 90.87 s from the first document as the baseline would mix substantial memory pressure with mask representation. The pooled median of 55.43 s also represents neither group well. The final comparison holds documents constant and prepares each path's pool separately.

After clearing idle memory at 16K (`runs/clean16.jsonl`) and 32K (`runs/clean32.jsonl`), we measured the same two documents three times each. Omitting the mask versus marking all positions valid gave first-ID medians of 6,006.79 and 3,032.35 ms at 16K, then 19,858.12 and 7,973.42 ms at 32K. At 32K, peak PyTorch allocation fell from 12,463 to 10,218 MiB. Reservations were 13,896 and 11,614 MiB. Both paths ended with memory to spare. This measures the combined cost of mask construction and its effect on attention execution.

16K inputs and masks (`runs/pref16.jsonl`) · 32K inputs and masks (`runs/pref32.jsonl`) · Measurement code (`prefill_long.py`)

## 9. Grouping layers cuts host submissions

Four 16K requests ran in batches of two, retaining 22 layers and rereading 14. The Nsight decode phase (`tracebatch16-phases.csv`) spans 16 batch turns and 32 tokens. Each path read 30,203,314,176 bytes. We measured the host restore ranges (`tracebatch16-stages.csv`), including applicable shape and lifetime checks, separately from physical GPU copies.

| Path | Layer group | H2D copies | Host restore calls ms | Total H2D ms | Copy and model overlap ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 1 | 240 | 9.27 | 1,172.13 | 375.44 |
| Sym | 1 | 240 | 30.97 | 1,172.26 | 373.45 |
| PyTorch | 2 | 128 | 4.39 | 1,171.88 | 350.19 |
| Sym | 2 | 128 | 17.34 | 1,171.80 | 362.02 |

Grouping two layers cuts prefix reads from 14 to seven per turn, plus one read of earlier changes. Sym's extra time inside host restore calls fell from 0.68 to 0.40 ms per decode token. These calls can overlap GPU copies or model execution. Grouping can also change the positions retained across layers. A separate test fixed the first 22 layers to isolate this variable.

For single-layer reads Sym lost all initial six rounds (`runs/batchhot16.jsonl`) and won ten of the next 16 (`runs/pairbatch16.jsonl`). Separate medians were 23.29 and 23.39 tokens/s for Sym and PyTorch. The median paired speedup was 1.006×. Two-layer reads gave 23.13 and 23.33 tokens/s. Fewer host calls did not improve end-to-end throughput here.

With the first 22 layers fixed (`runs/prefixbatch16.jsonl`), moving from groups of one to two raised Sym from 18.63 to 20.76 tokens/s and PyTorch from 18.47 to 20.57. Clustering retained layers at the start forces consecutive reads later. Distributed retention gives prefetch time during compute on resident layers. Tune residency count, placement and group size together.

## 10. Device copies removed by direct restore

Four requests switched after each token and each generated eight decode tokens after its first output. This table aggregates 32 decode tokens. Both paths alternated two fixed GPU addresses and replayed the same graphs. Nsight recorded individual graph nodes. Times are in ms.

| Context | Sym path | CPU→GPU KV GiB | CPU-to-GPU time | Copies to fixed GPU address GiB | Device copy time | Model kernel time | Host-observed decode time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | Stage from fresh buffer | 36.33 | 1,516.39 | 36.18 | 132.58 | 627.70 | 1,697.56 |
| 8K | Direct restore | 36.33 | 1,516.50 | 0 | 0 | 627.56 | 1,546.41 |
| 16K | Stage from fresh buffer | 72.33 | 3,028.61 | 72.18 | 266.16 | 698.90 | 3,350.17 |
| 16K | Direct restore | 72.33 | 3,028.64 | 0 | 0 | 700.37 | 3,063.23 |

Eliminating the copy in `io/stabilize` removed 4.14 ms/token of device copy activity at 8K and 8.32 ms/token at 16K. At 16K, overlap between copies and model execution rose from 657.90 to 679.79 ms. These changes can overlap other GPU work. The matched PyTorch control also eliminated 32 staging copies with direct restore. Both paths still copy deltas and new KV on the device.

At 8K both paths had GPU headroom. At 16K the fresh-buffer path ended with 0 MiB free, while direct restore left 1,871 MiB. The uninstrumented 17-token campaign used a different output capacity and graph count. The trace cannot assign exact shares of the benefit to lower copy volume and reduced memory pressure.

8K stages (`traceslot8-stages.csv`) · 8K GPU activity (`traceslot8-phases.csv`) · 16K stages (`traceslot16-stages.csv`) · 16K GPU activity (`traceslot16-phases.csv`)

## 11. Memory during the initial 64K export

Qwen's MLP multiplies a gate and a value from two projections before the next projection. One gate occupies `65,568 × 9,728 × 2 B`, about 1,217 MiB. The usual multiply allocates a third tensor of that size. ReusedGate (`prefill_long.py`) writes the product into the gate temporary just before its last use would end. Attention and input length stay unchanged.

On two documents (`runs/memory64.jsonl`), separate-stream export took medians of 41.13 and 40.76 s before reuse, then 23.81 and 23.65 s after. Peak PyTorch reservation fell from 15,730 to 14,512 MiB. Packing one layer at a time also reduced reservation from 15,214 to 13,996 MiB, with little change in elapsed time at 24.23 versus 24.17 s. Removing a large temporary consistently improved headroom. Its timing effect depended on pressure.

Reuse ran only under `torch.inference_mode()` with the original input order and precision. It preserved weights, request data and outputs consumed by other layers. Before using this in another architecture or outside inference, check whether autograd, aliases or hooks require the original tensor.

## 12. Where the four-to-two policy lost time

Six mixed 4K, 8K and 16K requests produced 387 decode tokens. The first 24 positions per length used graphs. Turns beginning beyond coverage used at most two eager steps. Graph-only turns covered 141 tokens and eager-only turns 242. One mixed turn contained three graph steps and one eager step. The latency columns below cover the 242 eager-only tokens.

| Uninstrumented run | Sym ms/token | PyTorch ms/token | Sym wins, whole trial |
| --- | ---: | ---: | ---: |
| One fixed buffer per length (`mixedslots-results.csv`) | 58.51 | 49.88 | 0 / 6 |
| Repeat in a separate process (`mixedown-results.csv`) | 57.04 | 53.37 | 1 / 6 |
| Repeat with direct prefill and KV reuse (`mixedown-results.csv`) | 49.27 | 51.75 | 4 / 6 |

The first two rows each read 186,114 MiB in 246 calls during these eager turns. The third read 148,934 MiB in 196 calls. GPU headroom, prefetch timing and transfer volume all changed. We ran 36 additional diagnostics (`runs/phaseprobe.jsonl`) to examine them.

### Host-observed copies and compute

For all 393 outputs, we summed turn time and the copy-function time nested in those turns, then took the median of each sum. `shift` creates a separate dynamic cache for misses. `bound` prefills misses directly into a fixed buffer. `adaptive` additionally reuses KV left by the same request. All three use the same four-to-two switch.

| Policy | KV copy calls | Sym submission ms | PyTorch submission ms | Sym total turn ms | PyTorch total turn ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shift` | 324 | 34.48 | 7.20 | 17,380.99 | 17,796.40 |
| `bound` | 324 | 33.47 | 7.42 | 17,756.77 | 18,250.37 |
| `adaptive` | 274 | 29.04 | 5.77 | 16,325.83 | 16,991.88 |

For `shift` the gap between median copy-call totals was 27.28 ms, about 0.16% of Sym's total turn time. The median within-round difference was 27.18 ms. These times exclude much of the wait for GPU completion. Eliminating host submission overhead alone would be unlikely to explain the two earlier throughput gaps.

### Eager and graph decode

Each column is a separate median for the instrumented `shift` path in ms. The model call includes issuing Qwen and selecting the next token, including waits during submission. Reading the ID runs through receipt on the CPU. Cleanup includes delta writes and transfer checks after the last ID of the turn.

| Phase | Implementation | Total | Prepare current request | Issue next prefetch | Model call | Read ID | Writeback and cleanup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 242 eager tokens | Sym | 12,653.86 | 14.85 | 27.34 | 11,471.79 | 541.81 | 658.48 |
| 242 eager tokens | PyTorch | 13,028.17 | 13.11 | 8.99 | 11,676.35 | 518.72 | 678.65 |
| 141 graph tokens | Sym | 2,986.81 | 3.97 | 8.75 | 14.36 | 2,710.36 | 249.77 |
| 141 graph tokens | PyTorch | 2,985.98 | 4.28 | 3.18 | 15.27 | 2,709.53 | 250.52 |

In eager execution most time falls inside the model call. A graph launch returns quickly, moving much of the wait for asynchronous work to the ID read. That wait cannot be interpreted as the cost of moving a single ID. Summing column medians also cannot recover the overall median.

In this diagnostic Sym won four of six `shift` pairs. The ordering across the 12 uninstrumented pairs did not repeat. **We reproduced the additional Sym validation and submission cost. The larger eager-decode gap remains partly unexplained.** The evidence cannot assign separate contributions to CPU execution, driver waits and GPU memory pressure.

In 1,491 of 5,976 turns the thread CPU clock exceeded wall time for the same interval. The largest discrepancy was about 8.10 ms. The analysis uses the [common wall clock](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/host-probe.csv) and excludes thread times. The file preserves the original readings for auditing.
