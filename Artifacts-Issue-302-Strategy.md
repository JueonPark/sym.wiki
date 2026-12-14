# Where Sym can help Qwen serving

[Downloads](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Full report](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) · [All measurements](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Tables) · [GPU and CPU profiles](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [Methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) · [Implementation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) · [Replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

File paths refer to `qwen-serving/` inside the [English archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302).

**The strongest measured application improvement came from changing what moves. The clearest narrow Sym advantage came from combining many small, adjacent views.** These call for different experiments. Start with two 32K requests with different completion times to test a residency policy. Use a 144 KiB row presented as 72 views to test automatic copy grouping. Keep an optimized packed PyTorch control in both comparisons.

[Report](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) · [CUDA and host profiles](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [Paired copy measurements](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/opportunities.csv) · [Serving effects](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/effects.csv) · [Repeated runs](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/cohort-pairs.csv)

## 1. Pick a workload where the service has a decision to make

The following are measured starting points for one 16 GiB RTX 4070 Ti SUPER. The first three rows use real EOS. The fourth uses a fixed output budget. Throughput comparisons are within Sym unless a PyTorch value is shown.

| Goal | Initial configuration | Result and constraint |
|---|---|---|
| Recover memory when a request finishes | 32K × 2, one token per turn, distribute 18 of 36 layers per request. Promote the survivor on its next normal restore. | Full reread → fixed → elastic gave 5.38 → 10.14 → 12.11 tokens/s. Promotion beat fixed in 6/6 pairs. PyTorch elastic gave 11.75 and Sym won 3/6. |
| Show the cost of unavoidable offload | 64K × 1, keep 18 layers, prefetch one layer ahead and write only changed rows. | For 62 outputs, 559.9 → 284.4 GiB of reads and 362.88 → 184.00 ms/decode token. PyTorch with retention took 183.13. Both backends need all layers for the first token. |
| Maximize throughput at a repeated length | 16K × 4, prefetch into a second buffer, capture 72 positions on the compute buffer. Start with four tokens per turn. | Sym went from 20.53 to 35.60 tokens/s and PyTorch replay reached 36.01. A six-token turn raised Sym to 39.70 versus 38.98 for PyTorch and increased p95 of the longest gap per request from 343 to 448 ms. |
| Switch after every token | 16K × 4, 17 outputs each, distribute 22 layers per request and save changes only. | 3.19 → 17.77 tokens/s versus full writeback, including relief from memory pressure. Matched PyTorch gave 17.78. The separate 16-round repeat gave 17.17 vs 17.36. |

The 32K pair produced 46 and 79 tokens. After the earlier finish, the remaining request could keep all its KV. Release times close together reduce this opportunity. With a small request that fits entirely on the GPU, keep it resident. When multiple authorized questions share an exact document prefix, keep one prefix and independent deltas if that makes the working set fit.

The 64K fixed-output sweep also tried retaining 24 layers. It reached 125.99 ms/token but ended with 0 MiB free on at least one trial. That is a poor default for mixed arrivals. Keep explicit reserves for activation peaks, prefetch, graphs and allocator behavior. Recalculate the layer count on other devices.

## 2. Distinguish grouping from an already packed input

The copy probe (`launch_probe.py`) uses KV from a real 8K prefill. For the small case it first gathers the final row across 36 layers into a pinned contiguous block. It splits that same block into 72 adjacent K/V views with `unbind`. Data preparation, pinning and splitting are outside timing. `torch_list` calls `to` on each view. `sym_list` passes those views to `restore_wire`, which recognizes the adjacent storage and issues one copy. The packed controls start with the original single block and allocate fresh GPU output.

**Completion latency in ms, including a GPU fence.** Each row pairs the same payload and round. The ratio is the median of PyTorch time divided by Sym time within each round. The separate medians in the first two numeric columns can give a different ratio.

| Payload and input | PyTorch p50 | Sym p50 | PyTorch p95 | Sym p95 | Sym wins | Median paired ratio |
|---|---:|---:|---:|---:|---:|---:|
| 144 KiB, 72 views | 0.9904 | 0.3056 | 4.2991 | 0.4151 | 40/40 | 3.338× |
| 144 KiB, one block | 0.0405 | 0.1085 | 0.0961 | 0.1731 | 0/40 | 0.381× |
| 1,152 MiB, 72 views | 46.1276 | 46.2900 | 46.1858 | 46.4830 | 0/40 | 0.996× |
| 1,152 MiB, one block | 45.9949 | 46.1405 | 46.0669 | 46.2816 | 0/40 | 0.997× |

For the small list, median paired savings were 0.700 ms per completed transfer. For the full 8K list, Sym cut host submission from 596.07 to 367.33 μs in separate medians and won submission in 40/40 pairs. It lost on completion in all 40. A faster host return helps only to the extent that the application can use it to overlap work.

The 144 KiB result is a transfer microbenchmark. The tested serving paths often transfer a packed prefix and a separate delta already. They do not issue 72 small transfers per generated token in every policy. Arbitrarily scattered views may require packing or separate copies. The probe provides no measured crossover size for arbitrary lists. It ran 40 rotated rounds per payload in one process, after two warm-up rounds, with five paths and GPU fences. The results are descriptive and were selected after inspecting the measurements.

Raw records (`runs/launch8.jsonl`) · [Aggregate timings](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/launch.csv) · Paired analysis source (`opportunities.py`) · [All 32 comparisons](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/opportunities.csv)

## 3. What to implement first

1. **Keep the fast path on the right data.** Let the producer write into stable, pinned storage when possible. Preserve exact prefix identity, valid lengths, dirty ranges and request ownership. Write only changed rows. Skip a reread when the same request still owns an unchanged GPU slot. If the producer already has one contiguous block, use one transfer directly. Avoid turning that block back into a list.
2. **Offer direct destination reuse with an explicit handoff.** The [local patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) removed 72.18 GiB of device staging over a separate 32-token 16K trace. The 17-output repeat with four-token turns went from 29.99 to 32.82 tokens/s in 8/8 pairs, versus 32.92 for direct PyTorch. Keep fresh output as the default. Validate address, device, bounds, dtype and aliasing. Wait for the last consumer and any writeback before another stream overwrites the slot. Test cancellation, exceptions and concurrent workers.
3. **Prepare recurring groups once.** An untested next step is to register a verified layout, pinning range and adjacent spans. Retain the source and destination until completion. On each restore check ownership, storage identity, generation, live length, budget and stream dependencies. Invalidate on reallocation or a changed view and fall back safely. Measure registration cost and the number of requests needed to recover it. A prepacked PyTorch implementation should have the same opportunity to reuse buffers.
4. **Schedule around the response-time budget.** Put ready prompt IDs on the GPU before queuing the next large prefetch. Prioritize first tokens, but check the age of active decodes at every turn. In the six-request replay a 500 ms check reduced longest-gap p95 from 1,570 to 942 ms at a TTFT p95 cost of 35 ms. It cannot interrupt an ongoing prefill. Test chunked prefill and the wait check together with reuse before adopting that combination.
5. **Capture only reusable work.** Four-token turns with 72 graphs on one address covered 261 of 275 decode steps, versus 144 with 36 per address. The measured 7.84 s plus 4.33 s for setup and validation gives an estimated 12.17 s against 13.59 s eager for this group. This arithmetic assumes the same prepared model and shapes. Count setup again on invalidation. Variable lengths require measuring eager fallback and graph memory as well.

## 4. When a Sym advantage is credible

- **Use matched controls.** Report per-view PyTorch, packed PyTorch, packed PyTorch into reusable output, current Sym and the candidate. In the serving comparison fix prefix bytes, active lengths, output IDs, transfers, queue order, memory budget and graph coverage. Also compare complete policies separately when the purpose is to avoid transfers.
- **Measure the entire path.** Include any required gathering, registration, capture, transfer, queueing, synchronization and teardown in a cold lifecycle. Also report warm operation separately. For S identical uses, setup cost C and warm saving D per use, the change pays back only when `S × D > C`. Use measured elapsed differences after overlap.
- **Protect correctness and latency.** Recheck every generated ID and all K/V rows against the same-batch reference. Test crossed streams, reuse after cancellation, simultaneous owners and capacity failures. Report TTFT, ITL, first-to-second delay, longest gap p95, throughput, H2D/D2H bytes, device copies, peak memory and minimum headroom.
- **Repeat outside the tuning set.** Randomize paired process order and hold out documents, output lengths, queue arrivals and pressure levels. Preserve failures. A convincing advantage should survive the packed baseline at comparable latency and memory, or serve more work inside the same limits. This study has yet to establish such an end-to-end advantage over equally optimized PyTorch.

The four-to-two schedule illustrates the risk. The original Sym policy lost 11/12 uninstrumented pairs to PyTorch. Direct prefill plus owner reuse improved Sym in 6/6 new pairs but raised longest-gap p95 by 334 ms. The additional host submission time in a separate diagnostic was only 0.16% of elapsed time. Investigate the eager decode interval after the last captured graph before attributing the remaining gap to the transfer API.
