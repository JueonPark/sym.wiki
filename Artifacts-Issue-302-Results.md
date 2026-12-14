# Qwen3-4B prefill and decode with repeated KV restores

[Downloads](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Optimization priorities](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) · [All measurements](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Tables) · [GPU and CPU profiles](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [Methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) · [Implementation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) · [Replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

File paths refer to `qwen-serving/` inside the [English archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302). For an offline comparison, unzip the [explorer](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/explore.zip) and open `explore.html` locally.

**Keeping half the KV layers on the GPU reduced 64K decode from 362.88 to 184.00 ms/token.** The first token took about 370 ms either way. The document produced 62 tokens through EOS, and cumulative CPU-to-GPU reads fell from 559.9 to 284.4 GiB. A benchmark that restores once per request misses this effect.

**Sym had no consistent lead over pure PyTorch under the same transfer policy.** With four 16K requests and redistribution of spare memory, each implementation won nine of 18 paired rounds. Sym #307 also uses asynchronous PyTorch copies for this payload. The largest gains on this machine came from transferring fewer bytes repeatedly.

| Scenario | First change to try | Observed result on this GPU |
| --- | --- | --- |
| Long CPU prefix hit | Load the next layer while computing the current one | Sym first token at 16K fell from 193.24 to 96.21 ms |
| Switch independent requests after each token | Write only changes and distribute resident layers | 16K × 4 through EOS, 10.25 → 17.37 tokens/s with 22 layers retained per request |
| Requests finish at different times | Reassign freed space to another request | 32K × 2, 10.14 → 12.11 tokens/s relative to fixed residency |
| Short misses mixed with long hits | Check existing waits when prioritizing first tokens | First-token p95 rose from 685 to 720 ms and longest gap p95 fell from 1,570 to 942 ms |
| Decode into repeated GPU addresses | Restore straight into a caller-owned buffer | 16K × 4 repeat with four-token turns, 29.99 → 32.82 tokens/s |
| Repeated input lengths with long outputs | Capture 72 positions on one address and prefetch into another | 16K × 4 with four-token turns, 20.53 → 35.60 tokens/s |

These are changes within Sym. Each row is a separate experiment. The 29.99 → 32.82 tokens/s comparison uses a fixed budget of 17 tokens per request. The other serving rows run to EOS. The last two rows use the local prototype and exclude graph setup.

[Where Sym can help](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) · [Offline explorer ZIP](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/explore.zip) · [Complete tables](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Tables) · [Within-run comparisons](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/effects.csv) · [Repeat pairs](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/cohort-pairs.csv) · [Graph costs](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/graph-costs.csv) · [GPU and CPU diagnosis](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [Methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) · [Implementations](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) · [Replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

## What we compared

The [#297 runner](https://github.com/JueonPark/sym/pull/297) restores the same document's KV once per request. We retained a one-restore control and added offload at the end of a turn with restore on the next visit. Switching after every token for 17 outputs gives 17 restore turns per request, including the first token. At 64K a prefix alone uses 9 GiB and cannot fit with the model on this GPU.

- We ran Qwen3-4B-Instruct-2507 in BF16 using SDPA, PyTorch 2.14.0+cu126 and Transformers 4.57.6 on one RTX 4070 Ti SUPER with 16 GiB. KV occupies 144 KiB/token. We used the full context with unquantized KV.
- Sym uses [#307](https://github.com/JueonPark/sym/pull/307) `restore_packed_wire` to validate a pinned CPU block and issue an asynchronous PyTorch copy. Pure PyTorch used matching batch, layout, bytes and schedule. Both implementations share writeback code in the standard comparison. A separate run (`runs/native8.jsonl`) tests both directions with native transfers.
- Full writeback is an experimental baseline that repeats the #307 restore and returns all KV to the CPU at each switch. The scheduler, repeated restores, layer placement and CUDA Graph implementations are local study code.
- Each trial generated real greedy outputs. Validation checked output IDs and all new K/V across 36 layers against the reference. Every timed trial also checked output IDs. The 64K reference uses layerwise pure PyTorch.
- The main sample consists of 2,884 uninstrumented serving trials and 298,040 output tokens. These totals count repeated executions of the same inputs under several policies and rounds. We kept 2,120 prefill, export and restore records, 11 Nsight Systems profiles and 36 host-instrumented trials separate. [Replay notes](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction) preserve exceptions and replacement runs.
- Time to first token (TTFT) starts at arrival and ends when the CPU reads the first ID. Inter-token latency (ITL) includes waits between consecutive outputs for the same request. Decode ms/token divides decode-phase elapsed time by the decode token count. Throughput includes the first token and final transfer completion. Unless specified, times and rates are medians.

## 1. Prefill

### When the CPU already holds the prefix

With no queue, the timer covers prefix restore, the 32-token suffix and the first output ID read. The two prefetch paths in each row transfer the same number of layers per group. Times are in ms.

| Prefix | Baseline | Baseline TTFT | Layers per read | Sym | Matched PyTorch |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K | Sym full restore | 67.19 | 3 | 42.07 | 42.09 |
| 8K | Sym full restore | 109.01 | 3 | 58.42 | 58.85 |
| 16K | Sym full restore | 193.24 | 1 | 96.21 | 96.36 |
| 32K | Serial PyTorch | 344.79 | 1 | 191.03 | 190.70 |
| 64K | Serial PyTorch | 679.92 | 1 | 380.16 | 379.74 |

The 4K–16K tests covered four documents with five trials each. The 32K and 64K tests used two documents with five trials each. Prefetch reads the next group while the current layer computes. At 8K, PyTorch with one layer per read took 56.84 ms. The best group size varied slightly for shorter contexts.

### Building a prefix for the first time

Full prefill at 4K, 8K and 16K took 554, 1,250 and 2,980 ms respectively, including GPU KV construction and the first token. Initial export is a separate cost. At 16K an isolated native Sym export took 103.10 ms. Four transfers of nine layers each took 103.93 ms and cut native scratch from 2,592 to 648 MiB. Include prefix creation and export costs when reuse is uncertain.

The next table reports **pure PyTorch full-prompt computation in seconds**. Each path ran three times per document on two documents. Idle GPU blocks were cleared before each path. The first two columns leave no KV for continued decode. The last two include writing KV from all 36 layers to the CPU.

| Context | No KV, mask omitted | No KV, all valid | Export on compute stream | Export on separate stream |
| --- | ---: | ---: | ---: | ---: |
| 16K (`runs/clean16.jsonl`) | 6.01 | 3.03 | 3.13 | 3.03 |
| 32K (`runs/clean32.jsonl`) | 19.86 | 7.97 | 8.36 | 8.21 |
| 64K (`runs/pref64.jsonl`) | Not run | 23.63 | 36.61 | 36.90 |

Omitting both cache and input mask led Transformers to construct a 4D attention mask even for one sequence. At 32K it exceeded 1 GiB. We marked all positions valid only for a single unpadded document without segment boundaries. Causal attention remained in effect. At 64K the estimated mask alone would exceed 4 GiB, so we skipped that control. Ordinary prefill with KV storage avoids this mask already.

### Temporary memory in the initial 64K export

The two export paths above allocate GPU staging for two layers. A separate compact run (`runs/compact64.jsonl`) took 24.40 s packing the current layer's K and V or 24.42 s transferring 16 MiB tiles. That saved about 12 s relative to the two-buffer compute-stream result of 36.61 s. All paths matched the full KV hashes on both documents. CUDA still reported 0 MiB free at the end of these three paths.

In a 64K repeat (`runs/memory64.jsonl`) we wrote the Qwen MLP gate product into an existing temporary. Each path ran three times per document on two documents. This eliminated an allocation of about 1,217 MiB. All first IDs and complete exported KV SHA-256 values matched prior runs.

| CPU export | Prefill and export before → after, s | Peak allocation before → after, MiB | Minimum final free GPU memory before → after, MiB |
| --- | ---: | ---: | ---: |
| Pack current layer | 24.23→24.17 | 12,698→11,481 | 0→853 |
| Two buffers, separate stream | 40.95→23.79 | 13,210→11,994 | 0→337 |

The original separate-stream path varied from 36.90 s in the earlier experiment to 40.95 s in the repeat. The large improvement reflects relief from memory pressure on this machine. For an initial 64K export, **packing the current layer and reusing the MLP temporary** cost about 0.37 s more than the fastest path but left 516 MiB more headroom. This is an inference-only change to the PyTorch model.

## 2. Repeated restore and decode on independent documents

### What a single restore misses

With one 16K request (`runs/single16.jsonl`) we compared one restore against repeated offload and restore per token. The full-writeback path returns the entire cache to the CPU after every turn except the last. Three-layer prefetch loads the next group during current computation and writes only new rows after decode.

| Policy for 17 outputs | Restore turns/request | Sym decode ms/token | PyTorch decode ms/token | Sym tokens/s | PyTorch tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Restore once and keep resident | 1 | 48.21 | 40.05 | 17.66 | 20.50 |
| Full writeback every token | 17 | 323.36 | 324.59 | 3.11 | 3.10 |
| Transformers offload | 17 | — | 186.32 | — | 5.35 |
| Prefetch three layers at a time | 17 | 94.05 | 94.28 | 10.61 | 10.58 |

After a single restore both implementations execute identical decode code. The 8.16 ms difference here cannot be attributed to Sym restore. We examined [GPU activity and host delays](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) and tested fixed addresses and CUDA Graphs separately. Keeping a single request resident is preferable when it fits.

### Incremental writeback and prefetch

We rotated among four 8K requests (`runs/service8.jsonl`) after each token. Each row introduces one change while holding inputs and output length fixed.

| Path | Writeback MiB/request | Sym decode ms/token | Sym tokens/s | PyTorch tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Full writeback | 18,520.88 | 140.19 | 7.07 | 7.24 |
| Write changes only | 6.61 | 84.91 | 11.59 | 11.67 |
| Add fixed capacity | 6.61 | 85.65 | 11.57 | 12.18 |
| Add next-request prefetch | 6.61 | 59.09 | 16.18 | 15.20 |

Fixed capacity alone made little difference. Writing changes alone reduced repeated writeback by 99.96%. At 4K × 4 (`runs/repeat4.jsonl`), moving from full writeback through prefetch raised Sym throughput from 11.63 to 23.15 tokens/s. With 8K prefetch Sym won three of the first six rounds against PyTorch. A 20-round crossover with two requests (`runs/pair8.jsonl`) sent short inputs first. Sym and PyTorch delivered 16.34 and 16.35 tokens/s respectively, with ten Sym wins.

The native two-way comparison (`runs/native8.jsonl`) used two 8K requests and nine outputs each. Native Sym restore and export achieved 7.06 tokens/s versus 7.13 for full-writeback PyTorch. Switching restore to #307 while retaining native export reached 7.53. All paths still moved the full KV at each switch.

### Four 16K requests

Each request used a different document. The model ran one request at a time and switched after each decode token. Rows cover six rounds with 17 outputs per request. Free GPU memory is the minimum CUDA-reported value at trial end. It can differ from the lowest value during execution.

| Sym policy | Throughput tokens/s | Decode ms/token | TTFT p95 ms | ITL p95 ms | Free GPU MiB | Matched PyTorch tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full restore and writeback | 3.19 | 314.05 | 1,100 | 1,829 | 0 | 3.18 |
| Keep 20, load 2 at a time | 15.35 | 63.13 | 398 | 378 | 1,355 | 16.19 |
| Keep 22, load 1 at a time | 17.77 | 53.65 | 394 | 356 | 788 | 17.78 |
| Keep 24, load 3 at a time | 19.43 | 48.34 | 407 | 345 | 180 | 18.34 |

Distributing 22 resident layers reduced writeback per request from 36,952.88 to 2.57 MiB and decode reads from 2,309.55 to 900.79 MiB/token. Against full writeback the change improved throughput in all six paired rounds (`paired.csv`). Median paired speedup was 5.59× with a range of 4.91–5.97×. This measures **a policy change within Sym**.

The full-writeback path reached 17,370 MiB reserved in PyTorch. The gain includes [lower memory pressure](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis). In a test where both paths had spare memory (`runs/capacity16.jsonl`), prefetching groups of three while increasing residency from zero to the first 21 layers raised Sym throughput from 10.41 to 15.31 tokens/s and PyTorch from 10.36 to 15.02. Loading the leading layers together increased TTFT p95 from 402 to 543 ms.

A 16-round repeat (`runs/pair16hot.jsonl`) isolated 22-layer residency and alternated which implementation ran first. Sym delivered 17.17 tokens/s versus 17.36 for PyTorch. Sym won six rounds, with a median paired ratio of 0.964× and a range of 0.858–1.212×.

Same-run records (`runs/steady16.jsonl`) · Where layers reside (`runs/retain16.jsonl`) · Batch size two (`runs/batchhot16.jsonl`)

### 32K and 64K

Both cases use 9 GiB of prefix KV in total. Each request produced nine tokens with a restore on every turn. The table includes the fastest configurations and alternatives that retained headroom. Some baseline and partial-residency runs used identical inputs in different processes.

| Context × requests | Sym policy | Decode ms/token | Throughput tokens/s | Matched PyTorch tokens/s | Free GPU MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 32K × 2 | Fixed buffer for a whole request | 222.19 | 4.30 | 4.29 | 1,272 |
| 32K × 2 | Keep 18, load 1 at a time | 98.21 | 9.21 | 9.28 | 1,034 |
| 32K × 2 | Keep 24, load 2 at a time | 69.95 | 11.76 | 11.91 | 0 |
| 64K × 1 | Keep none, load 1 at a time | 373.15 | 2.67 | 2.67 | 5,711 |
| 64K × 1 | Keep 18, load 1 at a time | 188.86 | 4.76 | 4.76 | 885 |
| 64K × 1 | Keep 24, load 1 at a time | 125.99 | 6.40 | 6.36 | 0 |

The 64K trace (`trace64-phases.csv`) read about 9, 4.5 and 3 GiB per decode token with zero, 18 and 24 layers retained. Transfers took 370.40, 185.32 and 123.55 ms respectively. Model kernels took about 35 ms in all three cases. The zero-retention trace read groups of three layers. **The bytes left to read after exploiting overlap set the long-context decode rate on this device.**

### When requests finish at different times

All requests arrived together with prefix hits. Each stopped when it emitted EOS or reached 128 tokens. One request generated one token per turn. All policies prefetched one layer at a time for the layers they needed. The same documents and schedule ran for six rounds.

The four 16K requests (`eos16-results.csv`) produced 49, 79, 70 and 81 tokens, totaling 279. With partial residency each request retained 22 layers. When one request finished, the elastic policy let a remaining request keep all 14 additional layers on its next regular read, provided all 14 fit.

| Policy | Total CPU KV reads GiB | Total restore turns | Sym tokens/s | PyTorch tokens/s | Sym decode ms/token | Sym ITL p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Read all each turn | 636.4 | 279 | 10.25 | 10.24 | 97.61 | 413 |
| Keep 22 each | 253.0 | 279 | 17.37 | 18.28 | 57.01 | 339 |
| Keep 22 each and reassign space | 216.6 | 238 | 19.24 | 18.34 | 51.33 | 318 |

Two requests gained space. Both promotion turns still read KV. Subsequent decodes avoided 41 transfers from the CPU at the turn level. TTFT p95 was 388, 386 and 385 ms respectively. Both fixed and elastic residency retained at least 899 MiB free at the end. Within Sym, elastic beat fixed residency in four of six rounds.

**The initial Sym lead did not hold on the 16K repeat.** In 12 further rounds (`paireos16-results.csv`), elastic residency gave Sym 17.48 versus PyTorch 19.01 tokens/s. Fixed residency gave Sym 17.56 tokens/s, close to its elastic result. Read volume per request and the turns that skipped reads matched the initial run.

We [pooled 18 pairs](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/cohort-pairs.csv) with matching inputs and paths across both runs. Fixed to elastic raised Sym throughput from 17.51 to 18.32 and PyTorch from 18.12 to 18.69 tokens/s. Elastic beat fixed in 12 Sym rounds with a median paired ratio of 1.071×. With the elastic policy on both backends, Sym won nine and PyTorch won nine. Median PyTorch time divided by Sym time was 0.995× and ranged from 0.776× to 1.262×. At 16K the throughput effect was small and variable relative to the clear reduction in bytes.

The 32K pair (`eos32-results.csv`) finished at 46 and 79 tokens. While both were active each retained 18 layers. Once the first request released its share, the remaining request could keep all 36. TTFT p95 across the rows below was 377–378 ms.

| Policy | Total CPU KV reads GiB | Total restore turns | Sym tokens/s | PyTorch tokens/s | Sym decode ms/token | Sym ITL p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Read all each turn | 566.3 | 125 | 5.38 | 5.38 | 186.00 | 372 |
| Keep 18 each | 287.7 | 125 | 10.14 | 10.37 | 97.12 | 226 |
| Keep 18 each and reassign space | 212.9 | 92 | 12.11 | 11.75 | 80.87 | 202 |

Elastic improved over fixed residency in all six Sym rounds. The median paired ratio was 1.192×, ranging from 1.112× to 1.227×. Against PyTorch with the same elastic policy, Sym won three rounds. If completion times are close, the scheduler has less opportunity to reuse released space.

### Sustained offload on two 64K documents

We ran each document alone for six rounds. Both policies read all 36 layers once before the first token, then prefetched a layer at a time. Every token, including the first, involved CPU restore. The arrows compare reading all layers again with retaining 18 on the GPU.

| Output through EOS | Total Sym KV reads GiB | Sym decode ms/token | PyTorch decode ms/token | Sym tokens/s | PyTorch tokens/s | Free GPU MiB after Sym retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Document A, 10 tokens (`eos64-results.csv`) | 90.3→49.6 | 367.31→184.69 | 366.07→184.65 | 2.72→4.91 | 2.73→4.92 | 913 |
| Document B, 62 tokens (`eos64b-results.csv`) | 559.9→284.4 | 362.88→184.00 | 362.96→183.13 | 2.75→5.35 | 2.76→5.37 | 838 |

For document B, median Sym TTFT was 370.54 → 370.14 ms. Across 61 subsequent decodes, elapsed time through the last ID fell from 22.51 to 11.59 s. A measurement ending at the first restore would reveal almost none of this benefit.

## 3. Throughput and waiting across requests

### Independent documents

Batching four 16K requests in pairs and transferring two layers at a time gave 10.46 tokens/s with no resident layers and 21.12 with 20 retained. Matched PyTorch reached 21.32 tokens/s. Sym TTFT p95 was 389 ms with 20 layers retained. ITL p95 fell from 382 to 213 ms. CPU blocks had already been arranged by layer for these batches. The timings exclude waiting for a batch and regrouping CPU data after arrival.

Longer turns also amortize restores. In the 16K batch-two experiment (`runs/batch16.jsonl`), switching every eight tokens reduced restores per request from 17 to three and raised fixed-buffer throughput from 8.71 to 25.70 tokens/s. Sixteen-token turns gave 26.03 tokens/s but raised p95 of the longest gap per request from 988 to 1,693 ms.

Each schedule was repeated in a separate process for 16 rounds. Eight-token turns (`runs/pair16q8.jsonl`) yielded 23.45 tokens/s for Sym and 24.07 for PyTorch. Sixteen-token turns (`runs/pair16.jsonl`) yielded 26.47 and 27.29. Sym won nine rounds in each comparison. Sym longest-gap p95 rose from 970 to 1,402 ms with the longer interval.

Running one 16K request at a time (`runs/burst16.jsonl`) with next-request prefetch gave 19.67 tokens/s at both four and eight tokens per turn. Longest-gap p95 was 978 versus 1,714 ms, favoring four. At 8K, batch two (`runs/batch8.jsonl`), eight-token turns gave 42.56 tokens/s versus 38.14 for full residency. Longest-gap p95 was 591 versus 240 ms and final free GPU memory was 0 versus 2,188 MiB.

At 8K × 4 (`runs/sched8.jsonl`), 32-token turns gave an ITL p95 of 96 ms while longest-gap p95 was 3,986 ms. In a 16-round repeat (`runs/pair8q32.jsonl`) those values were 111 and 4,796 ms. Sym gave 21.93 versus PyTorch 20.52 tokens/s, with paired ratios from 0.913× to 1.257×. One long pause after the first token can disappear from the pooled ITL p95. For interactive service, also monitor the first-to-second token gap and the longest wait per request.

### Different questions about one document

We extended the document reuse pattern from #297. For each of two 16K documents, two questions had identical prefix token IDs and exactly matching prefix K/V. Question-specific and generated KV stayed separate.

| Prefix policy | Restore turns/request | Sym tokens/s | PyTorch tokens/s | Sym ITL p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Separate restore per question | 17 | 8.03 | 8.03 | 493 |
| One read per document per turn | 17 | 12.78 | 12.80 | 310 |
| Shared prefix on GPU | 1 | 25.87 | 26.29 | 173 |

Keeping one copy per common prefix lets all the 16K requests fit. At 8K (`runs/shared8.jsonl`), four independent buffers could remain resident and gave 37.61 tokens/s versus 33.76 for sharing. Sharing reduced peak memory from 12,631 to 10,391 MiB and median TTFT from 242 to 188 ms.

### Staggered arrivals and misses

We injected six 4K, 8K and 16K requests over 0–1,250 ms. Two were misses that ran actual prefill. In a 78-token comparison (`priority-results.csv`), prioritizing requests waiting for the first token with turns of up to four tokens cut TTFT p95 from 1,386 to 738 ms. Throughput rose from 15.38 to 16.59 tokens/s. Existing requests' longest-gap p95 rose from 1,308 to 1,485 ms. Median wait before the first turn (`priority-requests.csv`) for the last 16K request fell from 1,265 to 451 ms.

In a separate arrival experiment (`arrival-results.csv`), admitting just two requests and keeping each through completion gave admitted requests an ITL p95 of 220 ms. Across all arrivals TTFT p95 reached 3,608 ms. Admission delay is part of service responsiveness.

### Unknown output length

The same inputs and arrival times ran to actual EOS. They produced 42, 67, 70, 70, 58 and 86 tokens, or 393 in total. All six finished before the 128-token limit. The six-round table (`natural-results.csv`) reports times and bytes from Sym. Restore counts and traffic cover all six requests.

| Policy | Sym tokens/s | PyTorch tokens/s | TTFT p95 ms | ITL p95 ms | Restore turns | KV reads GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefetch with one-token turns | 12.93 | 13.00 | 920 | 527 | 391 | 558.2 |
| Prefetch with four-token turns | 19.52 | 19.09 | 1,526 | 1,115 | 105 | 150.6 |
| First-token priority, up to 4 | 18.20 | 20.24 | 761 | 1,137 | 106 | 151.2 |
| Promote when space opens | 16.00 | 15.77 | 984 | 500 | 112 | 208.1 |
| Admit two at a time | 20.76 | 20.37 | 13,092 | 171 | 4 | 6.8 |

First-token priority shortened the initial wait but delivered lower throughput than ordinary four-token turns for these long outputs. With 4,864 MiB reserved for residency, nonresident requests streamed layers until space opened for two more promotions. Of 387 decode tokens, 281 ran resident. Request records (`natural-requests.csv`) show the last 16K request waited a median 12,483 ms for its first turn under two-request admission, 680 ms with residency assignment and 462 ms with first-token priority.

We also combined first-token priority with residency (`responsive-results.csv`) on the same six requests.

| Policy | Sym tokens/s | PyTorch tokens/s | Sym TTFT p95 ms | Sym ITL p95 ms | Sym longest gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Promotion only | 15.41 | 16.30 | 976 | 512 | 923 |
| Promotion and first-token priority | 15.93 | 16.23 | 734 | 505 | 1,619 |
| First-token priority and prefetch, up to 2 | 17.43 | 16.89 | 724 | 741 | 1,246 |

In round six (`runs/responsive.jsonl`) request A received its first token at 101 ms. It saw its second at 1,692 ms, after requests B through F all received their first tokens, including two 4K misses. Both TTFT and ITL p95 can improve while an active request stalls.

### Limiting stalls for active requests

In a new six-round comparison (`fairness-results.csv`), before serving a new first token we checked the time since each active request's last output. If any had waited at least 500 ms, the longest-waiting one received a turn before reconsideration. All three policies retained as many requests as possible within 4,864 MiB. Latencies below are for Sym.

| Queue policy | Sym tokens/s | PyTorch tokens/s | TTFT p95 ms | ITL p95 ms | Longest gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round robin | 16.15 | 16.73 | 930 | 499 | 908 |
| First-token priority | 17.21 | 15.80 | 685 | 457 | 1,570 |
| First-token priority with a 500 ms wait check | 16.98 | 17.10 | 720 | 475 | 942 |

Compared with first-token priority alone, the wait check increased TTFT p95 by 35 ms and reduced longest-gap p95 by about 628 ms. Each policy won three throughput rounds. In the last round (`runs/fairness.jsonl`), A's first two tokens arrived at 95 and 1,600 ms without the check and at 94 and 683 ms with it. F's first token moved from 1,565 to 1,760 ms. The 500 ms threshold triggers reconsideration at turn boundaries. Ongoing prefill cannot be interrupted, so delays can exceed it.

This is **a single-process replay with a real model and real transfers**. Arrivals were scripted. Network, remote storage, distributed communication and production arrival distributions were outside the test. Repeating the same documents cannot establish production latency guarantees.

## 4. Host submission during decode

The 16K trace (`gap16-steps.csv`) still recorded about 2,000 GPU kernels per token with KV already resident. We compared eager execution with CUDA Graph replay for the same inputs. First tokens ran eagerly. Sym #307 returns fresh GPU memory, so we copied it again to the fixed address required by the graph. Both paths in the comparison include this copy when restoring.

| Condition | Sym eager tokens/s | Sym graph tokens/s | PyTorch graph tokens/s | Sym decode ms/token before → after | Sym longest gap p95 ms before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16K × 1, resident (`runs/hold16.jsonl`) | 17.64 | 33.67 | 33.64 | 49.02→20.40 | 110→21 |
| 8K × 4, restore every 4 tokens (`runs/graph8.jsonl`) | 23.91 | 41.80 | 41.82 | 39.82→20.96 | 898→315 |
| 16K × 4, restore every 4 tokens (`runs/graph16.jsonl`) | 18.66 | 31.02 | 31.02 | 49.42→26.71 | 902→430 |

Graphs won all 12 rounds at 16K × 1 and all six rounds in each four-request case. [Preparation and validation](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/graph-costs.csv) took an additional 1.30, 1.04 and 1.29 s in row order. At the measured difference in median trial times, recovery takes three single-request 16K runs or one four-request group. This assumes 16 prebuilt graphs for the exact valid length of each decode step.

At 8K, **reading the entire KV every token gave only 18.59 tokens/s even with graphs**. Reading every four tokens gave 41.80 and every eight gave 43.14. The latter increase came with a rise in longest-gap p95 from 315 to 537 ms.

At 16K, switching every one, two and four tokens yielded 9.69, 17.97 and 31.02 tokens/s. Longest-gap p95 stayed near 430 ms. At eight it reached 34.32 tokens/s and the gap rose to 654 ms. Start at four for these inputs. This configuration combines #307's existing restore API with an experimental graph runner and scheduler.

A separate 8K PyTorch control (`runs/direct8.jsonl`) transferred directly into two fixed GPU buffers. It delivered 20.32 tokens/s with a restore per token and 42.80 with a restore every four. PyTorch staging into a single buffer gave 18.80 and 41.82 tokens/s. Direct writes required graphs per address and increased setup to 2.13 s. Further tests separated buffer count from transfer order.

In the same 16K PyTorch control (`runs/direct16.jsonl`), graphs raised throughput from 19.04 to 33.55 tokens/s with restores every four tokens. Preparation and validation took 2.57 s. With graphs, TTFT and longest-gap p95 were 451 and 396 ms respectively.

### Mixed lengths and unknown output limits

With six requests and two cold misses (`livegraph-results.csv`), the scheduler prioritized first tokens and switched every four tokens. We prepared the first 24 decode positions per length. The 4K, 8K and 16K graphs shared one maximum-size GPU buffer. Of 387 decode steps, 144 replayed graphs and 243 ran eagerly.

| Policy | Sym tokens/s | PyTorch tokens/s | Sym decode ms/token | Sym TTFT p95 ms | Sym ITL p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 15.76 | 15.69 | 59.97 | 887 | 1,262 |
| Stage at fixed address, eager | 15.07 | 15.25 | 62.85 | 898 | 1,266 |
| Stage at fixed address, graph | 17.76 | 17.05 | 53.00 | 908 | 1,187 |

All three paths ran in a process with the graphs and fixed buffer already allocated. Sym replay beat each control in all six rounds. Paths staging at a fixed address added 49.77 GiB of GPU-internal copies over the six requests. Preparing and checking 72 graphs took 4.71 s outside the table.

Sym's GPU reservations reached 17,770 MiB and free memory at completion reached 0 MiB. The same first-token priority in a separate run without graph setup (`natural-results.csv`) achieved 18.20 tokens/s. The process and timing differed, which limits causal interpretation. This configuration did not demonstrate a benefit once the full cost of enabling graphs was included.

## 5. Direct restore into a fixed GPU address

We verified a [local patch to #307](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) in a separate copy. A caller can provide the GPU destination. Both paths share the same two fixed buffers and 32 model graphs. The baseline first restores into a new allocation and then copies KV to the fixed address. The experimental path transfers straight there from the CPU. Each request generates 17 tokens.

| Four prefixes | Turn size | Sym before → after tokens/s | Sym decode before → after ms/token | PyTorch direct tokens/s | Median paired Sym speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K (`runs/slots8.jsonl`) | 1 | 18.52→20.25 | 52.08→48.04 | 20.20 | 1.089 |
| 8K | 4 | 41.24→43.02 | 20.98→20.01 | 43.28 | 1.042 |
| 16K (`runs/slots16.jsonl`) | 1 | 9.42→10.34 | 105.08→95.64 | 10.40 | 1.097 |
| 16K | 4 | 29.58→32.94 | 28.23→25.10 | 33.01 | 1.115 |

Sym improved in eight of eight rounds for all four conditions. Peak GPU allocation fell from 11,357 to 10,199 MiB at 8K and from 14,942 to 12,632 MiB at 16K. At 16K, minimum free memory at completion rose from zero to 1,606 MiB. Both the extra copy and memory pressure declined.

The initial 16K run had a [launcher exit error](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction) after all 64 measurements had finished. An independent repeat of 64 trials (`runs/slots16r.jsonl`) improved from 9.46 to 10.36 tokens/s with one-token turns and from 29.99 to 32.82 with four-token turns. Both changes won all eight rounds. Direct PyTorch achieved 10.38 and 32.92 tokens/s respectively.

A [separate trace](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) measured 3,028.61 ms of H2D before and 3,028.64 ms after over 32 decode tokens at 16K. Direct restore removed 72.18 GiB of GPU-internal copies from fresh buffers to fixed addresses. These copies had cost 8.32 ms/token.

At 16K with four tokens per turn, each request restores five times. Direct restore in the repeat reduced decode from 27.76 to 25.21 ms/token, TTFT p95 from 495 to 460 ms, ITL p95 from 432 to 396 ms and longest-gap p95 from 448 to 407 ms. Minimum final free memory rose from 0 to 1,613 MiB. The two paths shared 2.53 s of preparation and validation outside timing. With one-token turns the direct path achieved only 10.36 tokens/s, slower than distributing 22 resident layers on the same GPU. Reducing CPU reads still matters with direct destinations.

At 16K, batch size two (`runs/slotsbatch16.jsonl`), direct transfer used a single fixed buffer without prefetching the next batch. At eight-token turns, graphs increased throughput from 24.32 to 31.68 tokens/s and reduced decode cost from 34.53 to 24.39 ms/token. Sixteen-token turns achieved 38.47 tokens/s with a longest-gap p95 of 807 ms after the first token. This case restores just once more after the first pass.

### Four 16K requests through EOS

On the same 279 tokens across four 16K documents (`adapting16-results.csv`), direct restore alternated two fixed buffers. Capture covered 36 positions per address. Of 275 decodes, 144 used graphs. The latency columns show Sym. TTFT p95 ranged from 448 to 449 ms.

| Turn size and execution | Sym tokens/s | PyTorch tokens/s | Decode ms/token | ITL p95 ms | Longest gap p95 ms | Total restore turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4, eager | 21.74 | 19.69 | 45.18 | 645 | 904 | 74 |
| 4, graph for 36 steps | 29.43 | 27.52 | 32.81 | 453 | 826 | 74 |
| 6, graph for 36 steps | 30.37 | 29.75 | 31.75 | 544 | 1,361 | 51 |
| 6 with graphs, then 2 eager | 25.98 | 25.28 | 37.39 | 398 | 632 | 94 |

The process prepared graphs before measuring any path. Preparation and validation cost 4.48 s. At four tokens per turn, graphs helped in five of six rounds. Based on the difference in medians, setup would pay back after two equivalent groups. Extending the turn from four to six tokens gave a median paired speedup of 1.009×. Start with four and shorten turns beyond graph coverage if pauses become excessive.

### Extending coverage with the same number of graphs

We placed all 72 graphs at one address and used the second only for data transfer. With prefetch, the CPU supplies KV to that second address and a device copy moves it to the compute address. The next prefetch must wait until this copy finishes. Without prefetch we restore straight to the compute address. Six independent rounds (`bank16-results.csv`) compare both options. First tokens always run eagerly.

| Turn size and execution | Sym tokens/s | PyTorch tokens/s | Sym decode ms/token | Sym TTFT p95 ms | Sym ITL p95 ms | Sym longest gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4, eager and prefetch | 20.53 | 19.28 | 47.67 | 475 | 646 | 1,108 |
| 4, graph without prefetch | 21.27 | 21.82 | 45.28 | 668 | 630 | 633 |
| 4, graph and prefetch | 35.60 | 36.01 | 26.74 | 476 | 337 | 343 |
| 6, graph and prefetch | 39.70 | 38.98 | 23.81 | 476 | 431 | 448 |

This arrangement replayed 261 of 275 steps, compared with 144 when each address had 36 graphs. Despite 165.84 GiB of extra internal copies at four-token turns, prefetch with graphs beat both graph replay without prefetch and eager decode with prefetch in every round. Graph setup and validation took another 4.33 s. Median trial time with prefetch was 13.59 s eager and 7.84 s with graphs. Even adding setup once leaves a benefit for this group, assuming the same model, lengths, batch size and buffers.

**For repeated long outputs at 16K, start with graph replay, prefetch and four-token turns.** Six tokens improved throughput in all six rounds but added about 105 ms to longest-gap p95. At six, Sym beat matched PyTorch in four rounds with ratios on both sides of one. When outputs are short or coverage already suffices, the direct two-address option can avoid the extra device copy.

### Six requests with one fixed buffer per length

We allocated one GPU buffer for each of 4K, 8K and 16K. First tokens take priority. If the next request uses the current length, prefetch waits. In the same 393-token mix (`mixedslots-results.csv`), preparation and validation of 72 graphs took 4.55 s for the first 24 decode positions at each length.

| Turn size and execution | Sym tokens/s | PyTorch tokens/s | Sym decode ms/token | Sym TTFT p95 ms | Sym ITL p95 ms | Sym longest gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 tokens, eager | 19.93 | 19.88 | 46.71 | 711 | 1,130 | 1,613 |
| 4, graph for 24 steps | 23.54 | 23.24 | 38.84 | 723 | 950 | 1,347 |
| 2, graph for 24 steps | 20.59 | 21.38 | 45.10 | 699 | 609 | 1,093 |
| 4 with graphs, then 2 eager | 20.85 | 23.47 | 44.45 | 737 | 704 | 3,061 |

With four-token turns Sym improved in all six rounds using graphs. The estimated break-even point was two groups of these six requests. Peak GPU allocation fell by about 1,711 MiB compared with staging at fixed addresses. Final headroom still reached zero.

Sym lost all six PyTorch comparisons on the last policy. Phase totals (`traffic-phases.csv`) show 20.93 versus 20.94 ms/token on graph-only turns and 58.51 versus 49.88 ms/token on eager-only turns, with equal bytes and copy counts. In Sym's fourth round, two turns each generating two tokens took 2,349 and 1,352 ms, lengthening waits across requests. The other five rounds also showed a gap, so these stalls explain only part of it.

### Direct prefill on misses and reuse by the same owner

In six further rounds (`mixedown-results.csv`) we changed two things. First, prefill a 4K miss into the idle fixed buffer to reduce temporary KV and packing. Second, remember the last owner per length. When the same request returns without an intervening overwrite, reuse current KV. Otherwise restore from the CPU. The four-to-two schedule allows four tokens for the first 24 decode positions and two on subsequent turns. Preparing and checking 72 graphs took 4.64 s outside the table.

| Strategy | CPU restore turns | Skipped restores | KV reads GiB | Free GPU MiB | Sym tokens/s | PyTorch tokens/s | TTFT p95 ms | ITL p95 ms | Longest gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4, separate GPU cache for misses | 105 | 0 | 150.6 | 0 | 23.48 | 23.35 | 733 | 932 | 1,302 |
| 4, prefill misses in place | 105 | 0 | 150.6 | 803 | 23.03 | 23.68 | 753 | 1,004 | 1,807 |
| 4, prefill in place and reuse KV | 93 | 12 | 132.7 | 812 | 23.17 | 23.75 | 754 | 1,007 | 1,555 |
| 2, prefill in place and reuse KV | 175 | 25 | 249.9 | 890 | 21.03 | 21.67 | 698 | 678 | 1,469 |
| 4 → 2, separate GPU cache for misses | 164 | 0 | 238.0 | 0 | 21.21 | 22.27 | 746 | 661 | 1,138 |
| 4 → 2, prefill in place and reuse KV | 139 | 25 | 201.7 | 801 | 23.60 | 22.78 | 693 | 658 | 1,472 |

Except for the two throughput columns the measurements are for Sym. At four-token turns, prefilling misses in place reduced peak allocation from 13,041 to 12,168 MiB. That recovered headroom, while the throughput effect of reuse at four tokens was small and inconsistent.

Across [12 combined rounds](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/cohort-pairs.csv), the original four-to-two Sym path lost 11 times to PyTorch. Median throughput was 21.21 versus 22.66 tokens/s. Fixed four-token turns gave 23.54 versus 23.35, with seven Sym wins.

**Under the four-to-two schedule, direct prefill plus owner reuse beat the original Sym policy in all six rounds.** Median paired speedup was 1.090× with a range of 1.062–1.159×. During the 242 eager-only tokens, KV copy calls fell from 246 to 196 and host-observed decode cost fell from 57.04 to 49.27 ms/token. Sym won four comparisons against PyTorch with the same two changes. Longest-gap p95 rose by 334 ms. A service sensitive to pauses could test the wait rule above together with reuse. That combination remains unmeasured.

### How much of the overhead belongs to Sym?

We repeated the four-to-two schedule in [36 host-instrumented trials](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis). With a separate GPU cache on misses, 324 copy submissions took Sym 34.48 ms and PyTorch 7.20 ms. The difference between medians amounts to about 0.16% of roughly 17 s to serve the six requests. GPU completion waits and model compute are separate. With instrumentation the ranking reversed and Sym won four of six rounds.

The extra submission cost was measurable. The larger gap appeared in eager decode after graph coverage ended. We could not attribute all of it to Sym. [Phase aggregates](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/host-probe.csv) use one wall clock. We excluded the thread CPU clock from attribution because it sometimes exceeded elapsed time over the same interval.

## 6. Where to focus Sym engineering

### Estimate the available savings

Each token carries 144 KiB of K/V. Reading all 36 layers of a 64K cache transfers 9 GiB. At roughly 24 GiB/s on this machine, that alone takes about 0.37 s. Keeping 18 layers resident lowers this transfer estimate to about 0.19 s. Model kernels take about 35 ms. Even with prefetch, much of the transfer remains exposed. The 64K trace (`trace64-phases.csv`) agrees with that calculation.

A restore shared by several output tokens reduces average bytes per token. A full 16K request transfers about 2.25 GiB in 90–100 ms. Four tokens amortize that to roughly 23–25 ms/token before overlap. While one request computes, the next can prefetch its KV. This is a transfer-only estimate. The first pass, private changes, CPU submission, memory contention and scheduling waits require separate measurements.

### Implementation order

1. **Write only changes and avoid rereading layers.** Separate immutable prefixes from each request's changes. Preserve the prefix once and skip the last write when a request will never resume. At 8K, writeback fell from 18,520.88 to 6.61 MiB/request. Share a prefix only with matching model, adapter, positions, tokens and access rights. Keep each question's changes private.
2. **Budget memory before distributing resident layers.** Account for weights, KV, workspaces, prefetch buffers, graphs and other GPU users. For per-token switches, start with 22 layers per request at 16K × 4 or 18 at 32K × 2 and 64K × 1 on this device. Promote on the next normal restore after capacity opens. Check the zero-headroom results for 24 layers. Recalculate capacity on other hardware.
3. **Support caller-owned destinations with a safe handoff.** An optional `restore_packed_wire(..., out=...)` like the [prototype](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) should preserve fresh output by default. Check device, size, dtype and contiguity. Also ensure the previous owner's computation and export have finished. A candidate API would record an event when the caller relinquishes a buffer and wait on the next transfer stream. This single-worker test did not establish safety under cancellation, failure, concurrent ownership or multi-stream reuse.
4. **Lower small-copy submission costs.** For an [8K packed block](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/launch.csv), median submission took Sym 203.60 μs and PyTorch 44.50 μs. Completion took 46.14 and 46.00 ms. Test moving stable shape, pinning and range checks to registration, then validating live ownership and lifetime per use. Grouping layers lowered host time in this study, but changed overlap with model execution and gave inconsistent throughput.
5. **Limit graph addresses and length variants.** Capture recurring shapes and count replays against setup cost. For four 16K requests start at four tokens per turn, then compare six when throughput takes priority. Covering more positions on one address while prefetching to another worked well for repeated lengths. For varied traffic include the eager fallback after coverage ends.
6. **Monitor both new and active requests.** Track TTFT, first-to-second delay, ITL and maximum gap per request. First-token priority alone can leave an existing response waiting behind two misses. Letting the longest-waiting decode take a turn helped on this workload. A further experiment could chunk cold prefill, checking masks, numerical equivalence and throughput.

[Where Sym can help](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) separates automatic grouping from the benefits of residency, scheduling and direct placement. It also reports matched measurements against already packed PyTorch inputs.

### Limits

These results use a local model, real CPU↔GPU transfers, constructed prefix lengths and scheduled arrivals. Production arrival distributions, saturation, long-run fragmentation and cancellation require separate evaluation. The 64K MLP change is inference-only PyTorch code. The results do not establish a Sym-specific kernel advantage, answer quality, or a lead on other models or GPUs.

This study is separate from the code in #307. See the [run inventory](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/runs.json), [methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods), [reproduction and exclusions](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction) and [policy definitions](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations).
