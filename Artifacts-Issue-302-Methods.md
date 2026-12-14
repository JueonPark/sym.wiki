# How we measured Qwen KV transfers

[Downloads](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Full report](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) · [Optimization priorities](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) · [All measurements](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Tables) · [GPU and CPU profiles](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [Implementation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) · [Replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

File paths refer to `qwen-serving/` inside the [English archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302).

## Scope and inputs

The [Qwen runner in #297](https://github.com/JueonPark/sym/pull/297) restores a shared document prefix from CPU memory once per question. [PR #307](https://github.com/JueonPark/sym/pull/307) uploads adjacent KV in a single transfer and passes transposed views to Transformers `DynamicCache.from_legacy_cache`. This study builds on that path and adds preemption between requests and layerwise offload to real inference. The scheduler and extra cache implementations belong to this experiment.

- We used Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`, BF16 weights and KV, Transformers SDPA, evaluation and inference modes, and greedy argmax. The host read every output ID.
- The machine had one RTX 4070 Ti SUPER with 16 GiB and a Ryzen 7 7800X3D running WSL2. Software included Python 3.14.7, PyTorch 2.14.0+cu126, Transformers 4.57.6 and Nsight Systems 2025.6.3. Sym used a Release CUDA runtime with the optional Torch C++ extension off. PyTorch used eight intra-op threads and one inter-op thread.
- The measured Sym checkout was `8811b1583ad9ac1dbbeb374a819bf32f129673c3`. Relative to `274e4d91e467abae04e2c0c97cc0de569965a6cc`, #307 changed the benchmark, Python wrapper, tests and documentation. We reused the C++ runtime and compiler from #297.
- We selected distinct documents and questions from the SQuAD v2 development set. Additional passages from other documents filled the start of each prompt to reach the desired length. The supporting paragraph and question stayed at the end. The prompt contents and lengths differ from #297, so absolute times cannot be compared directly. The records include question IDs, documents, lengths and hashes of the final input tokens. Dataset SHA-256 is `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.
- Prefixes of 4K, 8K, 16K, 32K and 64K mean 4,096, 8,192, 16,384, 32,768 and 65,536 cached tokens respectively. The model processed another 32 input tokens to generate the first output. The 17-token budget includes that first token and 16 decode steps. Fixed-budget trials continued through EOS. Audits (`audits.csv`) count documents that reached EOS early. The study measures performance and token agreement, with no evaluation of answer quality.
- KV occupies `36 × 2 × 8 × 128 × 2 = 147,456 B` per token. A 4K prefix uses 576 MiB, 8K uses 1,152 MiB and 16K uses 2,304 MiB. The pinned CPU source has shape `[B × 72, S, 8, 128]`. Every layer and position was used, at full BF16 precision.

## Load and variation between runs

The [run inventory](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/runs.json) confirms that recorded GPU runs did not overlap one another. Other applications could use the WSL2 GPU and the clocks were unlocked. For example, the GPU had 247 MiB in use before the initial 16K run (`runs/eos16.log`) and 661 MiB before the 12-round repeat (`runs/paireos16.log`). It showed 269 MiB before and 661 MiB after the per-length buffer test (`runs/mixedslots.log`). These snapshots cannot attribute a delay during a specific turn to another process. The analysis therefore emphasizes paired observations in the same run and round.

## Timing boundaries

### Input, prefix and first token

`prefill.py` warmed up each of four documents, measured five trials per document and rotated the order. Times use a host wall clock with GPU synchronization at the endpoints.

| Record | What the timer covers |
|---|---|
| `prefill / cold` | Copy the full L+32 input to the GPU and compute through the first token read on the CPU. The model is loaded and the cache starts empty. |
| `prefill / prefix` | Copy the L-token prefix to the GPU and run the model on it. CPU export is separate. |
| `hit` | Restore the prepared CPU KV, construct the cache, process the 32-token suffix and read the first token in one timed interval. |
| `stages` | In a separate run, synchronize after restore and cache construction, then measure the suffix and first token. Adding the two medians would misrepresent `hit`. |
| `export` | Pack model KV on the GPU and finish copying it to the CPU. `return_ms` may precede completion of asynchronous work. |

`torch_loop` copies 72 tensors individually as in the original runner. `torch_stack` stacks them on the GPU and exports once. `sym_evict` calls `KVCacheSwap.evict`. Initially these paths shared a memory pool for each document. The isolated `evict_probe.py` returned unused GPU blocks and recreated the transfer context before each path. `sym_chunk` exported four groups of 18 tensors, or nine layers per group.

`first_only.py` measured first-token latency without queueing. It reordered paths per document, cleared unused memory between paths, validated once and measured the first token five times. Fixed buffers still had room for 17 outputs. The harness recorded first-token receipt separately from subsequent synchronization.

### Fixed-output concurrent requests

`serve.py` queues every request at time zero. Model loading, tokenization, prefix generation, CPU buffer preparation and validation happen first. The timer includes CPU-to-GPU reads, writeback, host reads of output IDs and the final transfer fence. A batch of B requests runs in a single model call with equal prefix lengths, separate inputs and separate KV. The N/B groups take turns.

1. Each group processes the 32-token suffix and emits its first token. Offloaded requests write the new KV to the CPU.
2. Groups take turns decoding up to q tokens. At q=1 the scheduler switches after every token. At q=4 it switches after up to four. Forcing q=1 with a single group is a stress test for repeated offload.
3. The harness skips the last write when a finished request will never resume. The Transformers baseline retains the library's own terminal writes and prefetches.

The workload has `N × (T−1)` decode tokens. A fully offloaded request has `1 + ceil((T−1)/q)` restore turns. A fully resident request restores only once. A turn may issue multiple copies for layer groups, the prefix or changed rows. The first output leaves KV for the 32 suffix tokens. Its own KV is created when it enters the next model call.

With `--isolate` the harness finishes outstanding work, releases idle GPU blocks and runs a short warm-up with matching lengths and cache capacity for each path. Only `rounded` runs set `roundup_power2_divisions:64` in the individual process.

Early runs shuffled the paths once and rotated them by one place per round. When paths outnumber rounds, a specific pair can retain the same relative order. This is the mode for records without `rotate_only`. Later runs with `rotate_only=false` put both implementations of a policy next to each other, swapped them each round and reshuffled the order of policies. With two paths, rotation alone alternates the order. See `candidate_first_n` in `paired.csv`. No order correction was applied.

Four-request 16K, staggered, 32K and 64K serving runs use `exact_host.py`. Long prefill sets the same option in `prefill_long.py`. Large pinned blocks use the requested size. In `serving.csv`, `pinned_mib` sums tensor sizes and `host_active_mib`, where recorded, reports the active host allocation. The setting leaves KV layout and contents unchanged.

Two 32K or one 64K prefix require 9 GiB in total. Long prefill processes the full input while exporting layer by layer. The isolated long tests used two documents, with five hits and three full-prefill trials per document and path. Compare the [KV retention rules](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) before comparing `cold_long` with the shorter `cold` runs.

### Staggered requests

`traffic.py` handles six requests on one GPU. Arrivals enter in FIFO order. At the end of each turn, new arrivals join the queue before unfinished work is requeued. This is a scripted workload. It does not measure network traffic or production arrival rates.

| Request | Arrival ms | Prefix | KV | Fixed output tokens |
|---|---:|---:|---|---:|
| A | 0 | 8K | Hit | 13 |
| B | 0 | 4K | Miss | 17 |
| C | 270 | 16K | Hit | 9 |
| D | 600 | 8K | Hit | 17 |
| E | 850 | 4K | Miss | 13 |
| F | 1,250 | 16K | Hit | 9 |

Misses compute the prefix and all 32 suffix tokens inside the timed run. The validation prefix is never read for a miss. The first offload writes the entire prefix. Prefetch occurs only when the next ready request needs CPU KV. The `gate` policy admits two requests at a time and charges admission delay to the other requests' first-token latency.

`arrival` and `priority` use the budgets above for 78 outputs. `natural`, `responsive` and `livegraph` use the same arrivals with a 128-token cap per request. In `eos16`, `eos32` and `eos64`, all prefixes hit and all requests arrive together. Under the 128-token cap the host checks each emitted ID and immediately retires a request at its first configured EOS. The scheduler never sees termination lengths in advance. Checks compare reference IDs through the first EOS. Delta storage retains capacity for 128 outputs.

`paireos16` repeats fixed and elastic residency with the same four inputs as `eos16` in a separate process. `eos64b` uses `--start-index 1` to select the second 64K document, since the first ended after only ten tokens.

`fairness` also runs the six staggered requests to EOS. We chose a 500 ms wait threshold near the observed inter-token p95 of the residency policy. The rule is active only when first tokens are pending. Prefill already in progress can exceed that threshold.

`adapting16` uses the four `eos16` inputs, a 128-token cap, two fixed GPU addresses and the [local prototype](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch). Capture and validation use 128-token pure PyTorch references for each length. During generation the next input is always the preceding ID actually emitted by the model.

In these runs `decode_active_ms` sums turns after each request's first turn. `decode_cost` divides that sum by the decode token count. First turns can interleave with decode turns, and prefetch may overlap the previous turn. These are host intervals. `ttft` adds queueing and the first turn through the first output. Each `*-requests.csv` breaks them down.

`mixedslots` uses the six `livegraph` inputs, arrival times and EOS rule. A fixed GPU buffer per length accepts a direct restore. A request needing the same address waits for the current owner's compute and writeback. The two real prefill misses do not count as restores.

`phaseprobe` instruments the four-to-two schedule separately from headline performance. Per turn, host timers cover preparing the current request, prefetching the next, invoking Qwen and argmax, reading IDs on the CPU, and writeback and cleanup after the last ID. The model call can include waits while submitting GPU work. The thread CPU time from `thread_time_ns` is nested inside that call. Separate Nsight records measure GPU activity.

In [host-probe.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/host-probe.csv), `issue_prefix_ms` and `issue_tail_ms` measure copy-function entry to return, without a new completion fence. The next turn may consume a copy submitted early. Submission and consumption counts can therefore differ by phase. The `all` row already sums all phases. Neither submission time nor thread CPU time should be counted twice.

WSL2 sometimes reported thread CPU time greater than elapsed time for the same interval. We recorded `thread_overruns` and `thread_max_excess_ms`, excluded `thread_ms` from totals and causal attribution, and used `perf_counter_ns` for the full elapsed time and its components. We made no clock correction and drew no conclusions about CPU waits from negative differences.

## Metrics

| Metric | Definition |
|---|---|
| Throughput | All output tokens divided by seconds from first arrival to final synchronization. Report the median across trials. |
| TTFT | Time from arrival through the first greedy ID read on the CPU, including batching and prior writeback delays. An isolated `hit` has no queue. |
| Decode ms/token | For fixed outputs, elapsed time from the end of the first pass to final synchronization divided by all decode tokens. For `traffic.py`, sum the non-first turns and divide by decode tokens. Scheduling outside turns and the last fence affect throughput only in those traffic runs. |
| ITL | Time between CPU reads of consecutive outputs from the same request, including time waiting for other requests. |
| Longest gap per request | Take each request's maximum ITL. This catches pauses that can fall outside pooled ITL p95 when turns generate many tokens. |
| TPOT | Time from first to last output divided by T−1 for each request. |
| Request completion | Time from arrival to the last token of that request. A trial can continue after it finishes. |
| H2D / D2H | KV bytes that physically crossed between CPU and GPU, including padding and repeated delta uploads. Weights and small token copies are excluded. Units are MiB or GiB. |
| GPU memory | Peak PyTorch allocation including the model. Reserved blocks, external CUDA allocations, native Sym scratch space and physical use under WSL are separate quantities. |

p50 is the median. p95 is sorted observation `ceil(0.95N)` using one-based ranks. TTFT, ITL, TPOT and completion pool the requests or intervals within a condition. Outputs returned together in a batch share a timestamp. Observations within a request or batch are correlated. `paired.csv` reports per-round baseline time divided by candidate time and counts wins. The median paired ratio can differ from the ratio of separate medians. Repeated documents on one machine cannot establish production tail behavior or statistical significance.

# Implementations

## Transfer policies and validation

### Restore and writeback

The prefix identifies the restore implementation. `torch` copies CPU tensors to the GPU with pure PyTorch. Unless noted, `sym` calls `KVCacheSwap.restore_packed_wire` from #307. That API checks dtype, size, layout and buffer lifetime. For this pinned CPU block it issues an asynchronous PyTorch copy. Matching layout and scheduling makes the runtime cost measurable. Both paths use the same PyTorch writeback logic except for the explicitly separate `native`, `wireevict`, `sym_evict`, `sym_chunk` and Transformers offload tests.

| Policy | CPU-to-GPU restore and consumption | GPU-to-CPU writeback |
|---|---|---|
| `dense` | Dense format from #297. Sym calls native `restore`. PyTorch uploads a packed block, transposes and calls `contiguous`. | Pack the whole cache on the GPU and send once per turn. |
| `sym_native` | Native Sym `restore`. | Native `evict` for the full cache. |
| `sym_wireevict` | Restore as in #307. | Native `evict` for the full cache. |
| `view`, `full` | #307 or matching PyTorch views. `DynamicCache.from_legacy_cache` copies data again at initialization. `view` measures an isolated first token and `full` measures repeated restores. | `full` packs and exports all KV at each switch. |
| `once` | Same initial restore as `full`, then keep KV on the GPU to completion. | None. |
| `bind` | Attach restored views directly to `DynamicLayer`. This skips the initial copy and retains `torch.cat` for later updates. | Same as `full`. |
| `delta` | Read the prefix and accumulated changes, then concatenate them with new rows per layer. | Only rows generated since the last visit. |
| `slab` | Read into a fixed-capacity buffer sized for the output budget. Apply changes and append K/V in place. Attention sees the valid sequence length. | Changes only. |
| `reuse` | Upload once as in `slab` and keep it on the GPU. | None. |
| `pipe` | Add a separate stream to `slab` for prefetching the next request. | Changes only. |
| `early` | Send all short input IDs before the first pass, then proceed as in `pipe`. This preparation is timed. | Changes only. |
| `torch_hf` | Use the installed Transformers `DynamicCache(offloading=True)`. Attach CPU KV to layers, prefetch the first and let the library fetch subsequent layers. | The library writes the full KV of each layer at every step. |
| `torch_serial` | Upload just one layer's K and V on demand. Join changes and new rows with PyTorch `cat`. | New rows since the last turn. |
| `g3`, `g6`, etc. | Transfer groups of three, six or the stated number of layers. Alternate two groups and load the next while consuming the current one. | New rows of nonresident layers. |
| `g3h18`, etc. | Initially load the first 18 layers together and retain them per request. Stream the rest three at a time. | New rows from the remaining layers. |
| `p3h18`, etc. | Transfer groups of three from the first turn and retain the first 18 layers. | New rows from the remaining layers. |
| `r3h18`, etc. | Transfer groups of three on the first turn. Keep 18 layers spread evenly across model depth and read only the others on subsequent turns. | New rows of nonresident layers. |
| `private` | Upload a separate copy of the shared document prefix for each of two requests every turn. Join each question's changes at each layer. | Changes only. |
| `shared` | Read the prefix once per document per turn and broadcast to two questions. Continue as in `private`. | Changes only. |
| `tied` | Restore once per document and keep one GPU prefix and two independent sets of changes. | None. |
| `gate` | Keep only two staggered requests resident together. Later arrivals wait for capacity. | Drop finished requests without export. |
| `priority-q4` | Prioritize arrived requests still waiting for the first token. Honor prefetch already in progress. Limit decode to one token while a first token is pending and up to four otherwise. | Changes and a one-time prefix write on a miss. |
| `hybrid` | At the start of a turn, keep the request resident through completion if the budget has space for its KV slot. Otherwise stream three layers at a time. Promote on a later visit when a slot opens. | Changes for nonresident requests, plus a one-time prefix write on a miss. |
| `front` | Same placement as `hybrid` with first-token priority and single-token decode turns. | Same as `hybrid`. |
| `fair` | Start from `front`. At a turn boundary, prefer the longest-waiting active decode if it has waited at least 500 ms since its last output. | Same as `hybrid`. |

A suffix such as `-q4` gives the maximum decode tokens per turn. The first turn always emits one token per request. Layer placement and streaming tests use q=1. The adapter that attaches views directly to the dynamic cache targets Transformers 4.57.6.

`batchhot16` batches two independent documents. `batch_layers.py` reorders precomputed CPU KV once from `[B, 72, S, 8, 128]` to `[72, B, S, 8, 128]`. It checks CRC32 in the original order. The standard PyTorch reference uses the original input. All matched paths use the same prepared input and transfer both requests' KV in one copy for each layer group. `r2h0` uses this layout with zero resident layers. A real scheduler gathering independent CPU buffers must also account for repacking them.

For staggered arrivals, `hybrid` allows 4,864 MiB of logical resident KV. Weights, compute temporaries, allocator reservations and streaming buffers sit outside that budget. The report includes measured peak GPU allocation. A promoted request remains resident until completion. A production system must manage admission and memory limits through cancellation as well as normal retirement.

#### Equal-length requests with different end times

`--cohort` admits independent equal-length documents at time zero and stops each at its observed EOS or 128 tokens. `flow` offloads everything and prefetches one layer ahead. `partition` distributes an equal number of resident layers per request. `elastic` uses the same budget and redistributes released space to make another request fully resident. It guarantees the initial allocation for every active request. Promotion requires space for all remaining layers of one request. Its next normal restore supplies those layers and subsequent decodes avoid KV transfers entirely.

The initial share is 22 layers per request at 16K × 4 and 18 at 32K × 2 or 64K × 1. A single 64K request has no peer to release space, so there is no `elastic` path. The budget counts layers at full output capacity. Temporary prefetch and compute buffers are separate. `leased_bytes` counts only capacity given to requests promoted to full residency. First ID and new KV references are `torch_once` at 16K, `torch_reuse` at 32K and `torch_serial` at 64K.

### Building long prefixes

With `--spill-prefix`, Qwen processes all input tokens together. `SpillPrefix` in `long_context.py` exports each layer's KV immediately after creation while keeping the source alive through the current attention operation. Earlier layers need no GPU cache and there is no final full-cache GPU packing step. An independent 8K check compared all 72 tensors with the ordinary cache.

The 32K pair uses a fixed GPU buffer reference with each request run independently. At 64K, one request's KV plus weights exceeds device capacity. The `--serial-reference` path uses pure PyTorch to create fresh tensors for each layer, with one stream and no fixed-capacity buffer or Sym API. Each input is also checked against the first ID from a cache-disabled full prompt. The one-time full prompt and prefix construction per input appear in `prefix_builds`. These include the model's first call and are separate from repeated hit TTFT.

`prefill_long.py` repeats full-prompt prefill from 16K to 64K after loading weights and excluding the first call and warm-up. `torch_no_kv` omits the input mask. `torch_valid` supplies a two-dimensional all-valid mask for one unpadded, contiguous sequence. Both generate only a first ID with cache disabled. A hook records the mask reaching the first attention module during warm-up in `attention_probe`. At 64K, omitting the mask would require an estimated 4D boolean mask exceeding 4 GiB, so only `torch_valid` was used for this comparison and the first-ID reference.

`torch_dump` and `torch_overlap` export KV for all L+32 tokens using two alternating layer-sized GPU buffers. The former uses the compute stream. The latter uses another stream and CUDA events to protect reuse. `return_ms` marks the first ID on the CPU. `ms` includes export completion. Full KV SHA-256 checks per document run outside timing. All long-context cold prefill paths are pure PyTorch.

`--isolate-cold` releases unused GPU blocks before each path per document, warms it once and measures it three times. All 64K runs use this mode. Paths share weights in one process. Under `--compact`, `torch_on_demand` uses `SpillPrefix` to pack only the current layer's K and V. `torch_tile` splits K and V individually into chunks of at most 8,192 tokens or 16 MiB using one staging buffer. Both copy on the model stream and use the actual size of the last block.

With `--reuse-activation` the inference-only Qwen3 MLP writes the product of its gate activation and the other projection into the gate temporary. Inputs and weights are unchanged. `torch_mul` uses the same export as `torch_on_demand` and `torch_mul_overlap` uses that of `torch_overlap`. Operation order, projection sizes, full context and BF16 precision are preserved. We repeated both unmodified paths in the same process and restored the original module after each document. Training and backpropagation are outside the study.

### Different questions on shared documents

We also tested document reuse as in #297. Two different questions on the same SQuAD paragraph have equal input lengths, identical first L tokens and different final 32 tokens. Independent prefills for the two questions must match in all 72 KV tensors. Two documents with two questions each give four requests. A batch pairs questions but keeps their new KV and outputs separate. `private`, `shared` and `tied` all assemble the KV in the same way at each layer. We reserved identical CPU capacity for each policy, so this experiment cannot estimate host memory savings.

A serving implementation must include model and adapter versions, positional encoding, token IDs, lengths, KV format and access permissions in prefix matching. In this study two questions on one document already arrive in a batch. Retrieval delay, waiting for a matching peer and production hit rates remain unmeasured.

### Reusing GPU work

CUDA Graphs are shared only across identical input lengths and batch sizes. Capture uses the exact sequence length at each decode position. No extra padding participates in attention and precision stays fixed. `oracle.capture` separates graph preparation and validation from timed inference. First tokens always run eagerly.

| Path | How the GPU address is prepared | Decode |
|---|---|---|
| `fixed` | Copy the fresh GPU buffer returned by Sym or PyTorch to one fixed address. | Eager |
| `graph` | Same as `fixed`. | Graph replay |
| `torch_plain` | PyTorch `copy_` transfers directly into two fixed buffers. | Eager |
| `torch_direct` | Same as `torch_plain`. | Graphs per buffer |
| `held`, `heldgraph` | Stage once as in `fixed` and retain one request's KV. | Eager and graph, respectively |
| `stage`, `into` | Alternate two addresses and prefetch the next request. The first path stages from a fresh GPU allocation. The second writes directly. | Graphs for both |
| `single`, `rawout` | Direct transfer to a single batch-two buffer without prefetch of the next batch. | Graph and eager, respectively |

Additional device copies count toward elapsed time and are reported separately from CPU↔GPU bytes. Maintaining a graph per position costs more as the number of output positions, batch sizes and input lengths grows. Deployment calls for a bounded collection of lengths, explicit memory limits and a fallback for uncovered requests.

`livegraph` retests this strategy with the same first-token priority scheduler for all staggered paths. Only one request computes at a time. Graphs for 4K, 8K and 16K share a single maximum-sized buffer. The first 24 decode positions per length have graphs. Later positions fall back to eager execution. The first token skips fixed-address staging. The `fixed` control adds only the same device copy at eligible turns and `priority` skips even that copy. All three paths run in a process with graphs and buffers already prepared. `oracle.capture` records setup and memory. `staged` and `replays` count extra device bytes and actual replays per turn.

#### Experimental restore into a fixed address

[slot_restore.patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) is a prototype. `slot_host.py` verifies SHA-256 for two files and applies the patch only to a temporary copy. `stage` retains the ordinary fresh GPU allocation in that copy. Sym's `into`, `single` and `rawout` use `restore_packed_wire(..., out=...)`. PyTorch uses `copy_` into the same destinations. Both restore deltas into fresh GPU memory. The verifier checks the sum of directly restored prefixes (`slot_reuses`) and requests for fresh memory.

The caller owns each GPU buffer exclusively and blocks reuse until all compute and export operations at that address complete. With two buffers only the idle one can receive the next request. A single CPU thread verifies every output synchronously. This provides no evidence of concurrent safety across workers. A general API would need an explicit guarantee of when a buffer can be reused.

`adapting16` alternates two buffers among four 16K requests and prefetches the next request. The scheduler receives no future output lengths. `outonly-q4` uses eager decode throughout. `ring-q4` and `ring-q6` capture the first 36 positions per buffer and continue eagerly with the same switching interval. `tune-q6` generates up to six tokens inside graph coverage and up to two after it. A full 16K restore took over 90 ms, enough to overlap roughly five graph steps or two eager steps. Each variant stops as soon as it sees EOS.

`mixedslots` allocates one buffer per 4K, 8K and 16K length. Reusing a length requires completing the current token read and writeback. A different length's buffer can prefetch the next request. All policies prioritize first tokens. `home-q4` runs eagerly for up to four tokens per turn. `bank-q4` and `bank-q2` replay the first 24 positions and maintain their original interval throughout. `shift-q4` allows four tokens when graphs are available and two on turns starting outside coverage.

`bank16` uses the same four 16K requests, two buffers and 72 graphs as `adapting16`. One address has graphs for all 72 positions. The second address handles prefetch. `wait-q4` restores straight to the compute buffer without prefetch. `unroll-q4`, `fold-q4` and `fold-q6` add a device copy to the compute address whenever the buffer was prefetched. Other turns restore directly. `unroll` runs eagerly throughout. `fold` and `wait` use eager decode only beyond graph coverage. A stream dependency ensures the copy to the compute address finishes before a new prefetch uses the same space.

`mixedown` repeats the fixed four-token and four-to-two schedules from `mixedslots`. For both cold misses, `fill` starts an available buffer with a valid length of zero, fills all layers by prefilling 4K tokens, then processes the 32-token suffix. The ordinary path packs dynamically created KV for pinned CPU storage. The direct path zeros only unused positions and exports the fixed GPU buffer at the same size. The suffix appears in spare CPU space and in the separate changes. The changes take precedence on restore. Transfer sizes remain matched.

`cached` records the last owner of each length-specific buffer. If the same request still owns it, the latest KV can be used without another CPU read. Ownership lasts for one trial only. Prefixes from different requests are kept separate. `adaptive` adds a limit of four tokens for the first 24 decode steps and two on subsequent turns to `cached`. Each policy records per-request bytes. `traffic_analysis.py` reconstructs last ownership by length and verifies skipped turns and bytes.

`phaseprobe` collects host timings for three four-to-two policies. Between `shift` and `adaptive` it adds `bound`, which computes misses directly in the fixed buffer and still restores from CPU at each visit. See [timing boundaries](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) and [diagnosis](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis).

### Validation scope

- Prefix restoration checks exact K and V values against the source for all 36 layers of each document. Export checks compare every CPU tensor in a validation run. First IDs from full recomputation are compared with those from cache hits.
- Concurrent requests use a PyTorch reference at matching inputs and batch size. The usual path is `torch_once`. The `--compact-reference` mode uses `torch_reuse` and the 64K `--serial-reference` mode uses `torch_serial`. Each reference group runs independently.
- A separate validation pass per policy checks every greedy ID, every new K/V row across 36 layers and the CPU prefix CRC32. Each timed trial still checks its entire output sequence. Large host KV comparisons run outside the timer. A changed batch size uses its own reference first.
- `audit.py` independently reconstructs per-turn bytes and copy counts from each request's turns, capacity, consumed tokens and skipped terminal writes. It checks total Sym counters including warm-up and validation, plus outstanding and failed work at the end. `traffic_analysis.py` reconstructs the arrival queue from observed turn end times. Across runs, `verify.py` checks CPU prefix CRC32 for matching prompts and batches, and tokens through the common output length.
- `profile_events.py` joins Nsight runtime calls to GPU activity by correlation ID. Interval unions and intersections measure overlap. Prefetch issues the next transfer inside the previous turn, so the analysis aggregates first-pass and decode phases separately. Prefetch never crosses that boundary. Host submission and GPU execution overlap. Adding their durations would double count time. The main performance tables exclude profiled wall times.
- All measurements use preloaded GPU weights. Hits use prepared CPU prefixes. Staggered misses and full prefill include real model computation. We did not test networking, remote storage, cancellation, distributed communication, multiple GPUs or KV quantization.

# Reproduction

## Reproduction guide

### Check and regenerate the saved results

Extract the archive into an empty directory and enter `qwen-serving`. Python 3.10+ with the standard library can check and reanalyze the measurements on a CPU without a model or GPU. The final verification checks the regenerated files against the original hashes of this edition.

```sh
python3 -X utf8 -B -S verify.py --traces
python3 -X utf8 -B -S summarize.py
python3 -X utf8 -B -S traffic_analysis.py $(cat traffic-cases.txt)
python3 -X utf8 -B -S effects.py
python3 -X utf8 -B -S opportunities.py
python3 -X utf8 -B -S appendix.py
python3 -X utf8 -B -S explore.py
python3 -X utf8 -B -S view_service.py service8 service16
python3 -X utf8 -B -S replay.py
python3 -X utf8 -B -S verify.py
```

- `cases.txt` lists the main and supplementary runs. [runs.json](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/runs.json) records each run's revision, start and end times, and arguments. Profiler runs are separate from uninstrumented timings.
- `verify.py` runs `report_check.py` to compare performance tables in [REPORT.md](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) with the aggregated CSVs. Each value is compared at its displayed precision. The prose and introductory summary table sit outside this check.
- `runs/<name>.jsonl` contains trial records. `runs/<name>.log` records validation and environment information. Public traces include the CUDA and NVTX columns needed for analysis in new SQLite files. See the [publication notes](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#publication) and extraction script (`trace_export.py`).
- [prefill.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/prefill.csv), `serving.csv`, `paired.csv`, `trials.csv` and `audits.csv` contain metrics, policy comparisons, individual trials and validation totals. [launch.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/launch.csv) separates host submission from copy completion.
- [effects.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/effects.csv) pairs two policies from the same run and round with identical inputs and outputs. Transfer totals cover the whole trial. [graph-costs.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/graph-costs.csv) separates capture, preparation with validation and staging copies. The break-even estimate rounds up setup time divided by the difference in median trial times. It assumes repeated requests with matching inputs and conditions.
- [cohort-pairs.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/cohort-pairs.csv) groups repeated experiments from different processes after checking prompts, generated IDs, termination rules and prefix checksums. Each pair still comes from one round in one process. Rows include original observations and group statistics.
- [opportunities.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/opportunities.csv) pairs list, packed and reusable-output copies by payload and round in launch8 (`runs/launch8.jsonl`). The [strategy note](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) distinguishes this isolated cost from end-to-end throughput.
- [host-probe.csv](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/host-probe.csv) aggregates turn-level CPU instrumentation from `phaseprobe` by phase. `effects.py` regenerates it and `verify.py` checks prefetch, bytes and instrumented intervals.
- `traffic-cases.txt` lists arrivals and EOS runs separately. Each `*-results.csv` gives per-policy statistics. Each `*-requests.csv` gives per-request queueing and service times, restores, transfers and output counts. `traffic-phases.csv` divides each trial into first-turn misses and hits, graph decode, eager decode and turns containing both modes. `whole_trial_ms` and `outside_turns_ms` repeat across rows for the same round and path.
- Each `*-phases.csv` includes compute/transfer overlap and byte counts. The companion `*-stages.csv`, `*-kernels.csv`, `*-copies.csv` and `*-host.csv` files provide detail.
- [Methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) covers inputs, timing boundaries and definitions. [Implementations](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) describes each path and its validation.

### Run on the original GPU workspace layout

The original study ran under `build/qwen-serving` at the root of the Sym workspace. The following commands use a `replay-` prefix to protect existing outputs. Use a distinct `--prefix` on another attempt. Avoid concurrent profiles on the same GPU.

```sh
python3 build/qwen-serving/replay.py --execute pref-8 service8
python3 build/qwen-serving/replay.py --execute trace8
python3 build/qwen-serving/profile_events.py replay-trace8
python3 build/qwen-serving/view_service.py replay-service8
```

Without `--execute`, the runner prints commands only. Select names from [runs.json](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/runs.json). The drivers evolved as we added policies and diagnostics. The final versions retain earlier paths. For early rotation experiments `replay.py` adds `--rotate-only` to recover the order. Earlier runs lack some diagnostic fields and GPU snapshots. The saved data records the arguments, timing boundaries and KV movement for each run.

Only runs launched with `slot_host.py` use the [experimental fixed-output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch). The launcher applies it with the system `patch` tool to a temporary copy of the pinned Sym Python package. `args.slot_patch` records SHA-256 values for the original and patched files and the patch itself, plus smoke checks. Other Sym paths use #307 as checked out. A single worker owns the buffers and waits for each generated token to be available on the CPU.

### Exceptions and inclusion rules

- The first 4K run stopped after 41 trials with a CUDA error. Those partial observations were discarded. The accepted `repeat4` run completed all 72 trials in a fresh process.
- `slots16` finished 64 timed trials and counter checks. While trace options were being added, the parent shell read a changed launcher at the old offset. It missed the end timestamp. The log (`runs/slots16.log`) retains the error. The inventory uses the last original JSONL modification time. `slots16r` is an independent repeat of the same configuration.
- `service16` recorded all 72 measurements, final counters and its completion message. A launcher update triggered a second start. Exclusive creation of the existing output failed with `FileExistsError`. The log (`runs/service16.log`) retains the exception. `audit.py` checks the log around completion, the final record and the trial count. This run also uses the original JSONL modification time for its end.
- Short validation-only and profiled runs are excluded from headline timings. `spill-test` checks layerwise export against the standard cache at 8K. The inventory marks it `validation_only`. The `--traces` option regenerates the profile tables from the included SQLite files and checks their values.
- Default pinned host allocations failed during preparation with four 16K requests at batch sizes one and two. These were CUDA allocation failures in PyTorch's pinned CPU allocator. `exact_host.py` then set `pinned_max_round_threshold_mb:64` within the process so large host blocks would avoid power-of-two rounding. The separate `alloc16` experiment varied GPU allocation sizes.

### Dependencies for a new GPU run

| Component | Original location or version |
|---|---|
| Sym checkout | `build/worktrees/issue302` at `8811b1583ad9ac1dbbeb374a819bf32f129673c3` |
| Environment | `build/issue297/environment.sh` and `build/issue297/early/bin/python` |
| Runtime | `pyreloc` and `sym_reloc` from `build/issue297/runtime/python` with #307's `libreloc/python/reloc_torch` under `build/issue298/build302/python` |
| Compiler | `build/issue297/compiler/sym/tools/sym-reloc-export` |
| Local model | Qwen/Qwen3-4B-Instruct-2507 snapshot in `build/issue297/hf` |
| Dataset | `build/issue297/assets/squad/dev-v2.0.json` |
| Python dependencies | torch 2.14.0+cu126, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, huggingface-hub 0.36.2, numpy 2.5.5 |
| Tracing | Nsight Systems 2025.6.3, CUDA and NVTX, CPU sampling and context-switch collection disabled |

Supply the weights, dataset, virtual environment and binaries separately. For another workspace, prepare the model revision and dataset hash in [METHODS.md](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) and adapt the paths in `run.sh`. `common.py` loads the pinned local model and verifies the dataset hash. The launcher checks the exact Sym commit and clean checkout. GPU memory, host pinning limits, other workloads and WSL policy can change absolute times and feasible configurations.

# Publication

## Public evidence for Sym issue 302

[Issue #302](https://github.com/JueonPark/sym/issues/302) · [Wiki and download](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Full report in English](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) · [Reproduction](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

The versioned public archive is `qwen-serving-issue302-2026-12-14-v2`. The experiment used [Sym at 8811b15](https://github.com/JueonPark/sym/tree/8811b1583ad9ac1dbbeb374a819bf32f129673c3) with the runtime and compiler built at [274e4d9](https://github.com/JueonPark/sym/tree/274e4d91e467abae04e2c0c97cc0de569965a6cc). This package contains the local study drivers and the separate [experimental patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch). See [the run inventory](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/runs.json) for the arguments used at each stage. Drivers evolved during the study. The final versions retain earlier modes. The launcher exceptions, replacement runs and validation-only data are described in [REPLAY.md](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction).

This English edition supersedes v1 for readers of issue #302. It translates the report, supporting documents, generated tables and explorer, and updates their generators and checks. It adds [optimization priorities](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy), paired launch analysis (`opportunities.py`) and [32 derived comparisons](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/opportunities.csv). These comparisons use the same saved observations as v1. There were no additional GPU measurements. All 87 JSONL files, the 103 original CSV files, the experimental patch and the measurement drivers retain their original bytes. The 11 public SQLite projections are identical to v1. The public copy replaces absolute paths and temporary capture names in 12 text logs. It preserves timing, error messages and exit evidence. Model weights, SQuAD source data, compiled dependencies and Python environments must be supplied separately for a GPU rerun.

Nsight Systems recorded process environment and device metadata in the original captures. This archive contains 11 fresh SQLite databases with the event columns used by `cuda_events.py`. Each includes NVTX ranges, runtime calls, kernels, memory copies, memory sets and only the referenced CUDA names. Numeric timestamps, correlation keys, stream IDs and transfer sizes are preserved. The original `.nsys-rep` files and unrestricted SQLite exports remain private. Use these event tables for saved-data analysis. Opening the full GUI timeline requires a fresh capture.

`trace_export.py` implements the column selection and schema checks. On a new capture use `python3 trace_export.py input.sqlite new.sqlite` and review labels before sharing. The public versions of `verify.py` and `bundle.py` validate this schema. The appendix now links to these SQLite files. The local ZIP helper creates a working copy. The Wiki distributes a separate versioned tar archive with its own manifest.

From this directory, run with Python 3.10+ and the standard library. The last step checks SHA-256 after regenerating outputs. Open [explore.html ZIP](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/explore.zip) locally for interactive comparisons.

```sh
python3 -X utf8 -B -S verify.py --traces
python3 -X utf8 -B -S summarize.py
python3 -X utf8 -B -S traffic_analysis.py $(cat traffic-cases.txt)
python3 -X utf8 -B -S effects.py
python3 -X utf8 -B -S opportunities.py
python3 -X utf8 -B -S appendix.py
python3 -X utf8 -B -S explore.py
python3 -X utf8 -B -S verify.py
```
