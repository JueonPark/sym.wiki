# What the executable paths guarantee

## Exceptional values (#315)

[Typed semantics](https://github.com/JueonPark/sym/blob/review/261216-0919/docs/reloc-typed-semantics.md) and the [dispatch guard](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/Dispatch.cpp) distinguish legal scales from eligible kernels. With symmetric signed int8 and zero point zero, form a binary32 reciprocal and then a separately rounded binary32 product. Map a NaN product to −128, clamp to the full range [−128, 127], then round to nearest with ties to even. A direct division need not give the same answer.

The [regression test](https://github.com/JueonPark/sym/blob/review/261216-0919/libreloc/python/tests/torch_frontend/test_dispatch.py) uses the following expected and observed signed codes on one RTX 4070 Ti SUPER. NumPy supplies the independent oracle, including signed subnormal inputs ±2⁻¹²⁸. The two revisions share a plan. Revision two replaces channel zero's scale with 1. The other channels retain their original values.

| Scale bits | Reciprocal | +0 and −0 | NaN | +∞ / −∞ | 0.5 / −1.5 / 2.5 |
| --- | --- | --- | --- | --- | --- |
| 0x00000001 | +∞ | −128 | −128 | 127 / −128 | 127 / −128 / 127 |
| 0x00200000 | +∞ | −128 | −128 | 127 / −128 | 127 / −128 / 127 |
| 0x00200001 | finite | 0 | −128 | 127 / −128 | 127 / −128 / 127 |
| 0x3f800000 | 1 | 0 | −128 | 127 / −128 | 0 / −2 / 2 |

For each binding the test queries capabilities, tries automatic selection and forces every advertised implementation. It checks actual completion, selected row and every output element. The CPU reference is always present. These paths cover the tested one-stage per-channel quantizer.

| Direction and channel placement | Other admitted rows or device exclusion |
| --- | --- |
| H2D outer result, including a transpose of [B,3] | `cpu_stages_cuda_stages@0` and `cuda_relocate_f32` |
| H2D inner result | `channel_not_outer_result_axis` |
| D2H [3,B] transposed to [B,3], source channel still exposed | `cuda_stages_then_cpu@1` |
| D2H inner or coalesced source axis | `channel_not_source_outer_axis` |

Channel selection follows the original axis. The [conformance corpus](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/python/tests/test_typed_conformance.py) also checks padding before versus after quantization, channel binding and dequantization. With scale 0.5, a float fill of 1 entering before quantization gives code 2. An int8 fill of 1 entering afterward stays 1. This is finite device and host coverage. It gives no guarantee about different fast-math builds or all possible stage chains.

## Reverse correspondence (#316)

For a valid interior tuple d, let S(d) and D(d) be the two offsets of the bound plan. They include descriptor offsets as applicable and D includes low padding. The [layout executor](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/Execute.cpp) gathers from S to D. Its reverse walk uses precisely D to S over the same valid domain, omitting fill-only coordinates. A one-to-one inverse on arbitrary values needs distinct addresses on both sides and covers only reached storage. Unreached bytes have no round-trip guarantee.

1. Plan construction folds axes and derives inverse expressions. The [decoder](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/Decode.cpp) checks inverse arity, result count, token legality and stack structure. [Binding](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/Bind.cpp) evaluates concrete descriptors, constraints, checked arithmetic and footprints. These checks do not establish equivalence between arbitrary symbolic expressions.
2. The native inverse API executes the paired traversal. A structurally valid constant replacing the identity expression decodes successfully and cannot change the walk. [The new regression](https://github.com/JueonPark/sym/blob/review/261216-0919/libreloc/python/tests/test_bindings.py) demonstrates this and rejects an out-of-range dimension. Treat externally supplied plans as requiring trusted semantic construction. Raw pointer clients must supply valid storage, footprints and nonconflicting access. An executor interpreting inverse metadata would need an independent correspondence check.
3. Parallel H2D needs disjoint destination writes. A [chunk schedule](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/ChunkSchedule.cpp) with uncertain row separation uses one chunk. For [D2H scatter](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/Pipeline.cpp), sort varying axes by increasing source stride. Each stride must exceed the span reachable by smaller axes. This proves disjoint writes even for interleaved permutations. Failure runs inline. Serial execution avoids a data race but cannot restore information lost to collisions.
4. [Checked buffer views](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/src/Transfer.cpp) require an admitted injective layout. Frontend D2H transfers compute the requested forward operation toward the host. They do not invert arbitrary casts, quantization or repeated indexed reads. There is no general typed or indexed inverse.

Native coverage includes [decoder failures](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/test/DecodeTest.cpp), [padded and rank-one round trips](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/test/ExecuteTest.cpp) and [parallel pipelines and colliding source strides](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/test/PipelineTest.cpp).

## Closest executable lowering (#317)

Inductor accepts the same Torch function, so we can check both the ordinary caller and the hand-supplied pinned destination on the same release. See [TorchInductor](https://docs.pytorch.org/docs/stable/torch.compiler.html), [Torch 2 compiler design](https://doi.org/10.1145/3620665.3640366) and the [local lowering probe](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify). The following observations are specific to Torch 2.14.0+cu126, static full-graph compilation with precision emulation enabled. On x and −x we checked output bytes, fresh addresses and retained first output.

| Obligation | Ordinary Inductor | Inductor with explicit FP32 wire | Sym |
| --- | --- | --- | --- |
| Domain | Checks specialized sizes and strides | Checks source and destination | Artifact holds guards, binding selects legal dimensions. The #272 capture is static. |
| Values | CPU code permutes and converts float to half. A Triton kernel widens after upload. | One CPU loop converts through half and back to float before storing. | Two ordered casts survive folding. The CPU producer can emit FP32 directly. |
| Coordinates | Generated loop indices implement the permutation | Same permutation | Folded source strides. There are no channel parameters in this operation. The image trace separately demonstrates channel remapping. |
| Storage and transfer | CPU half result, fresh CUDA half buffer for 350,320 bytes, fresh CUDA float output | Caller allocates pinned FP32 storage and transfers 700,640 bytes to a fresh CUDA result | Common-copy test provides staging externally. Automatic policies manage their own staging. |
| Completion | Caller synchronizes | Caller synchronizes and keeps staging alive | Same final synchronization and retained result check |

Generated wrapper SHA-256s were `4d6d6ea6538b3d277cf22bb1bd5e9ce7ed0614744d1b7e899c27fb958780aaea` (ordinary) and `594ac116598ca064e257d875e8ec1333e85296af45875c933c40016cee15ffbc` (explicit wire). Local paths affect code digests. Host fusion is expressible in Inductor. In the explicit variant the program supplies the staging decision. This run did not test generating a portable plan or choosing new splits from live parameter revisions in Inductor.

[TEMPI](https://doi.org/10.1145/3431379.3460645) can describe packing a permutation of existing rounded elements. This comparison supplies no mechanism for deriving the values from the live float input within that datatype. [IREE Stream](https://iree.dev/reference/mlir-dialects/Stream/) can express affinities, resource lifetimes, transfers and completion. An equivalent experiment would still need the producer, guards, rounding policy and allocation boundary above. We claim neither priority nor a speed comparison against these two systems.

## Explicit ownership and shutdown (#323)

| Boundary | Caller and runtime obligations |
| --- | --- |
| Preparation | Keep the owner and any weakly referenced program alive. A prepared group retains source and parameter references. An immutable weight snapshot denotes one revision. Updating the source does not update that snapshot. Prepare or rebind the new revision. |
| Submission | CPU sources, indices, offsets and parameters must be ready and stable through host-observed completion. A CUDA producer stream orders GPU work only. Order device writes before submission. For D2H the queue defaults to the current stream. |
| Consumption | `wait()` establishes host completion. `wait_stream()` orders H2D use on one GPU stream. It cannot authorize CPU mutation or release. Record consumers, call `release()` after enqueueing last uses, then `close()` to retire the completion. Drain borrowed queues without closing shared resources. |
| Retained outputs | An exported tensor, view or storage reference blocks recycling. Recycling waits for release and a device barrier. Closing an arena rejects new allocations and drops its own reference after the relevant barrier. Live exports survive. For later cross-stream reads establish ordering and retain the storage through completion or use Torch `record_stream`. Packing without recycling uses allocator lifetime. |
| Limits and failures | Capacity or invalid metadata can refuse preflight. A supported automatic wrapper may execute its original operation before launch. Standalone errors propagate. After a possibly submitted operation, propagate failure and drain or quarantine uncertain backing. Never retry the whole computation as fallback. |

See [queue implementation](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/python/reloc_torch/asynchronous.py), [group validation](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/python/reloc_torch/group.py), [arena tests](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/libreloc/python/tests/torch_frontend/test_memory.py) and [context tests](https://github.com/JueonPark/sym/blob/review/261216-0919/libreloc/python/tests/torch_frontend/test_typed_contexts.py). Independent leases do not promise independent copy-engine progress. On this host two Torch-only pinned uploads in distinct streams serialized when the first waited on a delayed producer. The test probes bypass and submits the ready copy first on such devices, retaining two live leases, readiness, lifetime and value assertions.

## Replay and forwarding (#327)

The [#268 campaign](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue268/RESULTS.md) includes plain, slot-only and replay paths for Sym and Torch. Sym replay wins 45/45 successful rounds versus slot-only and only 1/16 cross-round medians versus plain. Six slot-only four-caller decode OOMs remain counted, three per runtime. None of 24 model comparisons meets the 5% criterion. The [component check](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Replay) times a smaller explicit GPU region with changing values and out-of-bucket fallback. Its individual synchronous probes cannot apportion the earlier model times.

The [forwarding controls](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/docs/relocation-regions.md) compare the same bound row and consumer with forwarding on and off. All 44 CUDA and 19 host pairs preserve checked bits and payload. For the transposed FP16 example, removing a 96-byte clone and a 48-byte temporary leaves a 48-byte CPU-path transfer and the final concatenation. These are untimed logical allocation counts. They give no measured allocator peak, bus-traffic reduction or latency benefit.
