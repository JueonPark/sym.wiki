# Measurement provenance

## New measurements

Runtime sources at [c18fc40](https://github.com/JueonPark/sym/tree/c18fc40f0e53bbd996f5326ee99f6698b053a5fb) with the harnesses and scoring scripts in this directory. This change adds tests and reporting without altering executor code. [File digests](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/sym-issue311-2026-12-16-v1/BUILD-SHA256SUMS) are relative to the local build directory and identify inspected files, including historical inputs that are not distributed here. The exporter was reused from the #297 work area. Its SHA-256 is recorded in every caller receipt. Its embedded build ID points to [274e4d9](https://github.com/JueonPark/sym/tree/274e4d91e467abae04e2c0c97cc0de569965a6cc), verified separately below.

- AMD Ryzen 7 7800X3D, one RTX 4070 Ti SUPER, driver 617.42, WSL2 Linux, CPython 3.14.7, Torch 2.14.0+cu126, CUDA runtime 12.6. GNU C++ 11.4, CUDA compiler 13.2.78, CMake Release, Ninja, CUDA architecture 75. Native shared library, Python module and Torch bridge rebuilt from the same runtime source. The separate profiler library enables NVTX and omits the Torch bridge.
- No clock locks or dedicated core isolation requested. Clock traces and exact worker placement within allowed masks were not collected. A CPU-only profiler build on CPUs 12–15 overlapped part of round two of the caller campaign. System interference is possible. Windows scheduling, allocator and cache effects limit cross-process inference.
- Caller, arrival and replay launches use CPUs 0–7. Caller receipts record the affinity and pinned tool digests. Overlap uses one worker. Planner runs pin to CPU 0 after checking its SMT sibling is 1, with the sibling loaded on runs two and three. The harness disables the CUDA allocator cache for planner runs only. Archived planner receipts omit machine identifiers and use a relative module path. Qualification costs appear separately in [the report](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Planner).
- Only one GPU platform was available for the new matched controls. The earlier EPYC 7351 / RTX 2080 Ti campaigns used different protocols and builds. They cannot be used as a current-build replication.

### Exporter reproduction

The compiler sources under sym/, cmake/ and the top-level CMakeLists.txt are unchanged from 274e4d9 to c18fc40. The original exporter SHA-256 is `8daa81b85c5b8fdcc13aed3c4cbe86c133775c3f19668899f507e448e1c4225b`. Its embedded identifier is `274e4d91e467abae04e2c0c97cc0de569965a6cc/Release`.

A fresh source archive build used CMake 3.31, Ninja, GNU C++ 11.4 and the same LLVM/MLIR 23.0.0git installation. Configure the Release build with `SYM_BUILD_TESTS`, `SYM_BUILD_BENCHMARKS`, `SYM_BUILD_EXAMPLES` and `SYM_BUILD_PYTHON` off. For an archive, set `SYM_SOURCE_REVISION` to the archived revision. Map the source and generated file paths back to their original locations via `-ffile-prefix-map`. Build the `sym-reloc-export` target.

The rebuilt file SHA-256 is `a43df70f00cadab23329a1183f9b6c3d08fba4d3803fd12eddd58258efea025f`. Exactly 21 of 7,650,992 bytes differ. Twenty belong to the GNU build ID and one to the GCC package string (Ubuntu 22.04.3 versus 22.04.5). Comparing separate copies made with `objcopy -R .comment -R .note.gnu.build-id` gives identical bytes and SHA-256 `bce88d3c98e4c1bac911b35e3d8cbbd13adc0c0fcadfdb910def7a680a263e43`. The timing receipts retain the original unmodified binary hash.

## Reproduction

Use a fresh checkout for new measurements. Set `PYTHONPATH` to the CUDA-enabled libreloc Python build followed by the repository root and `SYM_RELOC_EXPORT` to the built exporter. The native-only build used a small CMake project containing `project(runtime LANGUAGES C CXX)`, `set(SYM_BUILD_PYTHON ON)` and `add_subdirectory(libreloc)` with a link to this checkout's libreloc. Configure with `-DCMAKE_BUILD_TYPE=Release -DRELOC_ENABLE_CUDA=ON -DRELOC_ENABLE_TORCH_EXT=ON -DCMAKE_CUDA_ARCHITECTURES=75` and supply Python, pybind11 and nvcc paths. Use the same settings for the profiling build except `-DRELOC_ENABLE_TORCH_EXT=OFF` and `-DCMAKE_CXX_FLAGS="-DRELOC_ENABLE_NVTX=1 -I/usr/local/cuda/include"` for the local CMake 3.22 toolchain.

Use the model source and weights specified in the [asset manifest](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue274/application-assets.json) as `build/review311/sq.py` and `sq.pth`. Restore exactly the 40 COCO val2017 JPEGs under `build/issue297/assets/coco/val2017`. Names, hashes, height and width are in `photos-0-eager.images` in the compressed request file. The model loader verifies both model digests. Compare the newly recorded image digests before interpreting results. Use a new output directory so existing records are preserved.

```sh
export OMP_NUM_THREADS=1
work="$PWD/build/review311"
mkdir -p "$work/results"
taskset -c 0-7 python -m bench.issue311.caller "$work/results" 3
taskset -c 0-7 python -m bench.issue311.arrivals "$work/results"
python -m bench.issue311.overlap "$work/results/overlap.json"
TORCH_LOGS=output_code TORCHINDUCTOR_CACHE_DIR="$work/inspect" python -m bench.issue311.lowering
PYTHONPATH="$work/profile/python:$PWD" nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$work/trace" python -m bench.issue311.overlap profile
python -m bench.issue311.score "$work"
python -m bench.issue311.planner "$work/planner"
for i in 0 1 2
do
  taskset -c 0-7 python -m bench.issue311.replay "$i" >"$work/replay-$i.json"
done
```

The score command with a directory rebuilds `results/requests.json.gz` in the checkout. To score fresh planner receipts put the four files in `bench/issue311/results` in place of the archived copies in the fresh checkout. For replay, combine the three JSON objects as a list in round order in `bench/issue311/replay.json`. The [offline commands](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#recompute-without-a-gpu) then regenerate the tables.

## Archive index

| Campaign | Source, inputs and controls |
| --- | --- |
| E1–E5, #264, #266, #268 | [Historical manifest](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue274/historical-manifest.json) pins revisions, host, Wiki archives and per-file hashes. [#264](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-264) archive SHA-256 `3d0a3a8c5dd70a6a54f37bbc9ac555eb59f1e0f005b66fd61e9d7adb9d7ccdd3`. The new prefixes and bursts reaggregate prepared-native and matched Torch under the [original definitions](https://github.com/JueonPark/sym/blob/c18fc40f0e53bbd996f5326ee99f6698b053a5fb/bench/issue264/analyze.py). |
| #271 | [Original implementation and measurements](https://github.com/JueonPark/sym/tree/69811ffe0cb0a30fdfbd611299f512d0f0ae0249/bench/issue271). The new four runs reuse the known workload catalog with fresh calibration. |
| #272 | [Captured records and scripts](https://github.com/JueonPark/sym/tree/cb25e615a31c387e5db95b0558f0c0813eb5e1f0/bench/issue272). CPU mask 0–7, one producer worker for the build comparison, eight for E3. [Build order and call windows](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Archive). |
| #274 | [Application protocol](https://github.com/JueonPark/sym/tree/20ee1e5749d4e739371a2bb586ad2648d5643e09/bench/issue274) and [archived application records](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-274), SHA-256 `f0bd9b5a13520c81907b625955a4bcf456fd7fee27471f242925310bca3361ff`. Ryzen host, mask 0–7, eight intra-op and one interop worker. Fixed-shape FP32 variants of a single photograph change the graph Inductor receives. Lower warm p95 coexists with 112-call totals of 1.907 s eager, 7.893 s Sym and 14.238 s Inductor. |
| #304, #306 | Individual PR heads and separate replay harnesses below. Both used eight Torch threads on the Ryzen host with Torch 2.14.0+cu126. Exact per-worker placement, affinity, clocks and historical driver versions are not inferred. |

[archive.py](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify) regenerates the summaries from [archived observations](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311#download-and-verify) and the two #272 archives in the tree. Its optional `build` argument regenerates the observations from the original local layout, including the #264 and #274 extracts, #298 run and matched CSV files named by digest. These historical files are only partly available through public packages. A commit author is evidence of code attribution. Authorship and custody of the experiment records require human confirmation.

### Frozen GraphSAGE replay

[PR #304](https://github.com/JueonPark/sym/pull/304) at [6ff27c6](https://github.com/JueonPark/sym/tree/6ff27c6b305964d6d60cc951e1adbad9df460eb2) is credited to Jueon Park. Its own 256-seed before and after p50s are 13.262 and 11.031 ms. Its median copy count fell from 24 to 6. The [separate matched replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Archive#graphsage) uses its benchmark function with a replacement timing callback, #297 runtime, a three-layer 500-step ogbn-products model and fixed 256- and 16-seed neighborhoods. After prechecking each arm, three processes rotate six arms over 20 neighborhoods for six rounds. Feature values and predictions match exactly and logits agree within 0.002 relative and absolute tolerance. Full times include gather, FP16 conversion, edge upload and synchronized inference. Sampling is excluded.

The runner knows all sizes and was tuned on the large trace. Two 4 MiB slots increase retained pinned memory from 2,096,800 to 9,437,184 bytes. The matched eager Torch ring pins 8 MiB with an additional 8,388,400-byte pageable temporary. Keeping a separate FP16 table adds 489,805,800 bytes. The ring wins at both sizes. Selection on unseen online requests is a separate [#310](https://github.com/JueonPark/sym/issues/310) question.

### RGB8 download

[PR #306](https://github.com/JueonPark/sym/pull/306) at [1b5b983](https://github.com/JueonPark/sym/tree/1b5b983a0e64d0888eedb31701672e33877d5e8d) is credited to Jueon Park. The [matched follow-up](https://github.com/JueonPark/sym/pull/306#issuecomment-7733759256) uses the #301 bindings. All six controls pack RGB8 on the GPU and transfer 24,883,200 bytes at 4K, half the FP16 payload. From synchronized model output to the CPU NumPy view, the direct Triton helper and explicit API include fresh pinned allocation and blocking copy. The wrapper additionally checks guards, locks and accounts. The controls cannot isolate individual wrapper operations. [#309](https://github.com/JueonPark/sym/issues/309) concerns automatic compilation.

Six warmups and 24 rotated rounds per photograph across three photos in each of three processes give 216 measured samples per arm and 1,296 byte checks. Median / nearest-rank p95 in ms are 3.314 / 9.947 eager pageable, 2.430 / 2.718 eager pinned, 2.228 / 9.313 compiled pageable, 1.292 / 1.427 compiled pinned, 1.184 / 1.326 direct pinned and 1.254 / 1.370 Sym pinned. The separate full replay measures normalized CPU input through CPU pixels, including inference, with one warmup per image and arm per round. It rotates four arms within a single process. The [paired observations](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-311-Archive#real-esrgan) distinguish initial 720p preparation from later 4K preparation. Neither a cold 4K lifecycle nor a reliable full-request advantage is established.
