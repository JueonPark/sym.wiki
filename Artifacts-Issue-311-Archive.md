## Archived process pairs

Positive E2 values mean lower completed p50 for prepared Sym versus matched Torch. Each value is 100 × (1 − Sym/Torch) within one of five process pairs.

- llm_decode/eager (%)  2.255 / 2.842 / 2.861 / 2.756 / 2.425
- llm_decode/inductor (%)  -4.447 / -3.608 / -3.555 / -2.795 / -4.525
- llm_prefill/eager (%)  -0.495 / -2.159 / 0.084 / -2.478 / -0.762
- llm_prefill/inductor (%)  -1.997 / -4.494 / -1.372 / -3.999 / -0.963
- moe_dense/eager (%)  2.575 / 2.833 / 3.051 / 2.806 / 2.707
- moe_dense/inductor (%)  2.849 / 3.231 / 3.207 / 2.985 / 2.783
- moe_sparse/eager (%)  -3.649 / -3.314 / -2.311 / -3.210 / -3.660
- moe_sparse/inductor (%)  1.645 / 1.628 / 1.665 / 1.288 / 1.114

### Prepared lifecycle and bursts on the archived RTX 2080 Ti

Medians of three process statistics, in ms. Prefixes include launch, CUDA, fixture, snapshots, owner setup, first use and all calls. Shape changes before 101, scales before 111. Only the 120 column includes owner retirement and caller cleanup. Oracle gaps are excluded.

Case | 1 | 36 | 100 | 110 | 120 | Shape update + first | Scale preparation + first | Retire
--- | --- | --- | --- | --- | --- | --- | --- | ---
llm_decode/eager/sym-prepared-native | 4600.74 | 5259.86 | 6470.62 | 6673.95 | 7011.96 | 28.02 | 28.02 | 138.24
llm_decode/eager/torch-baseline | 4541.12 | 5225.39 | 6474.67 | 6682.39 | 7024.34 | 25.38 | 28.09 | 136.72
llm_decode/inductor/sym-prepared-native | 22323.72 | 22960.10 | 24121.78 | 24311.92 | 24767.66 | 26.97 | 27.44 | 295.00
llm_decode/inductor/torch-baseline | 22170.79 | 22798.53 | 23948.15 | 24134.41 | 24563.68 | 24.33 | 26.46 | 240.29
moe_sparse/eager/sym-prepared-native | 4734.56 | 4835.18 | 5018.71 | 5127.51 | 5335.09 | 26.01 | 15.05 | 109.80
moe_sparse/eager/torch-baseline | 4781.42 | 4877.76 | 5051.87 | 5160.40 | 5370.71 | 23.93 | 14.79 | 109.55
moe_sparse/inductor/sym-prepared-native | 9449.09 | 9579.25 | 9823.42 | 12666.93 | 13000.77 | 2762.87 | 18.32 | 199.87
moe_sparse/inductor/torch-baseline | 9532.08 | 9663.11 | 9900.37 | 12756.58 | 13087.22 | 2745.43 | 18.17 | 195.88

A separate physical reservation targets 1 GiB free per process. Each process completes 30 bursts of eight requests with 1, 2 or 4 callers. Throughput uses summed burst times. Percentiles interpolate within 240 requests. The sampled device increment above reservation is a lower bound, distinct from pinned host memory and allocator peaks.

Case | Requests/s | Service p50 / p95 ms | Sojourn p50 / p95 ms | Sampled MiB
--- | --- | --- | --- | ---
llm_decode/c1/sym-prepared-native | 51.4 | 18.958 / 20.583 | 90.459 / 153.293 | 332.0
llm_decode/c1/torch-baseline | 51.0 | 19.416 / 19.676 | 89.508 / 156.053 | 298.0
llm_decode/c2/sym-prepared-native | 57.1 | 34.330 / 37.255 | 87.362 / 140.023 | 540.0
llm_decode/c2/torch-baseline | 55.5 | 35.067 / 39.698 | 93.260 / 145.222 | 430.0
llm_decode/c4/sym-prepared-native | 51.3 | 74.996 / 86.496 | 117.576 / 156.480 | 956.0
llm_decode/c4/torch-baseline | 48.2 | 80.067 / 90.962 | 126.851 / 166.555 | 694.0
moe_sparse/c1/sym-prepared-native | 330.4 | 2.961 / 3.108 | 13.477 / 24.584 | 184.0
moe_sparse/c1/torch-baseline | 357.4 | 2.722 / 2.791 | 12.591 / 22.238 | 170.0
moe_sparse/c2/sym-prepared-native | 417.9 | 4.532 / 4.952 | 11.598 / 19.007 | 270.0
moe_sparse/c2/torch-baseline | 398.3 | 4.685 / 5.301 | 12.223 / 20.032 | 242.0
moe_sparse/c4/sym-prepared-native | 450.5 | 8.293 / 9.570 | 13.308 / 17.720 | 442.0
moe_sparse/c4/torch-baseline | 418.2 | 9.143 / 9.979 | 14.192 / 19.157 | 386.0

### SqueezeNet

Round | Eager ms | Inductor ms | Sym ms | Sym/Inductor | Ratio omitting round
--- | --- | --- | --- | --- | ---
1 | 5.437 | 4.494 | 4.013 | 0.893 | 0.777
2 | 7.806 | 4.299 | 3.837 | 0.892 | 0.777
3 | 6.367 | 8.488 | 3.848 | 0.453 | 0.890
4 | 4.896 | 5.183 | 4.815 | 0.929 | 0.771
5 | 5.550 | 4.862 | 4.295 | 0.883 | 0.778
6 | 5.497 | 6.061 | 5.162 | 0.852 | 0.784

Geometric mean 0.795, paired 95% bootstrap endpoints 0.634 / 0.904 (20,000 draws, seed 274). The process p95 is order statistic 92 of calls 17–112. The single first-use fallback is charged to call 1 and the lifecycle. Calls 2–16 warm up. Six rounds × three arms × 112 = 2,016 outputs.

### Captured producer

Warm process medians in ms, each over 30 calls following first use and five warmups.

- generic/materialized  0.709 / 0.641 / 0.652
- generic/captured_artifact  1.102 / 1.044 / 1.040
- generic/manual  0.331 / 0.272 / 0.266
- generic/eager_torch  0.365 / 0.294 / 0.307
- generic/inductor  0.384 / 0.377 / 0.357
- generic/automatic_endpoint  1.395 / 1.361 / 1.330
- specialized/materialized  0.581 / 0.530 / 0.541
- specialized/captured_artifact  0.187 / 0.147 / 0.156
- specialized/manual  0.222 / 0.193 / 0.217
- specialized/eager_torch  0.232 / 0.199 / 0.204
- specialized/inductor  0.292 / 0.248 / 0.273
- specialized/automatic_endpoint  0.468 / 0.435 / 0.467

Build order was generic first in rounds 1 and 3, specialized first in round 2. Arm order follows the six rows above. The first warm sample starts at row 1, 2 or 3 by round, then rotates by one each sample. Automatic acquisition precedes the other first calls.

### Dynamic call denominators

All 60 calls are timed, including the 12-call first cycle. Exclusions count graph sites. Positions below are one-based calls on the original path in each of five cycles. The all-on counts are per process. Hits and preparations partition native calls.

Trace | Original positions | Native first / repeat | Preparations | Hits | Group rebinds | Evictions
--- | --- | --- | --- | --- | --- | ---
layout_cast | 7, 9, 12 | 9 / 36 | 5 | 40 | 40 | 0
kv_restore | 7, 9, 12 | 9 / 36 | 5 | 40 | 40 | 0
dequant_live | 7, 9 | 10 / 40 | 50 | 0 | 0 | 18
index_live | 9 | 11 / 44 | 7 | 48 | 0 | 0

Position 7 requires conditional materialization, 9 is empty and 12 has an unsupported symbolic expression where listed. Every native indexed call still binds live indices.

### GraphSAGE

Full request p50 and nearest-rank p95 in ms over 360 observations per row.

- large/compiled_ring  11.490 / 12.834
- large/eager  18.144 / 20.414
- large/eager_ring  11.136 / 12.616
- large/native  13.008 / 14.665
- large/pr304  11.327 / 12.811
- large/static_fp16_ring  9.924 / 10.937
- small/compiled_ring  1.188 / 3.045
- small/eager  1.218 / 2.945
- small/eager_ring  1.110 / 2.556
- small/native  1.443 / 2.692
- small/pr304  1.448 / 2.664
- small/static_fp16_ring  1.097 / 2.657

### Real-ESRGAN

Full 4K warm p50 in ms for Sym and eager GPU packing, respectively, 970.505 / 972.246.
Differences of medians in paired rounds (Sym minus eager, ms)  -1.500 / -2.587 / -1.547 / -1.627

Preparation and one download in sequence for output heights 720, 1440 and 2160 (ms)  489.738 / 11.929 / 22.187
The first preparation is at 720p. The 4K preparation shares a warm process. The 36 measured 4K calls sum to 34939.16 ms for Sym (34961.35 including its size-specific setup) and 34993.05 ms for eager. This excludes warmups, earlier sizes, validation and shutdown.

Postprocessing differences of medians in paired processes (Sym minus direct_triton_pin, ms)  0.055 / 0.062 / 0.060

Postprocessing differences of medians in paired processes (Sym minus compiled_pin, ms)  -0.044 / -0.046 / -0.046

The four rotated rounds share one full process (nine observations per arm per round). The three separate postprocessing processes each rotate 24 rounds over three photos. These spreads describe repeated measurements. They cannot establish a population speedup.
