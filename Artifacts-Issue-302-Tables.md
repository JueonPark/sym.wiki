# Complete measurement tables

[Downloads](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302) · [Full report](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Results) · [Optimization priorities](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Strategy) · [GPU and CPU profiles](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Diagnosis) · [Methods](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) · [Implementation](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations) · [Replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)

File paths refer to `qwen-serving/` inside the [English archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302).

These tables group measurements by run. Values are medians unless the column reports p50 / p95, a peak, an extreme or a count. Transfer volumes include KV copies only. See the [study design](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods) and [policy definitions](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#implementations).

## Single-request prefill and cache transfers

Restore and the subsequent 32-token suffix were timed with separate fences in the stage experiment. Hit TTFT covers both stages without a fence between them. Cold prefill with CPU export includes completion of the final transfer. Times are in ms.

The cold paths in `pref16` and `pref32` shared a GPU memory pool. The harness released idle memory and warmed each path separately in `clean16`, `clean32`, `pref64`, `compact64` and `memory64`. The separate `pref-16` experiment used four documents.

| Run / path | Scope | Trials | p50 / p95 | 32-token suffix p50 / p95 | Peak MiB |
|:---|---:|---:|---:|---:|---:|
| pref-4 / `cold` | prefill | 20 | 554.23 / 556.56 | — | 8,629 |
| pref-4 / `prefix` | prefill | 20 | 546.40 / 548.99 | — | 8,621 |
| pref-4 / `sym_bind` | hit | 20 | 85.10 / 130.11 | — | 8,941 |
| pref-4 / `sym_bind` | stages | 20 | 22.67 / 22.93 | 54.33 / 110.18 | 8,311 |
| pref-4 / `sym_view` | hit | 20 | 69.88 / 142.77 | — | 8,887 |
| pref-4 / `sym_view` | stages | 20 | 25.91 / 26.22 | 51.30 / 113.99 | 8,887 |
| pref-4 / `torch_bind` | hit | 20 | 77.35 / 123.23 | — | 8,941 |
| pref-4 / `torch_bind` | stages | 20 | 22.56 / 22.83 | 40.68 / 75.12 | 8,311 |
| pref-4 / `torch_view` | hit | 20 | 84.69 / 130.11 | — | 8,887 |
| pref-4 / `torch_view` | stages | 20 | 25.70 / 26.15 | 40.46 / 98.07 | 8,887 |
| pref-8 / `cold` | prefill | 20 | 1,250.15 / 1,253.02 | — | 9,514 |
| pref-8 / `prefix` | prefill | 20 | 1,235.30 / 1,237.51 | — | 9,507 |
| pref-8 / `sym_bind` | hit | 20 | 110.00 / 147.00 | — | 10,141 |
| pref-8 / `sym_bind` | stages | 20 | 45.72 / 45.75 | 58.15 / 96.62 | 8,887 |
| pref-8 / `sym_view` | hit | 20 | 111.11 / 154.05 | — | 10,039 |
| pref-8 / `sym_view` | stages | 20 | 51.96 / 52.09 | 57.67 / 68.72 | 10,039 |
| pref-8 / `torch_bind` | hit | 20 | 109.77 / 142.83 | — | 10,141 |
| pref-8 / `torch_bind` | stages | 20 | 45.60 / 45.64 | 59.02 / 92.47 | 8,887 |
| pref-8 / `torch_view` | hit | 20 | 118.65 / 151.10 | — | 10,039 |
| pref-8 / `torch_view` | stages | 20 | 51.84 / 52.48 | 57.85 / 91.04 | 10,039 |
| pref-16 / `cold` | prefill | 20 | 2,979.99 / 3,174.17 | — | 11,286 |
| pref-16 / `prefix` | prefill | 20 | 2,964.12 / 3,080.18 | — | 11,279 |
| pref-16 / `sym_bind` | hit | 20 | 180.74 / 183.75 | — | 12,543 |
| pref-16 / `sym_bind` | stages | 20 | 91.29 / 91.37 | 89.76 / 92.21 | 10,039 |
| pref-16 / `sym_view` | hit | 20 | 193.69 / 194.82 | — | 12,343 |
| pref-16 / `sym_view` | stages | 20 | 103.55 / 103.64 | 90.39 / 91.71 | 12,343 |
| pref-16 / `torch_bind` | hit | 20 | 181.54 / 183.52 | — | 12,543 |
| pref-16 / `torch_bind` | stages | 20 | 91.17 / 91.23 | 90.04 / 97.55 | 10,039 |
| pref-16 / `torch_view` | hit | 20 | 194.07 / 195.90 | — | 12,343 |
| pref-16 / `torch_view` | stages | 20 | 103.42 / 104.02 | 89.69 / 92.49 | 12,343 |
| dense-4 / `sym_dense` | hit | 20 | 94.00 / 142.40 | — | 8,957 |
| dense-4 / `sym_dense` | stages | 20 | 29.52 / 29.74 | 49.79 / 97.11 | 8,887 |
| dense-4 / `torch_dense` | hit | 20 | 76.59 / 150.72 | — | 9,463 |
| dense-4 / `torch_dense` | stages | 20 | 28.27 / 28.75 | 51.07 / 87.33 | 9,463 |
| dense-8 / `sym_dense` | hit | 20 | 115.09 / 152.54 | — | 10,173 |
| dense-8 / `sym_dense` | stages | 20 | 57.28 / 57.80 | 58.58 / 104.10 | 10,039 |
| dense-8 / `torch_dense` | hit | 20 | 122.10 / 158.27 | — | 11,191 |
| dense-8 / `torch_dense` | stages | 20 | 56.09 / 56.60 | 68.99 / 97.53 | 11,191 |
| export-4 / `sym_evict` | export | 20 | 26.38 / 26.88 | — | 8,311 |
| export-4 / `torch_loop` | export | 20 | 31.94 / 35.03 | — | 8,319 |
| export-4 / `torch_stack` | export | 20 | 25.59 / 25.81 | — | 8,887 |
| export-8 / `sym_evict` | export | 20 | 51.68 / 54.73 | — | 8,887 |
| export-8 / `torch_loop` | export | 20 | 57.15 / 58.83 | — | 8,903 |
| export-8 / `torch_stack` | export | 20 | 50.91 / 55.00 | — | 10,039 |
| export-16 / `sym_evict` | export | 20 | 192.97 / 195.25 | — | 10,039 |
| export-16 / `torch_loop` | export | 20 | 110.38 / 111.98 | — | 10,071 |
| export-16 / `torch_stack` | export | 20 | 101.75 / 102.23 | — | 12,343 |
| isolated16 / `sym_chunk` | export | 20 | 103.93 / 105.76 | — | 10,039 |
| isolated16 / `sym_evict` | export | 20 | 103.10 / 104.42 | — | 10,039 |
| isolated16 / `torch_loop` | export | 20 | 111.40 / 114.18 | — | 10,071 |
| isolated16 / `torch_stack` | export | 20 | 102.31 / 102.43 | — | 12,343 |
| first8 / `sym_full` | isolated_hit | 20 | 109.01 / 110.94 | — | 10,039 |
| first8 / `sym_g1` | isolated_hit | 20 | 58.94 / 77.56 | — | 7,934 |
| first8 / `sym_g3` | isolated_hit | 20 | 58.42 / 73.99 | — | 8,062 |
| first8 / `sym_g6` | isolated_hit | 20 | 62.23 / 67.50 | — | 8,257 |
| first8 / `sym_slab` | isolated_hit | 20 | 96.56 / 98.95 | — | 9,024 |
| first8 / `torch_full` | isolated_hit | 20 | 109.21 / 112.05 | — | 10,039 |
| first8 / `torch_g1` | isolated_hit | 20 | 56.84 / 77.12 | — | 7,934 |
| first8 / `torch_g3` | isolated_hit | 20 | 58.85 / 107.71 | — | 8,062 |
| first8 / `torch_g6` | isolated_hit | 20 | 62.09 / 105.53 | — | 8,257 |
| first8 / `torch_slab` | isolated_hit | 20 | 96.37 / 108.00 | — | 9,024 |
| first16 / `sym_full` | isolated_hit | 20 | 193.24 / 193.93 | — | 12,343 |
| first16 / `sym_g1` | isolated_hit | 20 | 96.21 / 97.60 | — | 8,127 |
| first16 / `sym_g3` | isolated_hit | 20 | 99.67 / 100.13 | — | 8,384 |
| first16 / `sym_g6` | isolated_hit | 20 | 105.67 / 106.30 | — | 8,771 |
| first16 / `sym_slab` | isolated_hit | 20 | 167.57 / 168.81 | — | 10,304 |
| first16 / `torch_full` | isolated_hit | 20 | 192.20 / 193.45 | — | 12,343 |
| first16 / `torch_g1` | isolated_hit | 20 | 96.36 / 98.37 | — | 8,127 |
| first16 / `torch_g3` | isolated_hit | 20 | 99.48 / 99.67 | — | 8,384 |
| first16 / `torch_g6` | isolated_hit | 20 | 105.81 / 106.44 | — | 8,771 |
| first16 / `torch_slab` | isolated_hit | 20 | 167.16 / 168.26 | — | 10,304 |
| first4 / `sym_full` | isolated_hit | 20 | 67.19 / 102.32 | — | 8,887 |
| first4 / `sym_g1` | isolated_hit | 20 | 42.46 / 92.07 | — | 7,837 |
| first4 / `sym_g3` | isolated_hit | 20 | 42.07 / 90.36 | — | 7,902 |
| first4 / `sym_g6` | isolated_hit | 20 | 43.41 / 78.79 | — | 8,001 |
| first4 / `sym_slab` | isolated_hit | 20 | 61.87 / 99.87 | — | 8,383 |
| first4 / `torch_full` | isolated_hit | 20 | 66.95 / 85.08 | — | 8,887 |
| first4 / `torch_g1` | isolated_hit | 20 | 45.91 / 120.08 | — | 7,837 |
| first4 / `torch_g3` | isolated_hit | 20 | 42.09 / 86.68 | — | 7,902 |
| first4 / `torch_g6` | isolated_hit | 20 | 43.43 / 79.43 | — | 8,001 |
| first4 / `torch_slab` | isolated_hit | 20 | 60.88 / 71.75 | — | 8,383 |
| pref16 / `sym_g1` | isolated_hit | 10 | 97.28 / 100.48 | — | 8,127 |
| pref16 / `sym_g3` | isolated_hit | 10 | 100.63 / 101.30 | — | 8,384 |
| pref16 / `torch_dump` | cold_long | 6 | 3,140.66 / 3,144.61 | — | 9,105 |
| pref16 / `torch_g1` | isolated_hit | 10 | 97.41 / 101.70 | — | 8,127 |
| pref16 / `torch_g3` | isolated_hit | 10 | 100.38 / 101.00 | — | 8,384 |
| pref16 / `torch_no_kv` | cold_long | 6 | 6,007.80 / 6,180.85 | — | 9,332 |
| pref16 / `torch_overlap` | cold_long | 6 | 3,038.58 / 3,045.99 | — | 9,105 |
| pref16 / `torch_serial` | isolated_hit | 10 | 186.92 / 189.87 | — | 8,063 |
| pref16 / `torch_valid` | cold_long | 6 | 3,017.07 / 3,024.34 | — | 8,977 |
| pref32 / `sym_g1` | isolated_hit | 10 | 191.03 / 191.76 | — | 8,512 |
| pref32 / `sym_g3` | isolated_hit | 10 | 197.90 / 198.75 | — | 9,025 |
| pref32 / `torch_dump` | cold_long | 6 | 8,292.29 / 8,432.53 | — | 10,474 |
| pref32 / `torch_g1` | isolated_hit | 10 | 190.70 / 191.07 | — | 8,512 |
| pref32 / `torch_g3` | isolated_hit | 10 | 197.94 / 198.67 | — | 9,025 |
| pref32 / `torch_no_kv` | cold_long | 6 | 55,426.45 / 90,875.20 | — | 12,463 |
| pref32 / `torch_overlap` | cold_long | 6 | 8,288.02 / 8,360.83 | — | 10,474 |
| pref32 / `torch_serial` | isolated_hit | 10 | 344.79 / 349.06 | — | 8,384 |
| pref32 / `torch_valid` | cold_long | 6 | 8,111.31 / 8,336.43 | — | 10,218 |
| pref64 / `sym_g1` | isolated_hit | 10 | 380.16 / 485.08 | — | 9,283 |
| pref64 / `sym_g3` | isolated_hit | 10 | 393.77 / 492.95 | — | 10,308 |
| pref64 / `torch_dump` | cold_long | 6 | 36,614.72 / 37,337.83 | — | 13,210 |
| pref64 / `torch_g1` | isolated_hit | 10 | 379.74 / 500.84 | — | 9,283 |
| pref64 / `torch_g3` | isolated_hit | 10 | 393.65 / 502.83 | — | 10,308 |
| pref64 / `torch_overlap` | cold_long | 6 | 36,901.27 / 36,999.96 | — | 13,210 |
| pref64 / `torch_serial` | isolated_hit | 10 | 679.92 / 781.56 | — | 9,027 |
| pref64 / `torch_valid` | cold_long | 6 | 23,630.92 / 23,956.22 | — | 12,698 |
| clean16 / `sym_g1` | isolated_hit | 10 | 98.42 / 103.46 | — | 8,127 |
| clean16 / `sym_g3` | isolated_hit | 10 | 102.18 / 103.15 | — | 8,384 |
| clean16 / `torch_dump` | cold_long | 6 | 3,129.89 / 3,177.39 | — | 9,105 |
| clean16 / `torch_g1` | isolated_hit | 10 | 98.10 / 101.13 | — | 8,127 |
| clean16 / `torch_g3` | isolated_hit | 10 | 101.94 / 102.01 | — | 8,384 |
| clean16 / `torch_no_kv` | cold_long | 6 | 6,006.79 / 6,032.83 | — | 9,332 |
| clean16 / `torch_overlap` | cold_long | 6 | 3,033.72 / 3,063.85 | — | 9,105 |
| clean16 / `torch_serial` | isolated_hit | 10 | 188.54 / 190.63 | — | 8,063 |
| clean16 / `torch_valid` | cold_long | 6 | 3,032.35 / 3,035.24 | — | 8,977 |
| clean32 / `sym_g1` | isolated_hit | 10 | 194.48 / 195.75 | — | 8,512 |
| clean32 / `sym_g3` | isolated_hit | 10 | 200.07 / 200.64 | — | 9,025 |
| clean32 / `torch_dump` | cold_long | 6 | 8,360.93 / 8,431.52 | — | 10,474 |
| clean32 / `torch_g1` | isolated_hit | 10 | 194.52 / 195.54 | — | 8,512 |
| clean32 / `torch_g3` | isolated_hit | 10 | 200.03 / 200.69 | — | 9,025 |
| clean32 / `torch_no_kv` | cold_long | 6 | 19,858.12 / 19,897.98 | — | 12,463 |
| clean32 / `torch_overlap` | cold_long | 6 | 8,209.59 / 8,304.82 | — | 10,474 |
| clean32 / `torch_serial` | isolated_hit | 10 | 348.07 / 350.23 | — | 8,384 |
| clean32 / `torch_valid` | cold_long | 6 | 7,973.42 / 7,980.89 | — | 10,218 |
| compact64 / `sym_g1` | isolated_hit | 10 | 385.88 / 503.50 | — | 9,283 |
| compact64 / `sym_g3` | isolated_hit | 10 | 400.45 / 514.21 | — | 10,308 |
| compact64 / `torch_g1` | isolated_hit | 10 | 385.71 / 404.76 | — | 9,283 |
| compact64 / `torch_g3` | isolated_hit | 10 | 400.41 / 518.69 | — | 10,308 |
| compact64 / `torch_on_demand` | cold_long | 6 | 24,402.89 / 24,481.03 | — | 12,698 |
| compact64 / `torch_serial` | isolated_hit | 10 | 676.72 / 769.21 | — | 9,027 |
| compact64 / `torch_tile` | cold_long | 6 | 24,416.84 / 24,514.98 | — | 12,714 |
| memory64 / `sym_g1` | isolated_hit | 10 | 382.67 / 520.05 | — | 9,283 |
| memory64 / `sym_g3` | isolated_hit | 10 | 397.07 / 506.72 | — | 10,308 |
| memory64 / `torch_g1` | isolated_hit | 10 | 385.04 / 496.19 | — | 9,283 |
| memory64 / `torch_g3` | isolated_hit | 10 | 398.45 / 513.98 | — | 10,308 |
| memory64 / `torch_mul` | cold_long | 6 | 24,166.55 / 24,346.26 | — | 11,481 |
| memory64 / `torch_mul_overlap` | cold_long | 6 | 23,794.40 / 23,946.38 | — | 11,994 |
| memory64 / `torch_on_demand` | cold_long | 6 | 24,227.11 / 24,389.88 | — | 12,698 |
| memory64 / `torch_overlap` | cold_long | 6 | 40,953.86 / 41,156.21 | — | 13,210 |
| memory64 / `torch_serial` | isolated_hit | 10 | 675.94 / 772.41 | — | 9,027 |

## Cost of submitting a GPU copy

Each copy used actual KV from an 8K prefix with synchronization before and after. Each path ran 40 times per size. Submission ends at host return. Completion includes GPU synchronization. The units differ.

`torch_out` copies into an existing output. `torch_pack` and `sym_pack` allocate a new GPU buffer per input. `torch_list` copies each tensor separately. `sym_list` validates adjacent CPU views and submits one transfer.

| Path | MiB | Copies | Submit μs p50 / p95 | Complete ms p50 / p95 |
|:---|---:|---:|---:|---:|
| `torch_out` | 0.141 | 1 | 23.4 / 28.6 | 0.043 / 0.091 |
| `torch_pack` | 0.141 | 1 | 17.8 / 34.2 | 0.040 / 0.096 |
| `sym_pack` | 0.141 | 1 | 96.6 / 135.9 | 0.108 / 0.173 |
| `sym_list` | 0.141 | 1 | 281.8 / 355.4 | 0.306 / 0.415 |
| `torch_list` | 0.141 | 72 | 503.5 / 4,240.4 | 0.990 / 4.299 |
| `torch_out` | 32.000 | 1 | 24.1 / 29.7 | 1.321 / 1.334 |
| `torch_pack` | 32.000 | 1 | 31.0 / 44.4 | 1.327 / 1.348 |
| `sym_pack` | 32.000 | 1 | 104.8 / 144.5 | 1.388 / 1.428 |
| `sym_list` | 32.000 | 1 | 91.3 / 101.3 | 1.386 / 1.397 |
| `torch_list` | 32.000 | 2 | 41.1 / 81.1 | 1.329 / 1.340 |
| `torch_out` | 192.000 | 1 | 27.8 / 46.5 | 7.706 / 7.758 |
| `torch_pack` | 192.000 | 1 | 35.7 / 52.0 | 7.706 / 7.751 |
| `sym_pack` | 192.000 | 1 | 119.2 / 189.0 | 7.795 / 7.835 |
| `sym_list` | 192.000 | 1 | 134.3 / 160.8 | 7.792 / 7.846 |
| `torch_list` | 192.000 | 12 | 151.1 / 198.9 | 7.724 / 7.767 |
| `torch_out` | 1,152.000 | 1 | 31.9 / 69.6 | 45.985 / 46.037 |
| `torch_pack` | 1,152.000 | 1 | 44.5 / 76.8 | 45.995 / 46.067 |
| `sym_pack` | 1,152.000 | 1 | 203.6 / 313.6 | 46.140 / 46.282 |
| `sym_list` | 1,152.000 | 1 | 367.3 / 501.6 | 46.290 / 46.483 |
| `torch_list` | 1,152.000 | 72 | 596.1 / 909.2 | 46.128 / 46.186 |

## Concurrent requests

Throughput includes the first token. Decode cost divides elapsed time after the first pass by the total decode token count. Other times are per request. ITL is the interval between consecutive tokens. Longest gap is the p95 of per-request maxima. Times are in ms.

Restores and CPU↔GPU traffic are per request here. Restores count turns, each of which can issue several copies. Native memory is retained by the transfer context after the run and may be reused within the process.

### 8K · 4 requests · incremental changes

service8 raw data (`runs/service8.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_bind` | 1 | 7.40 | 133.68 | 339.3 / 583.2 | 544.9 / 628.3 | 680.6 | 9,106.1 / 9,523.8 |
| `sym_bind` | 1 | 7.29 | 135.83 | 332.5 / 572.8 | 546.8 / 612.6 | 644.6 | 9,174.2 / 9,392.9 |
| `torch_delta` | 1 | 11.67 | 84.45 | 261.7 / 417.5 | 331.5 / 416.3 | 450.1 | 5,707.6 / 6,177.7 |
| `sym_delta` | 1 | 11.59 | 84.91 | 264.6 / 431.8 | 335.9 / 396.3 | 420.7 | 5,714.9 / 5,988.3 |
| `torch_full` | 1 | 7.24 | 136.55 | 352.6 / 600.8 | 552.7 / 644.5 | 693.9 | 9,292.0 / 9,771.4 |
| `sym_full` | 1 | 7.07 | 140.19 | 352.8 / 596.0 | 569.2 / 640.6 | 686.6 | 9,510.8 / 9,940.3 |
| `torch_once` | 1 | 20.47 | 44.93 | 276.9 / 446.7 | 161.9 / 353.5 | 434.3 | 3,226.4 / 3,559.3 |
| `sym_once` | 1 | 20.80 | 44.25 | 278.7 / 452.2 | 175.1 / 316.8 | 391.7 | 3,211.3 / 4,028.2 |
| `torch_pipe` | 1 | 15.20 | 63.31 | 301.8 / 434.6 | 242.3 / 382.7 | 429.2 | 4,398.5 / 4,865.2 |
| `sym_pipe` | 1 | 16.18 | 59.09 | 306.5 / 441.5 | 226.1 / 360.2 | 432.4 | 4,137.3 / 4,704.9 |
| `torch_slab` | 1 | 12.18 | 81.14 | 245.8 / 390.5 | 322.6 / 392.5 | 466.1 | 5,510.3 / 5,912.3 |
| `sym_slab` | 1 | 11.57 | 85.65 | 248.2 / 406.9 | 329.4 / 401.0 | 423.3 | 5,697.4 / 5,916.5 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_bind` | 17 | 19,672.88 | 18,520.88 | 1,157.55 | 10,141 | 12,510 | 0 |
| `sym_bind` | 17 | 19,672.88 | 18,520.88 | 1,157.55 | 10,141 | 12,510 | 0 |
| `torch_delta` | 17 | 19,672.88 | 6.61 | 1,157.55 | 10,141 | 10,192 | 0 |
| `sym_delta` | 17 | 19,672.88 | 6.61 | 1,157.55 | 10,141 | 10,192 | 0 |
| `torch_full` | 17 | 19,672.88 | 18,520.88 | 1,157.55 | 10,052 | 12,570 | 0 |
| `sym_full` | 17 | 19,672.88 | 18,520.88 | 1,157.55 | 10,052 | 12,570 | 0 |
| `torch_once` | 1 | 1,152.00 | 0.00 | 0.00 | 13,508 | 13,708 | 0 |
| `sym_once` | 1 | 1,152.00 | 0.00 | 0.00 | 13,508 | 13,708 | 0 |
| `torch_pipe` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,182 | 11,362 | 0 |
| `sym_pipe` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,182 | 11,362 | 0 |
| `torch_slab` | 17 | 19,787.62 | 6.61 | 1,164.30 | 9,024 | 9,042 | 0 |
| `sym_slab` | 17 | 19,787.62 | 6.61 | 1,164.30 | 9,024 | 9,042 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Bind views directly · q1 | 3 / 6 | 0.997 | 0.969 | 1.068 |
| Save changed rows only · q1 | 4 / 6 | 1.012 | 0.931 | 1.098 |
| Full restore and writeback · q1 | 2 / 6 | 0.975 | 0.943 | 1.027 |
| Restore once and keep on GPU · q1 | 4 / 6 | 1.028 | 0.803 | 1.116 |
| Fixed capacity and prefetch · q1 | 3 / 6 | 1.032 | 0.910 | 1.231 |
| Fixed capacity and incremental writes · q1 | 1 / 6 | 0.970 | 0.937 | 1.124 |

### 16K · 2 requests · incremental changes

service16 raw data (`runs/service16.jsonl`) · 2 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_bind` | 1 | 3.30 | 304.03 | 320.7 / 466.7 | 487.0 / 955.4 | 1,106.1 | 10,257.0 / 10,655.4 |
| `sym_bind` | 1 | 3.28 | 306.46 | 322.3 / 471.6 | 488.5 / 956.2 | 1,060.2 | 10,191.8 / 10,592.2 |
| `torch_delta` | 1 | 7.35 | 133.32 | 268.9 / 361.2 | 263.7 / 301.0 | 331.8 | 4,595.2 / 4,810.6 |
| `sym_delta` | 1 | 7.39 | 132.60 | 269.4 / 362.0 | 263.1 / 296.4 | 315.9 | 4,589.4 / 4,738.8 |
| `torch_full` | 1 | 3.02 | 332.87 | 341.4 / 510.0 | 522.3 / 1,102.1 | 2,218.8 | 11,116.5 / 12,229.1 |
| `sym_full` | 1 | 3.07 | 327.60 | 341.1 / 497.0 | 530.2 / 995.5 | 1,379.9 | 10,929.6 / 11,213.2 |
| `torch_once` | 1 | 18.13 | 46.41 | 289.0 / 403.3 | 72.8 / 205.6 | 281.0 | 1,851.1 / 2,157.1 |
| `sym_once` | 1 | 15.46 | 56.75 | 287.7 / 403.5 | 106.3 / 213.9 | 321.8 | 2,181.4 / 2,582.8 |
| `torch_pipe` | 1 | 10.15 | 94.03 | 297.6 / 339.9 | 185.2 / 253.9 | 298.9 | 3,323.8 / 3,507.1 |
| `sym_pipe` | 1 | 10.16 | 93.97 | 297.7 / 339.2 | 185.6 / 242.2 | 258.2 | 3,328.8 / 3,423.4 |
| `torch_slab` | 1 | 7.86 | 124.64 | 250.9 / 337.4 | 245.6 / 299.5 | 324.3 | 4,255.3 / 4,710.8 |
| `sym_slab` | 1 | 7.76 | 126.49 | 252.2 / 342.0 | 247.0 / 299.8 | 320.0 | 4,329.0 / 4,485.7 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_bind` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,543 | 17,214 | 0 |
| `sym_bind` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,543 | 17,214 | 0 |
| `torch_delta` | 17 | 39,256.88 | 6.61 | 2,309.55 | 12,543 | 12,592 | 0 |
| `sym_delta` | 17 | 39,256.88 | 6.61 | 2,309.55 | 12,543 | 12,592 | 0 |
| `torch_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `sym_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `torch_once` | 1 | 2,304.00 | 0.00 | 0.00 | 14,651 | 15,052 | 0 |
| `sym_once` | 1 | 2,304.00 | 0.00 | 0.00 | 14,651 | 15,052 | 0 |
| `torch_pipe` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,616 | 14,946 | 0 |
| `sym_pipe` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,616 | 14,946 | 0 |
| `torch_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,304 | 10,322 | 0 |
| `sym_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,304 | 10,322 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Bind views directly · q1 | 4 / 6 | 1.003 | 0.969 | 1.024 |
| Save changed rows only · q1 | 4 / 6 | 1.006 | 0.964 | 1.046 |
| Full restore and writeback · q1 | 5 / 6 | 1.014 | 0.991 | 1.114 |
| Restore once and keep on GPU · q1 | 1 / 6 | 0.794 | 0.744 | 1.103 |
| Fixed capacity and prefetch · q1 | 4 / 6 | 1.001 | 0.969 | 1.026 |
| Fixed capacity and incremental writes · q1 | 2 / 6 | 0.987 | 0.947 | 1.081 |

### 16K · allocation rounding

alloc16 raw data (`runs/alloc16.jsonl`) · 2 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_full` | 1 | 4.14 | 238.06 | 328.1 / 488.9 | 483.8 / 534.9 | 569.2 | 8,171.6 / 8,472.8 |
| `sym_full` | 1 | 4.07 | 243.55 | 317.9 / 490.6 | 489.6 / 541.4 | 563.9 | 8,292.3 / 8,486.3 |
| `torch_reuse` | 1 | 18.46 | 47.31 | 255.1 / 356.3 | 79.6 / 201.1 | 242.7 | 1,800.8 / 2,187.5 |
| `sym_reuse` | 1 | 19.89 | 43.03 | 253.6 / 359.8 | 66.8 / 195.5 | 274.3 | 1,697.9 / 2,147.4 |
| `torch_slab` | 1 | 7.85 | 124.91 | 245.2 / 336.5 | 240.2 / 296.2 | 322.9 | 4,256.3 / 4,534.7 |
| `sym_slab` | 1 | 7.53 | 130.58 | 251.2 / 343.5 | 254.0 / 308.6 | 327.3 | 4,395.7 / 4,576.5 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,413 | 15,086 | 0 |
| `sym_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,413 | 15,086 | 0 |
| `torch_reuse` | 1 | 2,310.75 | 0.00 | 0.00 | 12,671 | 12,684 | 0 |
| `sym_reuse` | 1 | 2,310.75 | 0.00 | 0.00 | 12,671 | 12,684 | 0 |
| `torch_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,335 | 10,348 | 0 |
| `sym_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,335 | 10,348 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Full restore and writeback · q1 | 2 / 6 | 0.971 | 0.952 | 1.038 |
| Keep fixed buffer on GPU · q1 | 3 / 6 | 0.988 | 0.806 | 1.518 |
| Fixed capacity and incremental writes · q1 | 1 / 6 | 0.980 | 0.863 | 1.021 |

### 4K · 4 requests · incremental changes

repeat4 raw data (`runs/repeat4.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_bind` | 1 | 12.18 | 81.44 | 223.7 / 370.1 | 327.3 / 406.9 | 456.7 | 5,512.9 / 5,841.6 |
| `sym_bind` | 1 | 12.11 | 81.00 | 234.3 / 407.4 | 329.0 / 390.9 | 429.1 | 5,512.6 / 5,924.3 |
| `torch_delta` | 1 | 16.86 | 58.43 | 181.1 / 337.9 | 224.9 / 309.9 | 361.0 | 3,947.0 / 4,083.7 |
| `sym_delta` | 1 | 16.81 | 58.70 | 164.5 / 285.0 | 228.3 / 326.5 | 361.5 | 3,976.0 / 4,552.6 |
| `torch_full` | 1 | 11.23 | 88.35 | 245.2 / 400.0 | 352.0 / 443.4 | 485.6 | 5,935.5 / 6,466.5 |
| `sym_full` | 1 | 11.63 | 84.68 | 226.9 / 414.7 | 340.6 / 446.0 | 484.7 | 5,787.2 / 6,625.5 |
| `torch_once` | 1 | 24.65 | 39.14 | 182.1 / 298.5 | 140.2 / 301.7 | 423.4 | 2,752.1 / 3,428.7 |
| `sym_once` | 1 | 24.06 | 39.91 | 169.4 / 278.8 | 141.2 / 319.8 | 432.7 | 2,753.7 / 3,745.3 |
| `torch_pipe` | 1 | 22.86 | 42.75 | 204.3 / 311.6 | 144.6 / 299.2 | 410.9 | 2,937.4 / 3,485.0 |
| `sym_pipe` | 1 | 23.15 | 41.59 | 194.3 / 291.6 | 156.1 / 294.8 | 417.3 | 2,860.8 / 3,877.7 |
| `torch_slab` | 1 | 17.58 | 56.34 | 181.3 / 312.2 | 223.8 / 311.8 | 355.9 | 3,822.8 / 4,180.4 |
| `sym_slab` | 1 | 16.86 | 58.37 | 181.0 / 280.5 | 224.3 / 331.3 | 365.3 | 3,946.6 / 4,173.3 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_bind` | 17 | 9,880.88 | 9,304.88 | 581.55 | 8,941 | 10,158 | 0 |
| `sym_bind` | 17 | 9,880.88 | 9,304.88 | 581.55 | 8,941 | 10,158 | 0 |
| `torch_delta` | 17 | 9,880.88 | 6.61 | 581.55 | 8,941 | 8,992 | 0 |
| `sym_delta` | 17 | 9,880.88 | 6.61 | 581.55 | 8,941 | 8,992 | 0 |
| `torch_full` | 17 | 9,880.88 | 9,304.88 | 581.55 | 8,900 | 10,212 | 0 |
| `sym_full` | 17 | 9,880.88 | 9,304.88 | 581.55 | 8,900 | 10,212 | 0 |
| `torch_once` | 1 | 576.00 | 0.00 | 0.00 | 10,628 | 10,814 | 0 |
| `sym_once` | 1 | 576.00 | 0.00 | 0.00 | 10,628 | 10,814 | 0 |
| `torch_pipe` | 17 | 9,995.62 | 6.61 | 588.30 | 8,966 | 9,570 | 0 |
| `sym_pipe` | 17 | 9,995.62 | 6.61 | 588.30 | 8,966 | 9,570 | 0 |
| `torch_slab` | 17 | 9,995.62 | 6.61 | 588.30 | 8,383 | 8,402 | 0 |
| `sym_slab` | 17 | 9,995.62 | 6.61 | 588.30 | 8,383 | 8,402 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Bind views directly · q1 | 2 / 6 | 0.993 | 0.935 | 1.042 |
| Save changed rows only · q1 | 3 / 6 | 0.974 | 0.898 | 1.131 |
| Full restore and writeback · q1 | 5 / 6 | 1.037 | 0.877 | 1.122 |
| Restore once and keep on GPU · q1 | 4 / 6 | 1.074 | 0.645 | 1.464 |
| Fixed capacity and prefetch · q1 | 2 / 6 | 0.926 | 0.842 | 1.159 |
| Fixed capacity and incremental writes · q1 | 3 / 6 | 1.005 | 0.889 | 1.059 |

### 16K · GPU residency policies

resident16 raw data (`runs/resident16.jsonl`) · 2 requests · batch size 1 · output of 17 tokens per request · 12 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_once` | 1 | 18.72 | 44.70 | 288.4 / 386.6 | 80.2 / 206.8 | 277.1 | 1,791.6 / 2,203.8 |
| `sym_once` | 1 | 16.90 | 50.92 | 289.2 / 386.3 | 86.5 / 217.2 | 297.0 | 1,997.0 / 2,395.8 |
| `torch_reuse` | 1 | 19.15 | 45.03 | 251.5 / 338.4 | 80.2 / 195.2 | 239.9 | 1,761.9 / 2,403.3 |
| `sym_reuse` | 1 | 20.42 | 41.60 | 251.8 / 337.0 | 57.8 / 194.2 | 274.3 | 1,633.8 / 1,968.1 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_once` | 1 | 2,304.00 | 0.00 | 0.00 | 14,651 | 15,052 | 0 |
| `sym_once` | 1 | 2,304.00 | 0.00 | 0.00 | 14,651 | 15,052 | 0 |
| `torch_reuse` | 1 | 2,310.75 | 0.00 | 0.00 | 12,615 | 12,634 | 0 |
| `sym_reuse` | 1 | 2,310.75 | 0.00 | 0.00 | 12,615 | 12,634 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore once and keep on GPU · q1 | 5 / 12 | 0.954 | 0.718 | 1.128 |
| Keep fixed buffer on GPU · q1 | 8 / 12 | 1.116 | 0.779 | 1.414 |

### 8K · native transfers

native8 raw data (`runs/native8.jsonl`) · 2 requests · batch size 1 · output of 9 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_dense` | 1 | 7.20 | 135.57 | 196.9 / 282.5 | 275.6 / 343.4 | 357.4 | 2,474.8 / 2,720.6 |
| `sym_dense` | 1 | 6.98 | 140.35 | 197.8 / 284.2 | 288.3 / 332.0 | 345.9 | 2,536.0 / 2,745.6 |
| `torch_full` | 1 | 7.13 | 137.56 | 192.5 / 280.3 | 277.2 / 342.5 | 353.5 | 2,468.9 / 2,585.0 |
| `sym_full` | 1 | 7.45 | 130.85 | 192.1 / 278.2 | 274.3 / 305.9 | 337.2 | 2,384.9 / 2,592.9 |
| `sym_native` | 1 | 7.06 | 138.43 | 197.0 / 282.6 | 284.9 / 354.2 | 359.0 | 2,526.4 / 2,742.8 |
| `sym_wireevict` | 1 | 7.53 | 129.26 | 189.4 / 275.1 | 266.3 / 308.9 | 353.4 | 2,371.0 / 2,545.0 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_dense` | 9 | 10,407.94 | 9,255.94 | 1,156.99 | 11,208 | 13,666 | 1,296 |
| `sym_dense` | 9 | 10,407.94 | 9,255.94 | 1,156.99 | 11,207 | 13,864 | 1,296 |
| `torch_full` | 9 | 10,407.94 | 9,255.94 | 1,156.99 | 11,207 | 12,706 | 1,296 |
| `sym_full` | 9 | 10,407.94 | 9,255.94 | 1,156.99 | 11,207 | 12,706 | 1,296 |
| `sym_native` | 9 | 10,407.94 | 9,255.94 | 1,156.99 | 10,173 | 12,706 | 1,296 |
| `sym_wireevict` | 9 | 10,407.94 | 9,255.94 | 1,156.99 | 10,050 | 12,706 | 1,296 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Dense restore · q1 | 2 / 6 | 0.966 | 0.913 | 1.057 |
| Full restore and writeback · q1 | 4 / 6 | 1.027 | 0.987 | 1.073 |

### 8K · layerwise offload

groups8 raw data (`runs/groups8.jsonl`) · 2 requests · batch size 1 · output of 9 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 1 | 15.33 | 62.95 | 127.4 / 211.1 | 116.0 / 222.7 | 237.7 | 1,160.6 / 1,327.1 |
| `sym_early` | 1 | 17.60 | 53.73 | 127.2 / 175.5 | 97.2 / 160.3 | 173.8 | 999.5 / 1,146.2 |
| `torch_g1` | 1 | 15.94 | 63.33 | 92.3 / 135.6 | 113.9 / 229.2 | 248.4 | 1,105.5 / 1,395.2 |
| `sym_g1` | 1 | 16.21 | 61.53 | 110.9 / 200.9 | 107.0 / 193.0 | 241.5 | 1,088.2 / 1,209.1 |
| `torch_g12` | 1 | 16.10 | 60.21 | 115.2 / 186.7 | 111.6 / 171.0 | 176.8 | 1,089.6 / 1,183.1 |
| `sym_g12` | 1 | 17.34 | 56.28 | 119.5 / 172.1 | 112.0 / 126.1 | 173.2 | 1,031.0 / 1,130.1 |
| `torch_g3` | 1 | 14.20 | 69.87 | 109.1 / 214.2 | 120.5 / 223.9 | 237.2 | 1,242.6 / 1,399.6 |
| `sym_g3` | 1 | 17.29 | 56.25 | 114.0 / 226.0 | 104.0 / 185.6 | 225.9 | 1,013.7 / 1,323.0 |
| `torch_g36` | 1 | 11.57 | 84.97 | 149.6 / 212.8 | 168.8 / 220.3 | 223.0 | 1,523.1 / 1,669.9 |
| `sym_g36` | 1 | 12.19 | 80.11 | 150.4 / 212.0 | 156.8 / 217.8 | 226.8 | 1,440.4 / 1,709.1 |
| `torch_g6` | 1 | 16.84 | 59.06 | 103.1 / 168.6 | 103.9 / 197.6 | 206.6 | 1,053.3 / 1,359.7 |
| `sym_g6` | 1 | 16.35 | 60.80 | 96.4 / 132.4 | 104.5 / 162.7 | 222.0 | 1,025.6 / 1,137.4 |
| `torch_hf` | 1 | 10.08 | 97.22 | 172.2 / 231.3 | 194.6 / 210.5 | 213.9 | 1,736.9 / 1,793.7 |
| `torch_pipe` | 1 | 15.25 | 60.40 | 168.6 / 245.5 | 106.3 / 209.0 | 236.7 | 1,132.5 / 1,271.0 |
| `sym_pipe` | 1 | 14.94 | 62.77 | 170.0 / 242.8 | 127.3 / 192.7 | 230.6 | 1,176.6 / 1,381.1 |
| `torch_slab` | 1 | 11.51 | 85.19 | 148.5 / 208.1 | 167.3 / 224.6 | 228.8 | 1,513.5 / 1,706.6 |
| `sym_slab` | 1 | 12.22 | 79.77 | 149.1 / 209.1 | 155.9 / 215.6 | 230.4 | 1,450.8 / 1,582.4 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 9 | 10,458.56 | 5.48 | 1,162.62 | 10,181 | 11,356 | 0 |
| `sym_early` | 9 | 10,458.56 | 5.48 | 1,162.62 | 10,181 | 11,356 | 0 |
| `torch_g1` | 9 | 10,458.56 | 5.48 | 1,162.62 | 7,934 | 7,950 | 0 |
| `sym_g1` | 9 | 10,458.56 | 5.48 | 1,162.62 | 7,934 | 7,950 | 0 |
| `torch_g12` | 9 | 10,458.56 | 5.48 | 1,162.62 | 8,641 | 8,654 | 0 |
| `sym_g12` | 9 | 10,458.56 | 5.48 | 1,162.62 | 8,641 | 8,654 | 0 |
| `torch_g3` | 9 | 10,458.56 | 5.48 | 1,162.62 | 8,062 | 8,078 | 0 |
| `sym_g3` | 9 | 10,458.56 | 5.48 | 1,162.62 | 8,062 | 8,078 | 0 |
| `torch_g36` | 9 | 10,458.56 | 5.48 | 1,162.62 | 9,027 | 9,040 | 0 |
| `sym_g36` | 9 | 10,458.56 | 5.48 | 1,162.62 | 9,027 | 9,040 | 0 |
| `torch_g6` | 9 | 10,458.56 | 5.48 | 1,162.62 | 8,255 | 8,270 | 0 |
| `sym_g6` | 9 | 10,458.56 | 5.48 | 1,162.62 | 8,255 | 8,270 | 0 |
| `torch_hf` | 9 | 10,440.09 | 10,413.56 | 1,157.00 | 7,961 | 8,462 | 0 |
| `torch_pipe` | 9 | 10,458.56 | 5.48 | 1,162.62 | 10,181 | 11,356 | 0 |
| `sym_pipe` | 9 | 10,458.56 | 5.48 | 1,162.62 | 10,181 | 11,356 | 0 |
| `torch_slab` | 9 | 10,458.56 | 5.48 | 1,162.62 | 9,023 | 9,040 | 0 |
| `sym_slab` | 9 | 10,458.56 | 5.48 | 1,162.62 | 9,023 | 9,040 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q1 | 6 / 6 | 1.121 | 1.011 | 1.314 |
| 1 layer per group · q1 | 3 / 6 | 1.008 | 0.862 | 1.432 |
| 12 layers per group · q1 | 5 / 6 | 1.057 | 0.977 | 1.150 |
| 3 layers per group · q1 | 4 / 6 | 1.156 | 0.727 | 1.513 |
| 36 layers per group · q1 | 5 / 6 | 1.066 | 0.966 | 1.086 |
| 6 layers per group · q1 | 2 / 6 | 0.970 | 0.944 | 1.349 |
| Fixed capacity and prefetch · q1 | 2 / 6 | 0.899 | 0.815 | 1.135 |
| Fixed capacity and incremental writes · q1 | 4 / 6 | 1.041 | 0.859 | 1.249 |

### 16K · 4 requests · batch size 2

batch16 raw data (`runs/batch16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_slab` | 1 | 8.89 | 110.21 | 437.2 / 614.6 | 435.6 / 483.5 | 533.1 | 7,495.7 / 7,774.3 |
| `sym_slab` | 1 | 8.71 | 112.74 | 429.5 / 596.1 | 449.2 / 495.8 | 536.0 | 7,661.9 / 7,992.6 |
| `torch_slab-q4` | 4 | 20.31 | 43.25 | 429.1 / 585.9 | 40.3 / 625.3 | 757.6 | 3,285.1 / 3,752.5 |
| `sym_slab-q4` | 4 | 19.00 | 46.70 | 436.0 / 615.1 | 55.2 / 631.4 | 778.2 | 3,302.0 / 3,723.9 |
| `torch_slab-q8` | 8 | 23.88 | 35.20 | 436.5 / 613.9 | 33.7 / 750.5 | 1,043.1 | 2,518.9 / 3,190.7 |
| `sym_slab-q8` | 8 | 25.70 | 32.41 | 436.4 / 614.2 | 33.3 / 722.3 | 988.0 | 2,441.2 / 3,069.1 |
| `torch_slab-q16` | 16 | 30.25 | 26.06 | 430.0 / 591.2 | 32.2 / 516.7 | 1,375.0 | 1,955.5 / 2,710.9 |
| `sym_slab-q16` | 16 | 26.03 | 31.76 | 436.2 / 610.7 | 33.0 / 517.6 | 1,692.8 | 2,111.4 / 2,965.7 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,874 | 12,890 | 0 |
| `sym_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,874 | 12,890 | 0 |
| `torch_slab-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,874 | 12,890 | 0 |
| `sym_slab-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,874 | 12,890 | 0 |
| `torch_slab-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,874 | 12,890 | 0 |
| `sym_slab-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,874 | 12,890 | 0 |
| `torch_slab-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,874 | 12,890 | 0 |
| `sym_slab-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,874 | 12,890 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Fixed capacity and incremental writes · q1 | 1 / 6 | 0.984 | 0.948 | 1.007 |
| Fixed capacity and incremental writes · q4 | 1 / 6 | 0.947 | 0.895 | 1.069 |
| Fixed capacity and incremental writes · q8 | 4 / 6 | 1.037 | 0.961 | 1.199 |
| Fixed capacity and incremental writes · q16 | 1 / 6 | 0.910 | 0.798 | 1.028 |

### 16K · 1 request

single16 raw data (`runs/single16.jsonl`) · 1 request · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_full` | 1 | 3.10 | 324.59 | 188.3 / 193.6 | 250.3 / 684.4 | 885.7 | 5,485.1 / 5,612.7 |
| `sym_full` | 1 | 3.11 | 323.36 | 191.1 / 195.8 | 248.4 / 680.6 | 853.8 | 5,467.3 / 5,743.4 |
| `torch_g3` | 1 | 10.58 | 94.28 | 98.0 / 105.7 | 94.2 / 95.3 | 97.3 | 1,606.8 / 1,622.0 |
| `sym_g3` | 1 | 10.61 | 94.05 | 97.7 / 99.4 | 94.0 / 94.9 | 95.5 | 1,602.8 / 1,614.8 |
| `torch_hf` | 1 | 5.35 | 186.32 | 194.4 / 199.3 | 186.5 / 199.5 | 199.8 | 3,175.2 / 3,317.3 |
| `torch_once` | 1 | 20.50 | 40.05 | 189.4 / 190.9 | 33.6 / 103.8 | 105.8 | 830.1 / 1,159.9 |
| `sym_once` | 1 | 17.66 | 48.21 | 189.9 / 196.8 | 34.1 / 108.3 | 176.0 | 963.8 / 1,343.1 |
| `torch_slab` | 1 | 7.87 | 124.56 | 166.4 / 178.4 | 118.5 / 157.5 | 166.1 | 2,159.5 / 2,430.5 |
| `sym_slab` | 1 | 7.87 | 124.71 | 165.1 / 167.9 | 117.9 / 152.9 | 154.6 | 2,160.1 / 2,242.4 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `sym_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `torch_g3` | 17 | 39,371.62 | 6.61 | 2,316.30 | 8,384 | 8,398 | 0 |
| `sym_g3` | 17 | 39,371.62 | 6.61 | 2,316.30 | 8,384 | 8,398 | 0 |
| `torch_hf` | 17 | 39,321.06 | 39,263.62 | 2,309.56 | 8,122 | 8,606 | 0 |
| `torch_once` | 1 | 2,304.00 | 0.00 | 0.00 | 12,343 | 12,748 | 0 |
| `sym_once` | 1 | 2,304.00 | 0.00 | 0.00 | 12,343 | 12,748 | 0 |
| `torch_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,304 | 10,322 | 0 |
| `sym_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,304 | 10,322 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Full restore and writeback · q1 | 4 / 6 | 1.008 | 0.912 | 1.043 |
| 3 layers per group · q1 | 3 / 6 | 1.005 | 0.992 | 1.029 |
| Restore once and keep on GPU · q1 | 1 / 6 | 0.809 | 0.762 | 1.374 |
| Fixed capacity and incremental writes · q1 | 3 / 6 | 0.997 | 0.943 | 1.133 |

### 8K · paired prefetch check

pair8 raw data (`runs/pair8.jsonl`) · 2 requests · batch size 1 · output of 9 tokens per request · 20 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 1 | 16.35 | 58.96 | 128.6 / 182.5 | 114.6 / 199.9 | 224.1 | 1,075.6 / 1,306.0 |
| `sym_early` | 1 | 16.34 | 59.13 | 129.1 / 204.9 | 111.7 / 203.2 | 231.7 | 1,088.1 / 1,342.1 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 9 | 10,458.56 | 5.48 | 1,162.62 | 10,181 | 11,356 | 0 |
| `sym_early` | 9 | 10,458.56 | 5.48 | 1,162.62 | 10,181 | 11,356 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q1 | 10 / 20 | 0.992 | 0.750 | 1.330 |

### 16K · 4 requests · over GPU capacity

capacity16 raw data (`runs/capacity16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 1 | 10.52 | 94.02 | 315.0 / 446.5 | 373.3 / 440.6 | 501.2 | 6,334.9 / 6,631.7 |
| `sym_early` | 1 | 10.55 | 93.78 | 312.3 / 445.8 | 372.5 / 445.4 | 481.1 | 6,344.5 / 6,549.9 |
| `torch_full` | 1 | 3.16 | 316.72 | 645.2 / 1,110.9 | 1,029.6 / 1,903.9 | 2,068.1 | 21,040.8 / 21,584.5 |
| `sym_full` | 1 | 3.19 | 313.48 | 645.8 / 1,133.3 | 1,033.7 / 1,912.9 | 2,021.3 | 20,962.1 / 21,638.1 |
| `torch_g3` | 1 | 10.36 | 96.40 | 247.0 / 399.5 | 384.4 / 407.2 | 407.7 | 6,420.6 / 6,615.0 |
| `sym_g3` | 1 | 10.41 | 95.76 | 253.4 / 402.1 | 382.4 / 407.3 | 417.0 | 6,402.7 / 6,553.6 |
| `torch_g3h18` | 1 | 14.26 | 66.62 | 318.4 / 514.5 | 253.4 / 388.6 | 449.9 | 4,621.9 / 4,952.7 |
| `sym_g3h18` | 1 | 14.48 | 65.50 | 327.0 / 517.0 | 260.3 / 388.1 | 460.3 | 4,630.3 / 5,232.0 |
| `torch_g3h21` | 1 | 15.02 | 62.48 | 333.8 / 540.5 | 244.2 / 364.9 | 480.1 | 4,450.6 / 4,727.6 |
| `sym_g3h21` | 1 | 15.31 | 60.91 | 337.9 / 542.7 | 247.3 / 394.5 | 492.9 | 4,326.8 / 5,155.4 |
| `torch_slab` | 1 | 7.74 | 126.86 | 419.9 / 669.7 | 507.2 / 586.5 | 648.6 | 8,615.2 / 9,201.5 |
| `sym_slab` | 1 | 7.76 | 126.55 | 414.6 / 671.6 | 500.2 / 586.8 | 623.3 | 8,562.5 / 8,833.1 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,616 | 14,946 | 0 |
| `sym_early` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,616 | 14,946 | 0 |
| `torch_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `sym_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `torch_g3` | 17 | 39,371.62 | 6.61 | 2,316.30 | 8,384 | 8,398 | 0 |
| `sym_g3` | 17 | 39,371.62 | 6.61 | 2,316.30 | 8,384 | 8,398 | 0 |
| `torch_g3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,006 | 13,022 | 0 |
| `sym_g3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,006 | 13,022 | 0 |
| `torch_g3h21` | 17 | 17,752.78 | 2.75 | 965.13 | 13,773 | 13,790 | 0 |
| `sym_g3h21` | 17 | 17,752.78 | 2.75 | 965.13 | 13,773 | 13,790 | 0 |
| `torch_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,305 | 10,322 | 0 |
| `sym_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 10,305 | 10,322 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q1 | 4 / 6 | 1.007 | 0.988 | 1.022 |
| Full restore and writeback · q1 | 3 / 6 | 1.000 | 0.998 | 1.021 |
| 3 layers per group · q1 | 3 / 6 | 1.005 | 0.989 | 1.020 |
| Keep first 18 layers, 3 layers per group · q1 | 1 / 6 | 0.977 | 0.937 | 1.038 |
| Keep first 21 layers, 3 layers per group · q1 | 3 / 6 | 0.976 | 0.854 | 1.127 |
| Fixed capacity and incremental writes · q1 | 3 / 6 | 0.999 | 0.979 | 1.140 |

### 8K · switching interval

sched8 raw data (`runs/sched8.jsonl`) · 4 requests · batch size 1 · output of 33 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 1 | 16.20 | 61.37 | 198.6 / 337.1 | 235.1 / 380.7 | 463.4 | 8,067.7 / 8,721.5 |
| `sym_early` | 1 | 15.72 | 63.46 | 190.1 / 280.5 | 237.3 / 379.2 | 446.9 | 8,295.7 / 9,024.6 |
| `torch_early-q2` | 2 | 19.84 | 49.90 | 193.9 / 319.5 | 159.2 / 576.6 | 718.9 | 6,481.1 / 8,503.9 |
| `sym_early-q2` | 2 | 19.33 | 50.99 | 214.0 / 338.1 | 160.6 / 494.2 | 696.8 | 6,661.4 / 7,190.1 |
| `torch_early-q4` | 4 | 23.08 | 42.60 | 204.8 / 307.3 | 36.0 / 662.5 | 872.4 | 5,257.1 / 6,596.0 |
| `sym_early-q4` | 4 | 23.05 | 42.13 | 212.2 / 306.4 | 37.7 / 651.7 | 996.6 | 5,519.5 / 6,391.9 |
| `torch_early-q8` | 8 | 19.16 | 51.73 | 191.7 / 279.3 | 33.6 / 1,187.8 | 1,955.6 | 6,093.7 / 7,592.0 |
| `sym_early-q8` | 8 | 21.26 | 45.97 | 215.6 / 377.0 | 32.4 / 1,186.2 | 1,829.9 | 5,601.7 / 8,305.8 |
| `torch_early-q16` | 16 | 20.55 | 47.96 | 199.1 / 344.8 | 29.4 / 1,031.2 | 3,160.1 | 5,195.5 / 7,002.1 |
| `sym_early-q16` | 16 | 21.37 | 46.13 | 214.7 / 324.9 | 28.5 / 1,040.3 | 3,104.6 | 4,972.1 / 7,240.2 |
| `torch_early-q32` | 32 | 19.15 | 51.47 | 209.0 / 324.4 | 28.6 / 111.6 | 5,299.2 | 3,631.7 / 7,127.7 |
| `sym_early-q32` | 32 | 26.13 | 36.93 | 206.0 / 329.3 | 27.8 / 96.1 | 3,985.6 | 3,293.5 / 5,537.3 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 33 | 38,526.75 | 8.86 | 1,167.68 | 10,189 | 11,368 | 0 |
| `sym_early` | 33 | 38,526.75 | 8.86 | 1,167.68 | 10,189 | 11,368 | 0 |
| `torch_early-q2` | 17 | 19,842.75 | 8.72 | 583.80 | 10,189 | 11,368 | 0 |
| `sym_early-q2` | 17 | 19,842.75 | 8.72 | 583.80 | 10,189 | 11,368 | 0 |
| `torch_early-q4` | 9 | 10,500.75 | 8.44 | 291.87 | 10,189 | 11,368 | 0 |
| `sym_early-q4` | 9 | 10,500.75 | 8.44 | 291.87 | 10,189 | 11,368 | 0 |
| `torch_early-q8` | 5 | 5,829.75 | 7.88 | 145.90 | 10,189 | 11,368 | 0 |
| `sym_early-q8` | 5 | 5,829.75 | 7.88 | 145.90 | 10,189 | 11,368 | 0 |
| `torch_early-q16` | 3 | 3,494.25 | 6.75 | 72.91 | 10,189 | 11,368 | 0 |
| `sym_early-q16` | 3 | 3,494.25 | 6.75 | 72.91 | 10,189 | 11,368 | 0 |
| `torch_early-q32` | 2 | 2,326.50 | 4.50 | 36.42 | 10,189 | 11,368 | 0 |
| `sym_early-q32` | 2 | 2,326.50 | 4.50 | 36.42 | 10,189 | 11,368 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q1 | 3 / 6 | 0.993 | 0.849 | 1.192 |
| Send input first, then prefetch · q2 | 4 / 6 | 1.141 | 0.885 | 1.295 |
| Send input first, then prefetch · q4 | 3 / 6 | 0.984 | 0.890 | 1.165 |
| Send input first, then prefetch · q8 | 4 / 6 | 1.116 | 0.553 | 1.313 |
| Send input first, then prefetch · q16 | 4 / 6 | 1.051 | 0.890 | 1.173 |
| Send input first, then prefetch · q32 | 5 / 6 | 1.251 | 0.958 | 1.412 |

### 32K · 2 requests · layerwise restore

long32 raw data (`runs/long32.jsonl`) · 2 requests · batch size 1 · output of 9 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_g3` | 1 | 5.26 | 189.05 | 295.2 / 396.4 | 378.1 / 385.7 | 388.9 | 3,324.2 / 3,425.6 |
| `sym_g3` | 1 | 5.26 | 189.29 | 299.7 / 413.0 | 378.4 / 388.6 | 405.1 | 3,346.3 / 3,466.3 |
| `torch_g3h18` | 1 | 8.60 | 100.45 | 370.7 / 512.3 | 201.3 / 340.1 | 357.4 | 2,077.9 / 2,272.4 |
| `sym_g3h18` | 1 | 8.45 | 103.00 | 359.9 / 487.5 | 204.4 / 339.6 | 372.8 | 2,090.5 / 2,264.7 |
| `torch_g3h21` | 1 | 8.67 | 98.13 | 380.1 / 515.7 | 198.3 / 345.7 | 351.7 | 2,031.6 / 2,141.5 |
| `sym_g3h21` | 1 | 9.07 | 92.29 | 380.4 / 509.3 | 184.8 / 334.8 | 373.3 | 1,933.1 / 2,199.9 |
| `torch_r2h24` | 1 | 11.91 | 68.77 | 295.3 / 416.5 | 131.1 / 267.3 | 306.8 | 1,480.2 / 1,619.2 |
| `sym_r2h24` | 1 | 11.76 | 69.95 | 305.9 / 415.2 | 131.7 / 266.1 | 302.2 | 1,498.9 / 1,798.0 |
| `torch_r3h21` | 1 | 10.25 | 84.80 | 297.0 / 415.1 | 162.7 / 277.6 | 293.4 | 1,695.8 / 1,823.9 |
| `sym_r3h21` | 1 | 10.32 | 83.64 | 300.1 / 415.9 | 162.9 / 279.1 | 304.5 | 1,721.6 / 1,865.0 |
| `torch_serial` | 1 | 3.86 | 248.26 | 520.4 / 708.4 | 496.0 / 591.1 | 608.3 | 4,547.2 / 4,699.6 |
| `torch_slab` | 1 | 4.29 | 222.74 | 471.6 / 631.4 | 440.4 / 531.3 | 539.2 | 4,090.2 / 4,270.5 |
| `sym_slab` | 1 | 4.30 | 222.19 | 470.7 / 630.3 | 438.8 / 536.2 | 553.1 | 4,082.9 / 4,276.0 |
| `torch_slab-q4` | 4 | 8.44 | 94.20 | 471.0 / 635.0 | 69.7 / 693.1 | 771.0 | 2,040.9 / 2,618.3 |
| `sym_slab-q4` | 4 | 8.35 | 94.36 | 478.8 / 663.0 | 61.3 / 622.0 | 762.1 | 1,906.3 / 2,328.4 |
| `torch_slab-q8` | 8 | 9.65 | 77.75 | 466.2 / 633.2 | 56.6 / 736.4 | 1,022.5 | 1,498.1 / 2,076.3 |
| `sym_slab-q8` | 8 | 10.24 | 71.00 | 466.9 / 633.3 | 63.0 / 714.5 | 913.7 | 1,433.1 / 2,200.8 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_g3` | 9 | 41,562.56 | 5.48 | 4,618.62 | 9,024 | 9,530 | 0 |
| `sym_g3` | 9 | 41,562.56 | 5.48 | 4,618.62 | 9,024 | 9,530 | 0 |
| `torch_g3h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 13,636 | 14,146 | 0 |
| `sym_g3h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 13,636 | 14,146 | 0 |
| `torch_g3h21` | 9 | 20,009.02 | 2.29 | 1,924.42 | 14,406 | 14,914 | 0 |
| `sym_g3h21` | 9 | 20,009.02 | 2.29 | 1,924.42 | 14,406 | 14,914 | 0 |
| `torch_r2h24` | 9 | 16,929.94 | 1.83 | 1,539.54 | 14,660 | 15,466 | 0 |
| `sym_r2h24` | 9 | 16,929.94 | 1.83 | 1,539.54 | 14,660 | 15,466 | 0 |
| `torch_r3h21` | 9 | 20,009.02 | 2.29 | 1,924.42 | 14,020 | 14,934 | 0 |
| `sym_r3h21` | 9 | 20,009.02 | 2.29 | 1,924.42 | 14,020 | 14,934 | 0 |
| `torch_serial` | 9 | 41,511.94 | 5.48 | 4,612.99 | 8,384 | 8,758 | 0 |
| `torch_slab` | 9 | 41,562.56 | 5.48 | 4,618.62 | 12,865 | 13,372 | 0 |
| `sym_slab` | 9 | 41,562.56 | 5.48 | 4,618.62 | 12,865 | 13,372 | 0 |
| `torch_slab-q4` | 3 | 13,850.44 | 5.06 | 1,154.60 | 12,865 | 13,372 | 0 |
| `sym_slab-q4` | 3 | 13,850.44 | 5.06 | 1,154.60 | 12,865 | 13,372 | 0 |
| `torch_slab-q8` | 2 | 9,231.75 | 4.50 | 577.27 | 12,865 | 13,372 | 0 |
| `sym_slab-q8` | 2 | 9,231.75 | 4.50 | 577.27 | 12,865 | 13,372 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| 3 layers per group · q1 | 1 / 6 | 0.999 | 0.985 | 1.000 |
| Keep first 18 layers, 3 layers per group · q1 | 3 / 6 | 0.985 | 0.917 | 1.082 |
| Keep first 21 layers, 3 layers per group · q1 | 4 / 6 | 1.038 | 0.947 | 1.150 |
| Distribute 24 layers, 2 layers per group · q1 | 2 / 6 | 0.950 | 0.812 | 1.120 |
| Distribute 21 layers, 3 layers per group · q1 | 3 / 6 | 0.997 | 0.905 | 1.074 |
| Fixed capacity and incremental writes · q1 | 3 / 6 | 1.001 | 0.971 | 1.033 |
| Fixed capacity and incremental writes · q4 | 4 / 6 | 1.031 | 0.974 | 1.124 |
| Fixed capacity and incremental writes · q8 | 2 / 6 | 0.989 | 0.853 | 1.204 |

### 64K · 1 request · layerwise restore

long64 raw data (`runs/long64.jsonl`) · 1 request · batch size 1 · output of 9 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_g1` | 1 | 2.67 | 373.05 | 386.3 / 401.0 | 372.6 / 377.6 | 380.2 | 3,372.9 / 3,392.4 |
| `sym_g1` | 1 | 2.67 | 373.15 | 385.9 / 415.8 | 372.6 / 377.8 | 380.2 | 3,372.3 / 3,420.4 |
| `torch_g2h20` | 1 | 4.75 | 174.10 | 500.3 / 511.5 | 169.3 / 186.4 | 188.5 | 1,894.7 / 1,911.1 |
| `sym_g2h20` | 1 | 4.87 | 168.42 | 499.6 / 512.0 | 168.2 / 173.1 | 185.7 | 1,848.3 / 1,879.8 |
| `torch_g3` | 1 | 2.65 | 374.71 | 392.2 / 400.5 | 374.7 / 377.2 | 379.9 | 3,389.8 / 3,411.2 |
| `sym_g3` | 1 | 2.65 | 374.82 | 392.2 / 397.8 | 374.8 / 380.7 | 381.2 | 3,390.9 / 3,436.0 |
| `torch_g3h18` | 1 | 4.50 | 189.69 | 479.7 / 502.6 | 189.6 / 190.2 | 194.1 | 1,997.9 / 2,020.3 |
| `sym_g3h18` | 1 | 4.50 | 189.85 | 480.4 / 483.9 | 189.8 / 192.7 | 193.4 | 1,999.1 / 2,026.5 |
| `torch_r1h24` | 1 | 6.36 | 125.87 | 407.4 / 414.7 | 125.8 / 126.7 | 127.1 | 1,415.3 / 1,421.5 |
| `sym_r1h24` | 1 | 6.40 | 125.99 | 397.7 / 408.0 | 126.0 / 127.8 | 127.9 | 1,405.6 / 1,420.4 |
| `torch_r2h20` | 1 | 5.20 | 168.13 | 385.4 / 412.5 | 168.1 / 168.7 | 169.2 | 1,730.4 / 1,757.7 |
| `sym_r2h20` | 1 | 5.20 | 168.18 | 385.5 / 390.6 | 168.2 / 168.6 | 169.0 | 1,731.3 / 1,735.9 |
| `torch_r2h22` | 1 | 5.73 | 147.45 | 391.1 / 400.8 | 147.5 / 149.8 | 150.0 | 1,570.2 / 1,599.1 |
| `sym_r2h22` | 1 | 5.70 | 147.80 | 394.6 / 403.0 | 147.6 / 149.9 | 150.4 | 1,578.9 / 1,594.7 |
| `torch_serial` | 1 | 2.03 | 468.77 | 678.9 / 680.6 | 468.8 / 471.1 | 472.0 | 4,429.9 / 4,442.3 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_g1` | 9 | 83,034.56 | 5.48 | 9,226.62 | 9,283 | 9,312 | 0 |
| `sym_g1` | 9 | 83,034.56 | 5.48 | 9,226.62 | 9,283 | 9,312 | 0 |
| `torch_g2h20` | 9 | 42,027.38 | 2.44 | 4,100.72 | 14,917 | 14,928 | 0 |
| `sym_g2h20` | 9 | 42,027.38 | 2.44 | 4,100.72 | 14,917 | 14,928 | 0 |
| `torch_g3` | 9 | 83,034.56 | 5.48 | 9,226.62 | 10,307 | 10,336 | 0 |
| `sym_g3` | 9 | 83,034.56 | 5.48 | 9,226.62 | 10,307 | 10,336 | 0 |
| `torch_g3h18` | 9 | 46,128.09 | 2.74 | 4,613.31 | 14,916 | 14,928 | 0 |
| `sym_g3h18` | 9 | 46,128.09 | 2.74 | 4,613.31 | 14,916 | 14,928 | 0 |
| `torch_r1h24` | 9 | 33,825.94 | 1.83 | 3,075.54 | 15,171 | 15,484 | 0 |
| `sym_r1h24` | 9 | 33,825.94 | 1.83 | 3,075.54 | 15,171 | 15,484 | 0 |
| `torch_r2h20` | 9 | 42,027.38 | 2.44 | 4,100.72 | 14,403 | 14,944 | 0 |
| `sym_r2h20` | 9 | 42,027.38 | 2.44 | 4,100.72 | 14,403 | 14,944 | 0 |
| `torch_r2h22` | 9 | 37,926.66 | 2.13 | 3,588.13 | 14,916 | 15,458 | 0 |
| `sym_r2h22` | 9 | 37,926.66 | 2.13 | 3,588.13 | 14,916 | 15,458 | 0 |
| `torch_serial` | 9 | 82,983.94 | 5.48 | 9,220.99 | 9,027 | 9,292 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| 1 layer per group · q1 | 3 / 6 | 0.998 | 0.992 | 1.003 |
| Keep first 20 layers, 2 layers per group · q1 | 6 / 6 | 1.020 | 1.012 | 1.037 |
| 3 layers per group · q1 | 2 / 6 | 1.000 | 0.987 | 1.004 |
| Keep first 18 layers, 3 layers per group · q1 | 2 / 6 | 0.999 | 0.986 | 1.009 |
| Distribute 24 layers, 1 layer per group · q1 | 4 / 6 | 1.001 | 0.989 | 1.012 |
| Distribute 20 layers, 2 layers per group · q1 | 2 / 6 | 0.999 | 0.999 | 1.013 |
| Distribute 22 layers, 2 layers per group · q1 | 1 / 6 | 0.999 | 0.993 | 1.003 |

### 16K · 4 requests · resident layer placement

retain16 raw data (`runs/retain16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_g3h18` | 1 | 13.69 | 69.49 | 325.3 / 521.1 | 281.2 / 411.6 | 488.2 | 4,875.5 / 5,769.6 |
| `sym_g3h18` | 1 | 13.63 | 70.20 | 325.1 / 521.5 | 278.8 / 421.6 | 469.4 | 4,856.5 / 5,770.9 |
| `torch_p3h18` | 1 | 14.13 | 68.93 | 251.3 / 402.8 | 275.7 / 380.4 | 426.3 | 4,746.3 / 5,109.0 |
| `sym_p3h18` | 1 | 14.23 | 68.37 | 252.1 / 403.3 | 277.0 / 379.8 | 443.3 | 4,689.6 / 5,431.3 |
| `torch_r2h20` | 1 | 16.87 | 56.79 | 245.8 / 394.7 | 228.2 / 342.7 | 387.9 | 3,963.5 / 4,771.1 |
| `sym_r2h20` | 1 | 16.80 | 57.07 | 245.7 / 394.7 | 231.4 / 371.2 | 447.4 | 3,975.6 / 4,693.5 |
| `torch_r2h24` | 1 | 18.73 | 50.58 | 246.2 / 394.4 | 182.9 / 336.5 | 411.0 | 3,535.0 / 4,167.1 |
| `sym_r2h24` | 1 | 18.10 | 52.69 | 246.7 / 395.1 | 191.7 / 378.5 | 439.5 | 3,681.8 / 4,440.5 |
| `torch_r3h18` | 1 | 15.70 | 61.36 | 250.2 / 402.4 | 234.3 / 379.9 | 440.2 | 4,263.5 / 4,873.0 |
| `sym_r3h18` | 1 | 15.19 | 63.65 | 249.5 / 401.9 | 240.9 / 376.2 | 447.2 | 4,400.6 / 4,860.1 |
| `torch_r3h21` | 1 | 15.32 | 63.11 | 251.3 / 402.6 | 235.4 / 391.7 | 435.9 | 4,315.3 / 4,823.7 |
| `sym_r3h21` | 1 | 15.09 | 64.12 | 251.6 / 402.8 | 233.5 / 396.7 | 437.0 | 4,434.8 / 4,660.6 |
| `torch_r3h24` | 1 | 17.92 | 52.99 | 252.2 / 402.5 | 201.1 / 390.3 | 441.8 | 3,732.8 / 4,154.1 |
| `sym_r3h24` | 1 | 19.13 | 49.28 | 252.4 / 407.5 | 195.1 / 363.0 | 434.7 | 3,448.2 / 4,543.0 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_g3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,006 | 13,022 | 0 |
| `sym_g3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,006 | 13,022 | 0 |
| `torch_p3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,003 | 13,054 | 0 |
| `sym_p3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,003 | 13,054 | 0 |
| `torch_r2h20` | 17 | 18,782.25 | 2.94 | 1,029.47 | 13,260 | 13,470 | 0 |
| `sym_r2h20` | 17 | 18,782.25 | 2.94 | 1,029.47 | 13,260 | 13,470 | 0 |
| `torch_r2h24` | 17 | 14,664.38 | 2.20 | 772.10 | 14,286 | 14,510 | 0 |
| `sym_r2h24` | 17 | 14,664.38 | 2.20 | 772.10 | 14,286 | 14,510 | 0 |
| `torch_r3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 12,811 | 13,054 | 0 |
| `sym_r3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 12,811 | 13,054 | 0 |
| `torch_r3h21` | 17 | 17,752.78 | 2.75 | 965.13 | 13,580 | 13,830 | 0 |
| `sym_r3h21` | 17 | 17,752.78 | 2.75 | 965.13 | 13,580 | 13,830 | 0 |
| `torch_r3h24` | 17 | 14,664.38 | 2.20 | 772.10 | 14,350 | 14,606 | 0 |
| `sym_r3h24` | 17 | 14,664.38 | 2.20 | 772.10 | 14,350 | 14,606 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Keep first 18 layers, 3 layers per group · q1 | 3 / 6 | 0.985 | 0.843 | 1.253 |
| Keep first, serial 18 layers, 3 layers per group · q1 | 5 / 6 | 1.018 | 0.811 | 1.086 |
| Distribute 20 layers, 2 layers per group · q1 | 3 / 6 | 0.993 | 0.856 | 1.103 |
| Distribute 24 layers, 2 layers per group · q1 | 3 / 6 | 0.967 | 0.713 | 1.322 |
| Distribute 18 layers, 3 layers per group · q1 | 2 / 6 | 0.958 | 0.880 | 1.270 |
| Distribute 21 layers, 3 layers per group · q1 | 3 / 6 | 0.986 | 0.746 | 1.268 |
| Distribute 24 layers, 3 layers per group · q1 | 4 / 6 | 1.041 | 0.924 | 1.187 |

### 16K · shared documents and different questions

shared16 raw data (`runs/shared16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_private` | 1 | 8.03 | 122.38 | 477.1 / 639.4 | 489.5 / 492.5 | 566.3 | 8,345.7 / 8,479.0 |
| `sym_private` | 1 | 8.03 | 122.41 | 474.9 / 636.9 | 489.5 / 492.9 | 565.6 | 8,327.3 / 8,482.7 |
| `torch_shared` | 1 | 12.80 | 75.99 | 337.3 / 452.0 | 303.7 / 308.9 | 380.0 | 5,240.0 / 5,343.0 |
| `sym_shared` | 1 | 12.78 | 76.13 | 337.5 / 454.8 | 304.5 / 310.0 | 383.2 | 5,256.3 / 5,355.8 |
| `torch_slab` | 1 | 8.67 | 113.36 | 438.4 / 586.2 | 447.5 / 502.4 | 544.6 | 7,764.5 / 7,994.4 |
| `sym_slab` | 1 | 8.72 | 112.71 | 439.2 / 587.1 | 444.5 / 498.5 | 540.0 | 7,683.6 / 7,956.8 |
| `torch_tied` | 1 | 26.29 | 33.38 | 336.9 / 451.2 | 122.5 / 171.6 | 306.3 | 2,542.8 / 2,721.3 |
| `sym_tied` | 1 | 25.87 | 34.06 | 339.0 / 460.3 | 133.6 / 173.0 | 328.8 | 2,599.6 / 2,784.8 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_private` | 17 | 39,256.88 | 6.61 | 2,309.55 | 13,002 | 13,022 | 0 |
| `sym_private` | 17 | 39,256.88 | 6.61 | 2,309.55 | 13,002 | 13,022 | 0 |
| `torch_shared` | 17 | 19,672.88 | 6.61 | 1,157.55 | 10,698 | 10,718 | 0 |
| `sym_shared` | 17 | 19,672.88 | 6.61 | 1,157.55 | 10,698 | 10,718 | 0 |
| `torch_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,874 | 12,890 | 0 |
| `sym_slab` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,874 | 12,890 | 0 |
| `torch_tied` | 1 | 1,152.00 | 0.00 | 0.00 | 13,016 | 13,280 | 0 |
| `sym_tied` | 1 | 1,152.00 | 0.00 | 0.00 | 13,016 | 13,280 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore separate prefixes · q1 | 1 / 6 | 0.999 | 0.999 | 1.007 |
| Restore one shared prefix · q1 | 2 / 6 | 0.998 | 0.993 | 1.002 |
| Fixed capacity and incremental writes · q1 | 3 / 6 | 1.004 | 0.979 | 1.041 |
| Keep shared prefix on GPU · q1 | 2 / 6 | 0.982 | 0.921 | 1.020 |

### 8K · shared documents and different questions

shared8 raw data (`runs/shared8.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_private` | 1 | 14.15 | 69.63 | 260.6 / 351.4 | 271.4 / 311.1 | 329.7 | 4,734.0 / 4,853.9 |
| `sym_private` | 1 | 14.25 | 69.12 | 260.1 / 349.4 | 271.7 / 313.8 | 321.1 | 4,723.8 / 5,025.3 |
| `torch_reuse` | 1 | 34.98 | 25.36 | 241.0 / 322.5 | 92.0 / 211.9 | 270.2 | 1,930.0 / 2,379.9 |
| `sym_reuse` | 1 | 37.61 | 23.26 | 242.1 / 325.5 | 75.3 / 216.6 | 272.0 | 1,798.2 / 2,132.0 |
| `torch_shared` | 1 | 21.89 | 44.62 | 187.8 / 252.8 | 173.5 / 218.6 | 236.0 | 3,076.8 / 3,300.6 |
| `sym_shared` | 1 | 21.38 | 45.77 | 188.6 / 252.5 | 174.4 / 221.0 | 238.9 | 3,138.3 / 3,278.6 |
| `torch_slab` | 1 | 15.12 | 65.26 | 239.2 / 325.1 | 254.5 / 316.0 | 321.8 | 4,477.9 / 4,663.3 |
| `sym_slab` | 1 | 15.06 | 65.52 | 243.8 / 333.8 | 256.3 / 309.0 | 321.0 | 4,449.2 / 4,787.2 |
| `torch_tied` | 1 | 33.16 | 28.12 | 188.9 / 252.5 | 92.2 / 194.4 | 228.1 | 2,016.0 / 2,224.2 |
| `sym_tied` | 1 | 33.76 | 27.56 | 188.0 / 252.3 | 100.7 / 219.0 | 243.7 | 1,994.8 / 2,703.5 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_private` | 17 | 19,672.88 | 6.61 | 1,157.55 | 10,377 | 10,398 | 0 |
| `sym_private` | 17 | 19,672.88 | 6.61 | 1,157.55 | 10,377 | 10,398 | 0 |
| `torch_reuse` | 1 | 1,158.75 | 0.00 | 0.00 | 12,631 | 12,648 | 0 |
| `sym_reuse` | 1 | 1,158.75 | 0.00 | 0.00 | 12,631 | 12,648 | 0 |
| `torch_shared` | 17 | 9,880.88 | 6.61 | 581.55 | 9,225 | 9,246 | 0 |
| `sym_shared` | 17 | 9,880.88 | 6.61 | 581.55 | 9,225 | 9,246 | 0 |
| `torch_slab` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,313 | 10,330 | 0 |
| `sym_slab` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,313 | 10,330 | 0 |
| `torch_tied` | 1 | 576.00 | 0.00 | 0.00 | 10,391 | 10,528 | 0 |
| `sym_tied` | 1 | 576.00 | 0.00 | 0.00 | 10,391 | 10,528 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore separate prefixes · q1 | 3 / 6 | 1.006 | 0.945 | 1.033 |
| Keep fixed buffer on GPU · q1 | 4 / 6 | 1.161 | 0.765 | 1.382 |
| Restore one shared prefix · q1 | 2 / 6 | 0.985 | 0.948 | 1.018 |
| Fixed capacity and incremental writes · q1 | 5 / 6 | 1.011 | 0.904 | 1.030 |
| Keep shared prefix on GPU · q1 | 3 / 6 | 0.996 | 0.743 | 1.096 |

### 64K · memory headroom and residency

margin64 raw data (`runs/margin64.jsonl`) · 1 request · batch size 1 · output of 9 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h16` | 1 | 4.38 | 209.45 | 380.9 / 381.4 | 209.5 / 209.7 | 209.9 | 2,056.6 / 2,059.2 |
| `sym_r1h16` | 1 | 4.37 | 209.54 | 380.9 / 381.3 | 209.5 / 209.9 | 210.6 | 2,057.3 / 2,058.9 |
| `torch_r1h18` | 1 | 4.76 | 188.80 | 380.5 / 380.9 | 188.8 / 189.1 | 189.2 | 1,891.0 / 1,893.0 |
| `sym_r1h18` | 1 | 4.76 | 188.86 | 380.6 / 381.1 | 188.8 / 189.2 | 189.5 | 1,891.6 / 1,893.1 |
| `torch_r1h20` | 1 | 5.22 | 168.04 | 381.0 / 382.2 | 168.1 / 168.6 | 169.1 | 1,725.6 / 1,730.8 |
| `sym_r1h20` | 1 | 5.21 | 168.24 | 380.7 / 381.5 | 168.2 / 168.9 | 170.4 | 1,726.6 / 1,729.5 |
| `torch_r2h16` | 1 | 4.34 | 210.52 | 388.2 / 388.3 | 210.5 / 210.8 | 210.9 | 2,072.6 / 2,073.6 |
| `sym_r2h16` | 1 | 4.34 | 210.70 | 387.8 / 388.6 | 210.7 / 211.7 | 211.8 | 2,073.5 / 2,079.8 |
| `torch_r2h18` | 1 | 4.72 | 189.82 | 387.9 / 388.2 | 189.8 / 190.3 | 190.5 | 1,906.5 / 1,907.7 |
| `sym_r2h18` | 1 | 4.72 | 189.96 | 387.9 / 388.6 | 190.0 / 190.4 | 190.6 | 1,907.7 / 1,910.0 |
| `torch_r3h15` | 1 | 4.15 | 221.91 | 395.1 / 395.6 | 222.0 / 222.9 | 223.1 | 2,170.8 / 2,177.8 |
| `sym_r3h15` | 1 | 4.14 | 222.07 | 394.9 / 395.2 | 222.1 / 222.5 | 222.8 | 2,171.8 / 2,172.6 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h16` | 9 | 50,228.81 | 3.05 | 5,125.90 | 13,379 | 13,420 | 0 |
| `sym_r1h16` | 9 | 50,228.81 | 3.05 | 5,125.90 | 13,379 | 13,420 | 0 |
| `torch_r1h18` | 9 | 46,128.09 | 2.74 | 4,613.31 | 13,635 | 13,936 | 0 |
| `sym_r1h18` | 9 | 46,128.09 | 2.74 | 4,613.31 | 13,635 | 13,936 | 0 |
| `torch_r1h20` | 9 | 42,027.38 | 2.44 | 4,100.72 | 14,147 | 14,452 | 0 |
| `sym_r1h20` | 9 | 42,027.38 | 2.44 | 4,100.72 | 14,147 | 14,452 | 0 |
| `torch_r2h16` | 9 | 50,228.81 | 3.05 | 5,125.90 | 13,892 | 13,916 | 0 |
| `sym_r2h16` | 9 | 50,228.81 | 3.05 | 5,125.90 | 13,892 | 13,916 | 0 |
| `torch_r2h18` | 9 | 46,128.09 | 2.74 | 4,613.31 | 13,891 | 14,430 | 0 |
| `sym_r2h18` | 9 | 46,128.09 | 2.74 | 4,613.31 | 13,891 | 14,430 | 0 |
| `torch_r3h15` | 9 | 52,279.17 | 3.20 | 5,382.19 | 14,148 | 14,166 | 0 |
| `sym_r3h15` | 9 | 52,279.17 | 3.20 | 5,382.19 | 14,148 | 14,166 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Distribute 16 layers, 1 layer per group · q1 | 2 / 6 | 1.000 | 0.999 | 1.000 |
| Distribute 18 layers, 1 layer per group · q1 | 1 / 6 | 1.000 | 0.999 | 1.000 |
| Distribute 20 layers, 1 layer per group · q1 | 2 / 6 | 1.000 | 0.998 | 1.001 |
| Distribute 16 layers, 2 layers per group · q1 | 1 / 6 | 0.999 | 0.997 | 1.000 |
| Distribute 18 layers, 2 layers per group · q1 | 0 / 6 | 0.999 | 0.999 | 1.000 |
| Distribute 15 layers, 3 layers per group · q1 | 1 / 6 | 1.000 | 0.999 | 1.003 |

### 32K · memory headroom and residency

margin32 raw data (`runs/margin32.jsonl`) · 2 requests · batch size 1 · output of 9 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h18` | 1 | 9.28 | 97.29 | 287.4 / 384.6 | 191.4 / 287.1 | 288.0 | 1,886.8 / 1,948.4 |
| `sym_r1h18` | 1 | 9.21 | 98.21 | 287.4 / 383.7 | 191.6 / 287.2 | 312.7 | 1,904.0 / 1,993.0 |
| `torch_r1h21` | 1 | 10.42 | 84.10 | 287.7 / 385.3 | 160.5 / 271.5 | 298.3 | 1,688.8 / 1,887.3 |
| `sym_r1h21` | 1 | 9.42 | 95.52 | 287.7 / 385.6 | 183.8 / 271.6 | 301.2 | 1,835.9 / 1,948.6 |
| `torch_r2h18` | 1 | 9.32 | 96.36 | 294.1 / 398.0 | 192.8 / 291.5 | 297.4 | 1,901.6 / 1,972.2 |
| `sym_r2h18` | 1 | 9.25 | 97.21 | 294.6 / 398.3 | 193.2 / 291.6 | 297.6 | 1,907.1 / 1,981.5 |
| `torch_r2h20` | 1 | 9.60 | 92.74 | 292.8 / 390.8 | 172.7 / 281.1 | 292.1 | 1,789.4 / 1,906.4 |
| `sym_r2h20` | 1 | 9.60 | 92.87 | 292.5 / 391.1 | 173.1 / 281.2 | 303.0 | 1,794.4 / 1,909.7 |
| `torch_r2h22` | 1 | 10.55 | 82.24 | 290.8 / 390.5 | 151.7 / 270.6 | 299.0 | 1,631.6 / 1,721.7 |
| `sym_r2h22` | 1 | 10.60 | 81.76 | 291.0 / 390.6 | 151.9 / 271.2 | 302.0 | 1,660.8 / 1,819.1 |
| `torch_r3h18` | 1 | 9.21 | 97.29 | 297.7 / 398.0 | 194.6 / 295.8 | 297.0 | 1,906.7 / 1,959.8 |
| `sym_r3h18` | 1 | 9.21 | 97.34 | 298.4 / 398.3 | 194.7 / 296.4 | 297.3 | 1,901.6 / 1,961.0 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 12,995 | 13,698 | 0 |
| `sym_r1h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 12,995 | 13,698 | 0 |
| `torch_r1h21` | 9 | 20,009.02 | 2.29 | 1,924.42 | 13,764 | 14,478 | 0 |
| `sym_r1h21` | 9 | 20,009.02 | 2.29 | 1,924.42 | 13,764 | 14,478 | 0 |
| `torch_r2h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 13,123 | 13,918 | 0 |
| `sym_r2h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 13,123 | 13,918 | 0 |
| `torch_r2h20` | 9 | 21,035.38 | 2.44 | 2,052.72 | 13,636 | 14,434 | 0 |
| `sym_r2h20` | 9 | 21,035.38 | 2.44 | 2,052.72 | 13,636 | 14,434 | 0 |
| `torch_r2h22` | 9 | 18,982.66 | 2.13 | 1,796.13 | 14,148 | 14,950 | 0 |
| `sym_r2h22` | 9 | 18,982.66 | 2.13 | 1,796.13 | 14,148 | 14,950 | 0 |
| `torch_r3h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 13,251 | 14,162 | 0 |
| `sym_r3h18` | 9 | 23,088.09 | 2.74 | 2,309.31 | 13,251 | 14,162 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Distribute 18 layers, 1 layer per group · q1 | 2 / 6 | 0.991 | 0.973 | 1.017 |
| Distribute 21 layers, 1 layer per group · q1 | 2 / 6 | 0.972 | 0.862 | 1.039 |
| Distribute 18 layers, 2 layers per group · q1 | 1 / 6 | 0.995 | 0.989 | 1.002 |
| Distribute 20 layers, 2 layers per group · q1 | 3 / 6 | 0.999 | 0.941 | 1.066 |
| Distribute 22 layers, 2 layers per group · q1 | 3 / 6 | 0.999 | 0.888 | 1.074 |
| Distribute 18 layers, 3 layers per group · q1 | 1 / 6 | 0.999 | 0.998 | 1.007 |

### 16K · 4 requests · full vs partial residency

steady16 raw data (`runs/steady16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_full` | 1 | 3.18 | 314.82 | 648.8 / 1,103.3 | 1,054.2 / 1,851.1 | 1,902.0 | 21,033.5 / 21,568.1 |
| `sym_full` | 1 | 3.19 | 314.05 | 648.6 / 1,099.9 | 1,045.2 / 1,829.2 | 1,889.5 | 20,896.1 / 21,407.1 |
| `torch_r1h22` | 1 | 17.78 | 53.86 | 246.3 / 397.8 | 205.8 / 340.5 | 424.7 | 3,701.9 / 4,160.1 |
| `sym_r1h22` | 1 | 17.77 | 53.65 | 246.2 / 393.7 | 207.8 / 356.5 | 453.9 | 3,704.4 / 4,189.0 |
| `torch_r2h20` | 1 | 16.19 | 59.58 | 248.0 / 397.7 | 225.4 / 372.4 | 458.1 | 4,069.4 / 4,622.4 |
| `sym_r2h20` | 1 | 15.35 | 63.13 | 249.1 / 397.9 | 239.6 / 377.9 | 450.9 | 4,311.3 / 4,685.4 |
| `torch_r3h24` | 1 | 18.34 | 51.60 | 253.5 / 406.8 | 209.0 / 368.4 | 440.4 | 3,631.4 / 4,404.9 |
| `sym_r3h24` | 1 | 19.43 | 48.34 | 260.2 / 407.4 | 183.4 / 344.9 | 446.7 | 3,393.3 / 4,375.7 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `sym_full` | 17 | 39,256.88 | 36,952.88 | 2,309.55 | 12,356 | 17,370 | 0 |
| `torch_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 13,709 | 13,950 | 0 |
| `sym_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 13,709 | 13,950 | 0 |
| `torch_r2h20` | 17 | 18,782.25 | 2.94 | 1,029.47 | 13,260 | 13,470 | 0 |
| `sym_r2h20` | 17 | 18,782.25 | 2.94 | 1,029.47 | 13,260 | 13,470 | 0 |
| `torch_r3h24` | 17 | 14,664.38 | 2.20 | 772.10 | 14,350 | 14,606 | 0 |
| `sym_r3h24` | 17 | 14,664.38 | 2.20 | 772.10 | 14,350 | 14,606 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Full restore and writeback · q1 | 5 / 6 | 1.006 | 0.986 | 1.011 |
| Distribute 22 layers, 1 layer per group · q1 | 3 / 6 | 1.003 | 0.810 | 1.142 |
| Distribute 20 layers, 2 layers per group · q1 | 2 / 6 | 0.972 | 0.763 | 1.145 |
| Distribute 24 layers, 3 layers per group · q1 | 5 / 6 | 1.051 | 0.958 | 1.243 |

### 16K · batch size 2 · layer residency

batchhot16 raw data (`runs/batchhot16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h22` | 1 | 23.64 | 38.96 | 287.5 / 384.8 | 151.0 / 210.8 | 308.0 | 2,853.1 / 3,275.4 |
| `sym_r1h22` | 1 | 21.52 | 43.40 | 288.6 / 387.6 | 164.5 / 222.1 | 300.5 | 3,110.5 / 3,484.2 |
| `torch_r2h0` | 1 | 10.48 | 95.32 | 291.7 / 389.5 | 381.3 / 382.0 | 386.4 | 6,391.2 / 6,494.2 |
| `sym_r2h0` | 1 | 10.46 | 95.44 | 292.1 / 390.2 | 381.7 / 382.3 | 386.5 | 6,400.0 / 6,499.0 |
| `torch_r2h20` | 1 | 21.32 | 43.76 | 291.7 / 389.4 | 173.0 / 212.6 | 293.0 | 3,169.9 / 3,321.4 |
| `sym_r2h20` | 1 | 21.12 | 44.23 | 291.7 / 389.2 | 173.2 / 212.9 | 284.4 | 3,183.5 / 3,292.4 |
| `torch_r2h22` | 1 | 22.62 | 40.94 | 292.8 / 393.2 | 153.6 / 213.2 | 273.2 | 2,971.5 / 3,123.4 |
| `sym_r2h22` | 1 | 23.04 | 40.05 | 291.5 / 390.4 | 153.0 / 209.7 | 307.7 | 2,914.0 / 3,112.9 |
| `torch_r3h18` | 1 | 19.29 | 48.90 | 296.3 / 396.4 | 195.6 / 197.2 | 296.2 | 3,480.1 / 3,546.7 |
| `sym_r3h18` | 1 | 19.26 | 48.99 | 296.3 / 395.8 | 195.8 / 201.5 | 296.0 | 3,489.1 / 3,559.1 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,032 | 14,248 | 0 |
| `sym_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,032 | 14,248 | 0 |
| `torch_r2h0` | 17 | 39,371.62 | 6.61 | 2,316.30 | 8,775 | 8,784 | 0 |
| `sym_r2h0` | 17 | 39,371.62 | 6.61 | 2,316.30 | 8,775 | 8,784 | 0 |
| `torch_r2h20` | 17 | 18,782.25 | 2.94 | 1,029.47 | 13,648 | 13,944 | 0 |
| `sym_r2h20` | 17 | 18,782.25 | 2.94 | 1,029.47 | 13,648 | 13,944 | 0 |
| `torch_r2h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,161 | 14,460 | 0 |
| `sym_r2h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,161 | 14,460 | 0 |
| `torch_r3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,274 | 13,672 | 0 |
| `sym_r3h18` | 17 | 20,841.19 | 3.30 | 1,158.15 | 13,274 | 13,672 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Distribute 22 layers, 1 layer per group · q1 | 0 / 6 | 0.940 | 0.882 | 0.984 |
| 2 layers per group · q1 | 0 / 6 | 0.999 | 0.997 | 1.000 |
| Distribute 20 layers, 2 layers per group · q1 | 3 / 6 | 0.997 | 0.967 | 1.021 |
| Distribute 22 layers, 2 layers per group · q1 | 3 / 6 | 1.015 | 0.984 | 1.041 |
| Distribute 18 layers, 3 layers per group · q1 | 0 / 6 | 0.999 | 0.997 | 1.000 |

### 16K · 22 distributed layers · batch size 2 repeat

pairbatch16 raw data (`runs/pairbatch16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 16 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h22` | 1 | 23.39 | 39.41 | 288.5 / 385.9 | 151.4 / 200.5 | 270.3 | 2,862.1 / 3,000.9 |
| `sym_r1h22` | 1 | 23.29 | 39.58 | 288.7 / 385.6 | 151.8 / 207.8 | 289.0 | 2,850.5 / 3,285.2 |
| `torch_r2h22` | 1 | 23.33 | 39.43 | 292.9 / 391.2 | 153.0 / 203.6 | 300.0 | 2,875.6 / 3,120.6 |
| `sym_r2h22` | 1 | 23.13 | 39.85 | 292.8 / 390.6 | 153.1 / 206.0 | 301.7 | 2,908.2 / 3,083.9 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,032 | 14,248 | 0 |
| `sym_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,032 | 14,248 | 0 |
| `torch_r2h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,161 | 14,460 | 0 |
| `sym_r2h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,161 | 14,460 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Distribute 22 layers, 1 layer per group · q1 | 10 / 16 | 1.006 | 0.872 | 1.032 |
| Distribute 22 layers, 2 layers per group · q1 | 6 / 16 | 0.990 | 0.933 | 1.079 |

### 16K · first 22 layers resident · batch size 2

prefixbatch16 raw data (`runs/prefixbatch16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_p1h22` | 1 | 18.47 | 51.50 | 288.4 / 385.8 | 203.9 / 269.2 | 308.6 | 3,613.2 / 3,905.8 |
| `sym_p1h22` | 1 | 18.63 | 50.99 | 289.2 / 387.4 | 201.9 / 264.2 | 310.2 | 3,605.9 / 3,778.3 |
| `torch_p2h22` | 1 | 20.57 | 45.52 | 293.4 / 392.9 | 183.2 / 250.0 | 323.1 | 3,246.8 / 3,593.8 |
| `sym_p2h22` | 1 | 20.76 | 45.05 | 293.2 / 393.2 | 181.5 / 249.4 | 305.2 | 3,262.0 / 3,464.3 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_p1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,161 | 14,248 | 0 |
| `sym_p1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,161 | 14,248 | 0 |
| `torch_p2h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,417 | 14,460 | 0 |
| `sym_p2h22` | 17 | 16,723.31 | 2.57 | 900.79 | 14,417 | 14,460 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Keep first, serial 22 layers, 1 layer per group · q1 | 3 / 6 | 0.997 | 0.961 | 1.071 |
| Keep first, serial 22 layers, 2 layers per group · q1 | 3 / 6 | 0.988 | 0.958 | 1.097 |

### 16K · 4 requests · switching interval

burst16 raw data (`runs/burst16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 1 | 10.35 | 95.58 | 319.9 / 456.0 | 378.5 / 442.9 | 480.0 | 6,443.8 / 6,639.8 |
| `sym_early` | 1 | 10.27 | 96.37 | 319.7 / 456.2 | 380.7 / 455.6 | 489.3 | 6,484.9 / 6,661.9 |
| `torch_early-q2` | 2 | 16.36 | 57.82 | 319.2 / 455.5 | 212.8 / 500.5 | 598.3 | 3,996.1 / 4,397.8 |
| `sym_early-q2` | 2 | 16.78 | 56.19 | 320.5 / 457.1 | 213.2 / 498.8 | 602.0 | 3,923.5 / 4,585.9 |
| `torch_early-q4` | 4 | 18.75 | 49.70 | 319.9 / 456.2 | 50.6 / 711.5 | 907.7 | 3,336.5 / 4,018.4 |
| `sym_early-q4` | 4 | 19.67 | 47.02 | 320.0 / 455.0 | 53.7 / 777.9 | 978.1 | 3,217.9 / 4,483.1 |
| `torch_early-q8` | 8 | 20.80 | 43.98 | 320.1 / 457.3 | 38.0 / 1,100.6 | 1,498.7 | 2,907.8 / 3,612.8 |
| `sym_early-q8` | 8 | 19.67 | 47.07 | 320.1 / 456.8 | 36.4 / 1,153.3 | 1,713.6 | 3,050.2 / 3,788.2 |
| `torch_early-q16` | 16 | 20.95 | 43.62 | 319.3 / 456.4 | 31.1 / 406.7 | 2,231.3 | 2,287.7 / 3,490.7 |
| `sym_early-q16` | 16 | 21.04 | 43.47 | 320.1 / 457.4 | 29.6 / 420.8 | 2,465.6 | 2,145.7 / 3,543.4 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,616 | 14,946 | 0 |
| `sym_early` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,616 | 14,946 | 0 |
| `torch_early-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,616 | 14,946 | 0 |
| `sym_early-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,616 | 14,946 | 0 |
| `torch_early-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,616 | 14,946 | 0 |
| `sym_early-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,616 | 14,946 | 0 |
| `torch_early-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,616 | 14,946 | 0 |
| `sym_early-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,616 | 14,946 | 0 |
| `torch_early-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,616 | 14,946 | 0 |
| `sym_early-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,616 | 14,946 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q1 | 2 / 6 | 0.994 | 0.978 | 1.007 |
| Send input first, then prefetch · q2 | 3 / 6 | 0.997 | 0.898 | 1.077 |
| Send input first, then prefetch · q4 | 3 / 6 | 1.032 | 0.715 | 1.362 |
| Send input first, then prefetch · q8 | 2 / 6 | 0.956 | 0.848 | 1.058 |
| Send input first, then prefetch · q16 | 3 / 6 | 0.996 | 0.857 | 1.219 |

### 8K · batch size 2

batch8 raw data (`runs/batch8.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 1 | 20.28 | 48.36 | 212.5 / 262.4 | 190.6 / 256.7 | 292.7 | 3,342.4 / 3,452.6 |
| `sym_early` | 1 | 20.16 | 48.67 | 212.8 / 266.8 | 190.7 / 252.6 | 282.3 | 3,343.4 / 3,438.6 |
| `torch_reuse` | 1 | 37.41 | 23.42 | 241.6 / 322.9 | 76.3 / 189.4 | 263.2 | 1,805.4 / 1,933.4 |
| `sym_reuse` | 1 | 38.14 | 22.81 | 242.3 / 324.7 | 80.8 / 189.0 | 240.0 | 1,750.6 / 2,057.8 |
| `torch_early-q4` | 4 | 34.74 | 26.63 | 212.3 / 264.0 | 61.6 / 350.6 | 481.2 | 1,844.4 / 2,447.4 |
| `sym_early-q4` | 4 | 38.20 | 23.74 | 212.8 / 263.8 | 54.4 / 302.1 | 454.0 | 1,740.2 / 2,059.7 |
| `torch_early-q8` | 8 | 41.34 | 21.67 | 212.9 / 263.9 | 32.2 / 383.6 | 541.7 | 1,489.1 / 1,918.9 |
| `sym_early-q8` | 8 | 42.56 | 20.91 | 213.0 / 260.4 | 32.2 / 366.4 | 590.7 | 1,442.2 / 1,751.5 |
| `torch_early-q16` | 16 | 42.84 | 20.85 | 212.8 / 258.3 | 28.9 / 217.0 | 878.4 | 1,234.0 / 1,891.0 |
| `sym_early-q16` | 16 | 39.21 | 23.03 | 212.7 / 262.5 | 34.4 / 226.2 | 1,081.7 | 1,385.4 / 2,269.8 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early` | 17 | 19,787.62 | 6.61 | 1,164.30 | 12,631 | 14,966 | 0 |
| `sym_early` | 17 | 19,787.62 | 6.61 | 1,164.30 | 12,631 | 14,966 | 0 |
| `torch_reuse` | 1 | 1,158.75 | 0.00 | 0.00 | 12,631 | 12,648 | 0 |
| `sym_reuse` | 1 | 1,158.75 | 0.00 | 0.00 | 12,631 | 12,648 | 0 |
| `torch_early-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 12,631 | 14,966 | 0 |
| `sym_early-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 12,631 | 14,966 | 0 |
| `torch_early-q8` | 3 | 3,486.38 | 5.62 | 145.48 | 12,631 | 14,966 | 0 |
| `sym_early-q8` | 3 | 3,486.38 | 5.62 | 145.48 | 12,631 | 14,966 | 0 |
| `torch_early-q16` | 2 | 2,322.00 | 4.50 | 72.70 | 12,631 | 14,966 | 0 |
| `sym_early-q16` | 2 | 2,322.00 | 4.50 | 72.70 | 12,631 | 14,966 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q1 | 3 / 6 | 1.000 | 0.973 | 1.006 |
| Keep fixed buffer on GPU · q1 | 2 / 6 | 0.979 | 0.899 | 1.112 |
| Send input first, then prefetch · q4 | 4 / 6 | 1.020 | 0.899 | 1.423 |
| Send input first, then prefetch · q8 | 3 / 6 | 1.000 | 0.940 | 1.205 |
| Send input first, then prefetch · q16 | 2 / 6 | 0.907 | 0.640 | 1.131 |

### 8K · CUDA Graph

graph8 raw data (`runs/graph8.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_graph` | 1 | 18.80 | 52.05 | 213.6 / 329.8 | 207.2 / 227.3 | 294.6 | 3,563.2 / 3,676.4 |
| `sym_graph` | 1 | 18.59 | 52.06 | 216.3 / 321.7 | 207.3 / 227.8 | 286.3 | 3,572.0 / 3,672.3 |
| `torch_graph-q2` | 2 | 34.42 | 26.43 | 201.3 / 300.3 | 102.7 / 226.7 | 292.4 | 1,918.1 / 1,996.0 |
| `sym_graph-q2` | 2 | 33.89 | 26.43 | 218.8 / 347.1 | 102.7 / 227.2 | 312.1 | 1,939.5 / 2,039.2 |
| `torch_fixed-q4` | 4 | 22.16 | 43.57 | 201.7 / 303.3 | 38.1 / 622.2 | 800.3 | 2,774.4 / 3,281.8 |
| `sym_fixed-q4` | 4 | 23.91 | 39.82 | 218.5 / 355.4 | 30.2 / 602.1 | 898.0 | 2,703.1 / 3,259.5 |
| `torch_graph-q4` | 4 | 41.82 | 20.95 | 219.8 / 314.5 | 19.2 / 268.4 | 315.0 | 1,529.2 / 1,661.0 |
| `sym_graph-q4` | 4 | 41.80 | 20.96 | 218.2 / 297.9 | 19.2 / 268.1 | 315.3 | 1,528.3 / 1,639.5 |
| `torch_graph-q8` | 8 | 42.90 | 20.05 | 205.5 / 304.5 | 18.6 / 487.9 | 539.4 | 1,349.3 / 1,590.9 |
| `sym_graph-q8` | 8 | 43.14 | 20.02 | 220.5 / 344.0 | 18.6 / 487.7 | 537.4 | 1,382.1 / 1,625.7 |
| `torch_graph-q16` | 16 | 43.44 | 19.54 | 219.8 / 334.5 | 18.5 / 299.8 | 976.0 | 1,157.0 / 1,585.1 |
| `sym_graph-q16` | 16 | 44.12 | 19.55 | 201.2 / 291.1 | 18.5 / 254.3 | 976.9 | 1,123.7 / 1,543.2 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_graph` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,190 | 10,244 | 0 |
| `sym_graph` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,190 | 10,244 | 0 |
| `torch_graph-q2` | 9 | 10,472.62 | 6.47 | 582.12 | 10,190 | 10,244 | 0 |
| `sym_graph-q2` | 9 | 10,472.62 | 6.47 | 582.12 | 10,190 | 10,244 | 0 |
| `torch_fixed-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,190 | 10,244 | 0 |
| `sym_fixed-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,190 | 10,244 | 0 |
| `torch_graph-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,190 | 10,244 | 0 |
| `sym_graph-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,190 | 10,244 | 0 |
| `torch_graph-q8` | 3 | 3,486.38 | 5.62 | 145.48 | 10,190 | 10,244 | 0 |
| `sym_graph-q8` | 3 | 3,486.38 | 5.62 | 145.48 | 10,190 | 10,244 | 0 |
| `torch_graph-q16` | 2 | 2,322.00 | 4.50 | 72.70 | 10,190 | 10,244 | 0 |
| `sym_graph-q16` | 2 | 2,322.00 | 4.50 | 72.70 | 10,190 | 10,244 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Stage at fixed address, graph · q1 | 2 / 6 | 0.994 | 0.982 | 1.032 |
| Stage at fixed address, graph · q2 | 1 / 6 | 0.993 | 0.955 | 1.001 |
| Stage at fixed address, eager · q4 | 4 / 6 | 1.048 | 0.930 | 1.193 |
| Stage at fixed address, graph · q4 | 3 / 6 | 1.000 | 0.973 | 1.029 |
| Stage at fixed address, graph · q8 | 3 / 6 | 1.000 | 0.954 | 1.022 |
| Stage at fixed address, graph · q16 | 5 / 6 | 1.016 | 0.982 | 1.078 |

### 8K · PyTorch fixed destination

direct8 raw data (`runs/direct8.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_direct` | 1 | 20.32 | 47.95 | 200.7 / 282.1 | 190.7 / 210.7 | 248.4 | 3,289.5 / 3,351.1 |
| `torch_direct-q2` | 2 | 36.45 | 24.39 | 206.4 / 338.5 | 94.7 / 210.8 | 293.9 | 1,802.6 / 1,898.9 |
| `torch_direct-q4` | 4 | 42.80 | 19.97 | 211.7 / 349.4 | 19.1 / 269.7 | 315.9 | 1,478.8 / 1,628.6 |
| `torch_plain-q4` | 4 | 19.23 | 49.59 | 211.6 / 323.4 | 56.4 / 759.9 | 976.9 | 3,269.6 / 3,910.0 |
| `torch_direct-q8` | 8 | 44.26 | 19.52 | 194.8 / 300.2 | 18.5 / 471.6 | 519.8 | 1,326.8 / 1,552.0 |
| `torch_direct-q16` | 16 | 44.84 | 19.28 | 215.2 / 360.1 | 18.5 / 324.7 | 959.1 | 1,129.3 / 1,594.5 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_direct` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,199 | 10,266 | 0 |
| `torch_direct-q2` | 9 | 10,472.62 | 6.47 | 582.12 | 10,199 | 10,266 | 0 |
| `torch_direct-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,199 | 10,266 | 0 |
| `torch_plain-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,199 | 10,266 | 0 |
| `torch_direct-q8` | 3 | 3,486.38 | 5.62 | 145.48 | 10,199 | 10,266 | 0 |
| `torch_direct-q16` | 2 | 2,322.00 | 4.50 | 72.70 | 10,199 | 10,266 | 0 |

### 16K · GPU residency and CUDA Graphs

hold16 raw data (`runs/hold16.jsonl`) · 1 request · batch size 1 · output of 17 tokens per request · 12 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_held` | 1 | 17.17 | 50.81 | 178.4 / 179.4 | 37.0 / 101.8 | 108.6 | 991.4 / 1,286.0 |
| `sym_held` | 1 | 17.64 | 49.02 | 178.7 / 180.5 | 35.0 / 103.3 | 110.2 | 963.9 / 1,264.5 |
| `torch_heldgraph` | 1 | 33.64 | 20.42 | 178.5 / 179.6 | 20.5 / 20.6 | 20.9 | 505.3 / 506.9 |
| `sym_heldgraph` | 1 | 33.67 | 20.40 | 178.3 / 180.1 | 20.5 / 20.6 | 20.9 | 504.7 / 507.6 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_held` | 1 | 2,310.75 | 0.00 | 0.00 | 12,364 | 12,656 | 0 |
| `sym_held` | 1 | 2,310.75 | 0.00 | 0.00 | 12,364 | 12,656 | 0 |
| `torch_heldgraph` | 1 | 2,310.75 | 0.00 | 0.00 | 12,364 | 12,656 | 0 |
| `sym_heldgraph` | 1 | 2,310.75 | 0.00 | 0.00 | 12,364 | 12,656 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Resident, eager · q1 | 8 / 12 | 1.034 | 0.574 | 1.362 |
| Resident, graph · q1 | 7 / 12 | 1.001 | 0.996 | 1.004 |

### 16K · 22 layers resident · batch size 1 repeat

pair16hot raw data (`runs/pair16hot.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 16 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h22` | 1 | 17.36 | 55.08 | 247.9 / 393.8 | 216.4 / 332.5 | 396.9 | 3,837.5 / 4,330.9 |
| `sym_r1h22` | 1 | 17.17 | 55.75 | 245.6 / 393.5 | 215.9 / 342.3 | 413.4 | 3,903.3 / 4,327.1 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 13,709 | 13,950 | 0 |
| `sym_r1h22` | 17 | 16,723.31 | 2.57 | 900.79 | 13,709 | 13,950 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Distribute 22 layers, 1 layer per group · q1 | 6 / 16 | 0.964 | 0.858 | 1.212 |

### 16K · batch size 2 · paired check at 16 tokens

pair16 raw data (`runs/pair16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 16 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_slab-q16` | 16 | 27.29 | 29.77 | 436.6 / 586.2 | 41.4 / 512.9 | 1,414.4 | 2,070.2 / 3,139.3 |
| `sym_slab-q16` | 16 | 26.47 | 31.00 | 432.5 / 586.8 | 39.5 / 513.2 | 1,402.2 | 1,930.4 / 2,787.9 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_slab-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,874 | 12,890 | 0 |
| `sym_slab-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,874 | 12,890 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Fixed capacity and incremental writes · q16 | 9 / 16 | 1.030 | 0.796 | 1.229 |

### 16K · batch size 2 · paired check at 8 tokens

pair16q8 raw data (`runs/pair16q8.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 16 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_slab-q8` | 8 | 24.07 | 35.04 | 436.8 / 585.4 | 42.5 / 757.0 | 935.1 | 2,527.0 / 3,019.3 |
| `sym_slab-q8` | 8 | 23.45 | 36.19 | 437.4 / 585.9 | 43.9 / 804.4 | 969.8 | 2,582.6 / 3,067.0 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_slab-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,874 | 12,890 | 0 |
| `sym_slab-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,874 | 12,890 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Fixed capacity and incremental writes · q8 | 9 / 16 | 1.009 | 0.877 | 1.113 |

### 8K · paired check at 32 tokens per turn

pair8q32 raw data (`runs/pair8q32.jsonl`) · 4 requests · batch size 1 · output of 33 tokens per request · 16 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early-q32` | 32 | 20.52 | 48.15 | 215.0 / 316.5 | 33.0 / 111.3 | 5,247.7 | 4,025.1 / 6,833.9 |
| `sym_early-q32` | 32 | 21.93 | 44.66 | 214.6 / 339.6 | 29.0 / 111.5 | 4,796.4 | 3,893.4 / 6,659.6 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_early-q32` | 2 | 2,326.50 | 4.50 | 36.42 | 10,189 | 11,368 | 0 |
| `sym_early-q32` | 2 | 2,326.50 | 4.50 | 36.42 | 10,189 | 11,368 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Send input first, then prefetch · q32 | 11 / 16 | 1.028 | 0.913 | 1.257 |

### 8K · fixed output buffer · prototype

slots8 raw data (`runs/slots8.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 8 rounds

Direct Sym transfers here use an [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) applied locally to #307.

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | 1 | 20.20 | 47.97 | 200.0 / 329.1 | 191.0 / 211.0 | 293.8 | 3,305.2 / 3,399.0 |
| `sym_into` | 1 | 20.25 | 48.04 | 205.8 / 289.0 | 191.2 / 211.5 | 252.5 | 3,295.4 / 3,362.7 |
| `torch_stage` | 1 | 18.73 | 52.09 | 201.9 / 319.0 | 207.4 / 227.5 | 283.8 | 3,559.2 / 3,653.2 |
| `sym_stage` | 1 | 18.52 | 52.08 | 217.3 / 372.1 | 207.3 / 227.3 | 337.4 | 3,583.9 / 3,705.3 |
| `torch_into-q4` | 4 | 43.28 | 19.96 | 210.9 / 341.4 | 19.2 / 254.8 | 308.7 | 1,470.7 / 1,619.3 |
| `sym_into-q4` | 4 | 43.02 | 20.01 | 194.8 / 309.1 | 19.2 / 265.4 | 315.7 | 1,481.0 / 1,589.9 |
| `torch_stage-q4` | 4 | 41.30 | 20.99 | 215.2 / 327.0 | 19.2 / 269.6 | 348.6 | 1,543.2 / 1,670.2 |
| `sym_stage-q4` | 4 | 41.24 | 20.98 | 213.2 / 328.5 | 19.2 / 269.9 | 335.6 | 1,548.0 / 1,671.5 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,199 | 10,266 | 0 |
| `sym_into` | 17 | 19,787.62 | 6.61 | 1,164.30 | 10,199 | 10,266 | 0 |
| `torch_stage` | 17 | 19,787.62 | 6.61 | 1,164.30 | 11,357 | 11,426 | 0 |
| `sym_stage` | 17 | 19,787.62 | 6.61 | 1,164.30 | 11,357 | 11,426 | 0 |
| `torch_into-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,199 | 10,266 | 0 |
| `sym_into-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 10,199 | 10,266 | 0 |
| `torch_stage-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 11,357 | 11,426 | 0 |
| `sym_stage-q4` | 5 | 5,815.12 | 6.19 | 291.02 | 11,357 | 11,426 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore into two fixed buffers · q1 | 4 / 8 | 1.002 | 0.995 | 1.013 |
| Stage from a new buffer · q1 | 2 / 8 | 0.991 | 0.979 | 1.004 |
| Restore into two fixed buffers · q4 | 4 / 8 | 0.997 | 0.952 | 1.040 |
| Stage from a new buffer · q4 | 5 / 8 | 1.000 | 0.985 | 1.019 |

### 16K · fixed output buffer · prototype

slots16 raw data (`runs/slots16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 8 rounds

Direct Sym transfers here use an [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) applied locally to #307.

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | 1 | 10.40 | 95.06 | 320.4 / 457.4 | 379.0 / 395.0 | 402.1 | 6,428.0 / 6,566.1 |
| `sym_into` | 1 | 10.34 | 95.64 | 324.7 / 468.2 | 379.7 / 396.8 | 421.2 | 6,438.6 / 6,618.6 |
| `torch_stage` | 1 | 9.38 | 105.54 | 340.4 / 493.3 | 421.5 / 430.2 | 440.0 | 7,041.9 / 7,261.3 |
| `sym_stage` | 1 | 9.42 | 105.08 | 335.7 / 494.3 | 420.2 / 430.5 | 439.8 | 7,045.7 / 7,252.5 |
| `torch_into-q4` | 4 | 33.01 | 25.06 | 320.5 / 457.0 | 22.1 / 394.5 | 407.6 | 1,950.2 / 2,073.4 |
| `sym_into-q4` | 4 | 32.94 | 25.10 | 320.7 / 459.7 | 22.2 / 393.4 | 408.7 | 1,956.6 / 2,107.9 |
| `torch_stage-q4` | 4 | 29.77 | 28.00 | 343.6 / 498.7 | 23.0 / 431.9 | 454.9 | 2,130.2 / 2,312.5 |
| `sym_stage-q4` | 4 | 29.58 | 28.23 | 342.9 / 498.4 | 23.5 / 430.0 | 451.2 | 2,140.1 / 2,316.0 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,632 | 12,698 | 0 |
| `sym_into` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,632 | 12,698 | 0 |
| `torch_stage` | 17 | 39,371.62 | 6.61 | 2,316.30 | 14,942 | 15,010 | 0 |
| `sym_stage` | 17 | 39,371.62 | 6.61 | 2,316.30 | 14,942 | 15,010 | 0 |
| `torch_into-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,632 | 12,698 | 0 |
| `sym_into-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,632 | 12,698 | 0 |
| `torch_stage-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 14,942 | 15,010 | 0 |
| `sym_stage-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 14,942 | 15,010 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore into two fixed buffers · q1 | 3 / 8 | 0.997 | 0.985 | 1.004 |
| Stage from a new buffer · q1 | 5 / 8 | 1.001 | 0.989 | 1.007 |
| Restore into two fixed buffers · q4 | 1 / 8 | 0.999 | 0.981 | 1.005 |
| Stage from a new buffer · q4 | 2 / 8 | 0.996 | 0.980 | 1.006 |

### 16K · batch size 2 · fixed output prototype

slotsbatch16 raw data (`runs/slotsbatch16.jsonl`) · 4 requests · batch size 2 · output of 17 tokens per request · 8 rounds

Direct Sym transfers here use an [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) applied locally to #307.

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_single` | 1 | 9.13 | 107.20 | 437.4 / 584.6 | 428.9 / 431.8 | 508.0 | 7,333.6 / 7,465.3 |
| `sym_single` | 1 | 9.13 | 107.26 | 438.3 / 586.0 | 429.1 / 429.8 | 508.7 | 7,343.7 / 7,455.9 |
| `torch_single-q2` | 2 | 15.39 | 59.89 | 438.6 / 586.4 | 238.6 / 455.0 | 508.5 | 4,295.0 / 4,425.5 |
| `sym_single-q2` | 2 | 15.39 | 59.92 | 437.7 / 586.0 | 238.9 / 455.1 | 508.9 | 4,299.4 / 4,426.4 |
| `torch_single-q4` | 4 | 23.44 | 36.19 | 438.0 / 585.2 | 25.2 / 504.4 | 507.5 | 2,757.1 / 2,903.8 |
| `sym_single-q4` | 4 | 23.43 | 36.22 | 437.2 / 588.4 | 25.2 / 506.1 | 510.1 | 2,756.9 / 2,917.8 |
| `torch_rawout-q8` | 8 | 23.68 | 35.72 | 438.3 / 586.5 | 49.8 / 806.8 | 1,060.5 | 2,686.2 / 3,422.3 |
| `sym_rawout-q8` | 8 | 24.32 | 34.53 | 438.8 / 588.9 | 36.8 / 745.7 | 947.0 | 2,395.3 / 2,911.3 |
| `torch_single-q8` | 8 | 31.71 | 24.37 | 437.1 / 585.6 | 25.2 / 604.7 | 605.6 | 1,946.8 / 2,148.6 |
| `sym_single-q8` | 8 | 31.68 | 24.39 | 439.0 / 586.4 | 25.2 / 605.0 | 605.7 | 1,951.8 / 2,149.1 |
| `torch_single-q16` | 16 | 38.48 | 18.46 | 437.2 / 585.8 | 25.2 / 507.2 | 807.2 | 1,468.2 / 1,769.9 |
| `sym_single-q16` | 16 | 38.47 | 18.47 | 437.7 / 585.8 | 25.2 / 507.6 | 806.5 | 1,469.1 / 1,768.7 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_single` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,882 | 12,932 | 0 |
| `sym_single` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,882 | 12,932 | 0 |
| `torch_single-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,882 | 12,932 | 0 |
| `sym_single-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,882 | 12,932 | 0 |
| `torch_single-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,882 | 12,932 | 0 |
| `sym_single-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,882 | 12,932 | 0 |
| `torch_rawout-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,882 | 12,932 | 0 |
| `sym_rawout-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,882 | 12,932 | 0 |
| `torch_single-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,882 | 12,932 | 0 |
| `sym_single-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,882 | 12,932 | 0 |
| `torch_single-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,882 | 12,932 | 0 |
| `sym_single-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,882 | 12,932 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore into one buffer, graph · q1 | 1 / 8 | 0.999 | 0.995 | 1.001 |
| Restore into one buffer, graph · q2 | 2 / 8 | 0.999 | 0.998 | 1.001 |
| Restore into one buffer, graph · q4 | 3 / 8 | 1.000 | 0.995 | 1.006 |
| Restore into one buffer, eager · q8 | 5 / 8 | 1.060 | 0.955 | 1.177 |
| Restore into one buffer, graph · q8 | 1 / 8 | 0.999 | 0.994 | 1.002 |
| Restore into one buffer, graph · q16 | 3 / 8 | 1.000 | 0.998 | 1.001 |

### 16K · fixed output prototype · repeat

slots16r raw data (`runs/slots16r.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 8 rounds

Direct Sym transfers here use an [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch) applied locally to #307.

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | 1 | 10.38 | 95.14 | 321.4 / 465.8 | 379.4 / 395.2 | 408.3 | 6,446.8 / 6,583.6 |
| `sym_into` | 1 | 10.36 | 95.38 | 323.8 / 461.1 | 379.7 / 395.5 | 403.8 | 6,423.9 / 6,582.2 |
| `torch_stage` | 1 | 9.45 | 104.74 | 336.5 / 493.4 | 417.5 / 430.1 | 443.2 | 7,019.7 / 7,230.5 |
| `sym_stage` | 1 | 9.46 | 104.63 | 340.1 / 491.5 | 418.3 / 428.8 | 448.1 | 7,027.4 / 7,225.8 |
| `torch_into-q4` | 4 | 32.92 | 25.13 | 321.3 / 458.2 | 22.2 / 394.6 | 405.5 | 1,930.9 / 2,072.6 |
| `sym_into-q4` | 4 | 32.82 | 25.21 | 322.1 / 460.2 | 22.3 / 395.8 | 406.8 | 1,937.5 / 2,095.7 |
| `torch_stage-q4` | 4 | 29.97 | 27.66 | 343.6 / 498.6 | 22.7 / 430.8 | 446.7 | 2,136.9 / 2,286.0 |
| `sym_stage-q4` | 4 | 29.99 | 27.76 | 342.4 / 495.1 | 22.7 / 431.5 | 447.8 | 2,134.5 / 2,298.2 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,632 | 12,698 | 0 |
| `sym_into` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,632 | 12,698 | 0 |
| `torch_stage` | 17 | 39,371.62 | 6.61 | 2,316.30 | 14,942 | 15,010 | 0 |
| `sym_stage` | 17 | 39,371.62 | 6.61 | 2,316.30 | 14,942 | 15,010 | 0 |
| `torch_into-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,632 | 12,698 | 0 |
| `sym_into-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,632 | 12,698 | 0 |
| `torch_stage-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 14,942 | 15,010 | 0 |
| `sym_stage-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 14,942 | 15,010 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Restore into two fixed buffers · q1 | 3 / 8 | 0.998 | 0.993 | 1.013 |
| Stage from a new buffer · q1 | 2 / 8 | 0.999 | 0.986 | 1.006 |
| Restore into two fixed buffers · q4 | 1 / 8 | 0.998 | 0.985 | 1.002 |
| Stage from a new buffer · q4 | 3 / 8 | 0.996 | 0.985 | 1.010 |

### 16K · CUDA Graph

graph16 raw data (`runs/graph16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_graph` | 1 | 9.67 | 102.30 | 336.3 / 483.6 | 408.0 / 423.0 | 430.9 | 6,893.8 / 7,043.3 |
| `sym_graph` | 1 | 9.69 | 102.11 | 336.1 / 484.2 | 407.7 / 423.4 | 430.1 | 6,878.2 / 7,031.4 |
| `torch_graph-q2` | 2 | 17.99 | 51.52 | 329.7 / 484.1 | 197.6 / 421.1 | 430.3 | 3,598.3 / 3,788.8 |
| `sym_graph-q2` | 2 | 17.97 | 51.58 | 336.8 / 484.6 | 197.3 / 421.7 | 430.9 | 3,593.9 / 3,792.1 |
| `torch_fixed-q4` | 4 | 17.91 | 51.81 | 335.9 / 484.1 | 54.0 / 715.6 | 1,002.1 | 3,384.5 / 3,851.9 |
| `sym_fixed-q4` | 4 | 18.66 | 49.42 | 336.0 / 484.5 | 53.0 / 700.2 | 901.7 | 3,315.6 / 3,866.3 |
| `torch_graph-q4` | 4 | 31.02 | 26.71 | 334.6 / 483.0 | 21.9 / 422.1 | 429.5 | 2,035.0 / 2,195.2 |
| `sym_graph-q4` | 4 | 31.02 | 26.71 | 333.9 / 483.9 | 21.9 / 422.2 | 429.6 | 2,037.0 / 2,196.4 |
| `torch_graph-q8` | 8 | 34.31 | 23.43 | 330.4 / 483.0 | 20.5 / 560.4 | 654.6 | 1,699.3 / 1,985.7 |
| `sym_graph-q8` | 8 | 34.32 | 23.40 | 330.5 / 484.3 | 20.6 / 559.3 | 654.5 | 1,700.0 / 1,983.7 |
| `torch_graph-q16` | 16 | 35.37 | 22.50 | 335.0 / 483.2 | 20.3 / 423.8 | 1,138.0 | 1,419.5 / 1,924.0 |
| `sym_graph-q16` | 16 | 35.39 | 22.48 | 335.5 / 483.2 | 20.3 / 423.6 | 1,137.8 | 1,418.8 / 1,924.3 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_graph` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,623 | 12,676 | 0 |
| `sym_graph` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,623 | 12,676 | 0 |
| `torch_graph-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,623 | 12,676 | 0 |
| `sym_graph-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,623 | 12,676 | 0 |
| `torch_fixed-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,623 | 12,676 | 0 |
| `sym_fixed-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,623 | 12,676 | 0 |
| `torch_graph-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,623 | 12,676 | 0 |
| `sym_graph-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,623 | 12,676 | 0 |
| `torch_graph-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,623 | 12,676 | 0 |
| `sym_graph-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,623 | 12,676 | 0 |
| `torch_graph-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,623 | 12,676 | 0 |
| `sym_graph-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,623 | 12,676 | 0 |

Each round pairs the same policy on both backends. The ratio is PyTorch time divided by Sym time. A value above one favors Sym.

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| Stage at fixed address, graph · q1 | 3 / 6 | 1.000 | 0.999 | 1.008 |
| Stage at fixed address, graph · q2 | 4 / 6 | 1.000 | 0.997 | 1.005 |
| Stage at fixed address, eager · q4 | 4 / 6 | 1.060 | 0.825 | 1.175 |
| Stage at fixed address, graph · q4 | 3 / 6 | 1.000 | 0.996 | 1.001 |
| Stage at fixed address, graph · q8 | 2 / 6 | 1.000 | 0.999 | 1.001 |
| Stage at fixed address, graph · q16 | 1 / 6 | 1.000 | 0.999 | 1.013 |

### 16K · PyTorch fixed destination

direct16 raw data (`runs/direct16.jsonl`) · 4 requests · batch size 1 · output of 17 tokens per request · 6 rounds

| Path | q | Tokens/s | Decode ms/token | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_direct` | 1 | 10.54 | 93.81 | 316.7 / 452.5 | 373.9 / 388.7 | 396.1 | 6,298.1 / 6,458.5 |
| `torch_direct-q2` | 2 | 19.53 | 47.38 | 316.3 / 451.3 | 185.7 / 387.9 | 396.3 | 3,342.9 / 3,483.7 |
| `torch_direct-q4` | 4 | 33.55 | 24.62 | 318.0 / 451.4 | 21.8 / 387.5 | 395.8 | 1,892.6 / 2,026.8 |
| `torch_plain-q4` | 4 | 19.04 | 48.79 | 316.9 / 452.1 | 63.0 / 758.5 | 957.0 | 3,314.5 / 4,487.4 |
| `torch_direct-q8` | 8 | 36.13 | 22.37 | 316.6 / 451.2 | 20.7 / 526.8 | 620.3 | 1,637.1 / 1,882.8 |
| `torch_direct-q16` | 16 | 36.69 | 21.94 | 316.3 / 449.6 | 20.3 / 390.7 | 1,102.0 | 1,366.4 / 1,854.2 |

| Path | Restores | Read MiB | Write MiB | Decode read MiB/token | Peak MiB | Peak reserved MiB | Native MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `torch_direct` | 17 | 39,371.62 | 6.61 | 2,316.30 | 12,632 | 12,698 | 0 |
| `torch_direct-q2` | 9 | 20,840.62 | 6.47 | 1,158.12 | 12,632 | 12,698 | 0 |
| `torch_direct-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,632 | 12,698 | 0 |
| `torch_plain-q4` | 5 | 11,575.12 | 6.19 | 579.02 | 12,632 | 12,698 | 0 |
| `torch_direct-q8` | 3 | 6,942.38 | 5.62 | 289.48 | 12,632 | 12,698 | 0 |
| `torch_direct-q16` | 2 | 4,626.00 | 4.50 | 144.70 | 12,632 | 12,698 | 0 |

## 4K–16K · staggered arrivals and misses

arrival raw data (`runs/arrival.jsonl`) · Per request (`arrival-requests.csv`) · Per policy (`arrival-results.csv`) · Each round has 6 requests and 78 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_early` | 12.39 | 680.8 / 930.2 | 386.4 / 785.6 | 978.7 | 5,337.5 / 6,666.6 | 93,022.88 | 1,201.22 |
| `sym_early-q4` | 15.55 | 702.6 / 1,657.6 | 46.2 / 1,098.3 | 1,594.0 | 3,567.5 / 4,974.9 | 28,454.06 | 1,198.69 |
| `sym_full` | 5.74 | 813.8 / 1,503.8 | 1,087.7 / 1,331.0 | 1,701.6 | 12,111.0 / 13,526.9 | 92,544.19 | 85,632.19 |
| `sym_gate` | 15.88 | 1,786.9 / 3,608.3 | 63.3 / 219.9 | 693.3 | 2,925.7 / 4,533.1 | 6,936.19 | 0.00 |
| `torch_early` | 12.65 | 685.2 / 900.7 | 362.7 / 792.3 | 1,011.7 | 5,203.3 / 6,458.6 | 93,022.88 | 1,201.22 |
| `torch_early-q4` | 15.86 | 695.8 / 1,374.7 | 43.0 / 1,050.1 | 1,302.7 | 3,288.0 / 4,630.9 | 28,454.06 | 1,198.69 |
| `torch_full` | 5.79 | 831.7 / 1,499.8 | 1,094.1 / 1,325.1 | 1,732.7 | 12,069.6 / 13,554.2 | 92,544.19 | 85,632.19 |
| `torch_gate` | 16.39 | 1,685.4 / 3,325.5 | 60.1 / 187.0 | 730.4 | 2,736.1 / 3,779.6 | 6,936.19 | 0.00 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_early` | 76.0 | 75.0 | 0.0 | 0.0 | 296.8 / 778.3 | 64.77 | 11,462 |
| `sym_early-q4` | 22.0 | 21.0 | 0.0 | 0.0 | 398.7 / 1,578.0 | 47.78 | 11,467 |
| `sym_full` | 76.0 | 0.0 | 0.0 | 0.0 | 644.5 / 1,310.8 | 157.11 | 12,354 |
| `sym_gate` | 4.0 | 0.0 | 0.0 | 72.0 | 1,591.1 / 3,441.3 | 44.16 | 11,334 |
| `torch_early` | 76.0 | 75.0 | 0.0 | 0.0 | 297.3 / 811.1 | 63.41 | 11,462 |
| `torch_early-q4` | 22.0 | 21.0 | 0.0 | 0.0 | 395.3 / 1,295.0 | 46.26 | 11,462 |
| `torch_full` | 76.0 | 0.0 | 0.0 | 0.0 | 645.9 / 1,307.3 | 155.83 | 12,354 |
| `torch_gate` | 4.0 | 0.0 | 0.0 | 72.0 | 1,560.4 / 3,157.6 | 41.86 | 11,334 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_early` | 978.7 | 0 | 0.0 | 15,308 | 0 |
| `sym_early-q4` | 1,529.1 | 0 | 0.0 | 15,308 | 0 |
| `sym_full` | 1,700.0 | 0 | 0.0 | 16,026 | 0 |
| `sym_gate` | 685.4 | 0 | 0.0 | 12,394 | 2,234 |
| `torch_early` | 958.0 | 0 | 0.0 | 15,308 | 0 |
| `torch_early-q4` | 1,205.4 | 0 | 0.0 | 15,308 | 0 |
| `torch_full` | 1,732.7 | 0 | 0.0 | 16,026 | 0 |
| `torch_gate` | 675.2 | 0 | 0.0 | 12,394 | 2,205 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_early` | 2 / 6 | 0.949 | 0.908 | 1.098 |
| `sym_early-q4` | 3 / 6 | 0.995 | 0.766 | 1.204 |
| `sym_full` | 3 / 6 | 1.001 | 0.966 | 1.022 |
| `sym_gate` | 1 / 6 | 0.926 | 0.844 | 1.114 |

## 4K–16K · first-token priority and residency

priority raw data (`runs/priority.jsonl`) · Per request (`priority-requests.csv`) · Per policy (`priority-results.csv`) · Each round has 6 requests and 78 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_early-q4` | 15.38 | 700.5 / 1,385.8 | 54.8 / 1,109.0 | 1,308.3 | 3,588.6 / 5,355.7 | 28,454.06 | 1,198.69 |
| `sym_hybrid` | 14.08 | 691.8 / 877.2 | 313.2 / 761.8 | 915.0 | 4,682.0 / 5,787.0 | 34,763.06 | 10.97 |
| `sym_priority-q4` | 16.59 | 584.6 / 738.2 | 39.2 / 1,074.3 | 1,484.6 | 3,589.6 / 5,644.5 | 30,204.98 | 1,198.97 |
| `torch_early-q4` | 16.07 | 693.2 / 1,466.1 | 40.2 / 1,075.7 | 1,415.7 | 3,290.6 / 4,446.3 | 28,454.06 | 1,198.69 |
| `torch_hybrid` | 15.15 | 655.6 / 866.3 | 286.4 / 728.9 | 827.5 | 4,151.0 / 5,257.9 | 34,763.06 | 10.97 |
| `torch_priority-q4` | 15.95 | 594.0 / 757.2 | 50.8 / 1,090.2 | 1,295.8 | 3,789.0 / 5,357.8 | 30,204.98 | 1,198.97 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_early-q4` | 22.0 | 21.0 | 0.0 | 0.0 | 411.6 / 1,307.7 | 48.45 | 11,462 |
| `sym_hybrid` | 20.0 | 0.0 | 1.0 | 57.0 | 289.1 / 700.4 | 54.33 | 13,013 |
| `sym_priority-q4` | 24.0 | 23.0 | 0.0 | 0.0 | 221.0 / 548.2 | 43.18 | 11,466 |
| `torch_early-q4` | 22.0 | 21.0 | 0.0 | 0.0 | 360.1 / 1,386.7 | 45.43 | 11,467 |
| `torch_hybrid` | 20.0 | 0.0 | 1.0 | 57.0 | 287.2 / 615.2 | 49.04 | 13,013 |
| `torch_priority-q4` | 24.0 | 23.0 | 0.0 | 0.0 | 228.5 / 571.5 | 45.83 | 11,466 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_early-q4` | 1,215.7 | 0 | 0.0 | 15,308 | 0 |
| `sym_hybrid` | 915.0 | 0 | 0.0 | 14,398 | 459 |
| `sym_priority-q4` | 1,175.5 | 0 | 0.0 | 12,998 | 1,844 |
| `torch_early-q4` | 1,377.9 | 0 | 0.0 | 15,308 | 0 |
| `torch_hybrid` | 827.5 | 0 | 0.0 | 14,398 | 459 |
| `torch_priority-q4` | 1,258.4 | 0 | 0.0 | 12,998 | 1,844 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_early-q4` | 2 / 6 | 0.888 | 0.805 | 1.151 |
| `sym_hybrid` | 1 / 6 | 0.904 | 0.826 | 1.053 |
| `sym_priority-q4` | 3 / 6 | 0.974 | 0.823 | 1.384 |

## 4K–16K · stop at EOS

natural raw data (`runs/natural.jsonl`) · Per request (`natural-requests.csv`) · Per policy (`natural-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_early` | 12.93 | 672.2 / 919.6 | 380.0 / 527.4 | 940.6 | 26,826.8 / 29,278.5 | 571,583.25 | 1,277.30 |
| `sym_early-q4` | 19.52 | 701.6 / 1,526.2 | 53.6 / 1,115.5 | 1,700.9 | 17,600.9 / 21,735.5 | 154,182.80 | 1,277.16 |
| `sym_gate` | 20.76 | 5,642.5 / 13,091.7 | 70.8 / 170.9 | 696.9 | 12,208.8 / 18,513.2 | 7,001.44 | 0.00 |
| `sym_hybrid` | 16.00 | 692.5 / 984.4 | 325.3 / 499.7 | 1,011.5 | 22,865.7 / 24,575.6 | 213,084.28 | 23.91 |
| `sym_priority-q4` | 18.20 | 611.0 / 761.0 | 57.9 / 1,136.6 | 1,802.3 | 18,399.1 / 21,198.8 | 154,783.83 | 1,276.88 |
| `torch_early` | 13.00 | 688.8 / 908.1 | 374.1 / 531.6 | 1,087.7 | 26,853.7 / 29,382.8 | 571,583.25 | 1,277.30 |
| `torch_early-q4` | 19.09 | 699.4 / 1,361.6 | 52.9 / 1,108.8 | 1,459.5 | 18,414.6 / 20,946.1 | 154,182.80 | 1,277.16 |
| `torch_gate` | 20.37 | 5,073.1 / 13,476.1 | 67.4 / 169.2 | 684.2 | 10,861.3 / 18,810.7 | 7,001.44 | 0.00 |
| `torch_hybrid` | 15.77 | 684.8 / 881.7 | 316.3 / 495.0 | 867.5 | 22,094.6 / 25,728.7 | 213,084.28 | 23.91 |
| `torch_priority-q4` | 20.24 | 582.3 / 730.6 | 49.0 / 1,055.3 | 1,489.2 | 16,903.0 / 20,644.9 | 154,783.83 | 1,276.88 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_early` | 391.0 | 373.0 | 0.0 | 0.0 | 299.9 / 791.1 | 74.37 | 12,402 |
| `sym_early-q4` | 105.0 | 99.0 | 0.0 | 0.0 | 454.5 / 1,447.7 | 47.87 | 12,402 |
| `sym_gate` | 4.0 | 0.0 | 0.0 | 387.0 | 5,509.0 / 12,826.2 | 44.41 | 11,365 |
| `sym_hybrid` | 112.0 | 0.0 | 2.0 | 281.0 | 293.7 / 785.7 | 59.17 | 13,048 |
| `sym_priority-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 230.8 / 575.5 | 51.66 | 12,402 |
| `torch_early` | 391.0 | 373.0 | 0.0 | 0.0 | 294.6 / 811.3 | 74.04 | 12,402 |
| `torch_early-q4` | 105.0 | 99.0 | 0.0 | 0.0 | 409.3 / 1,281.2 | 49.09 | 12,402 |
| `torch_gate` | 4.0 | 0.0 | 0.0 | 387.0 | 4,937.5 / 13,306.5 | 45.40 | 11,365 |
| `torch_hybrid` | 112.0 | 0.0 | 2.0 | 281.0 | 291.0 / 683.7 | 60.08 | 13,049 |
| `torch_priority-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 216.1 / 578.7 | 46.25 | 12,402 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_early` | 940.6 | 0 | 0.0 | 15,376 | 0 |
| `sym_early-q4` | 1,361.0 | 0 | 0.0 | 15,376 | 0 |
| `sym_gate` | 696.9 | 0 | 0.0 | 12,428 | 2,400 |
| `sym_hybrid` | 991.9 | 0 | 0.0 | 14,448 | 396 |
| `sym_priority-q4` | 1,473.1 | 0 | 0.0 | 15,376 | 0 |
| `torch_early` | 926.0 | 0 | 0.0 | 17,704 | 0 |
| `torch_early-q4` | 1,339.9 | 0 | 0.0 | 15,376 | 0 |
| `torch_gate` | 669.3 | 0 | 0.0 | 12,428 | 2,408 |
| `torch_hybrid` | 865.1 | 0 | 0.0 | 14,448 | 402 |
| `torch_priority-q4` | 1,382.4 | 0 | 0.0 | 15,376 | 0 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_early` | 3 / 6 | 0.996 | 0.972 | 1.040 |
| `sym_early-q4` | 3 / 6 | 1.032 | 0.854 | 1.208 |
| `sym_gate` | 4 / 6 | 1.007 | 0.817 | 1.107 |
| `sym_hybrid` | 3 / 6 | 0.997 | 0.914 | 1.108 |
| `sym_priority-q4` | 2 / 6 | 0.960 | 0.760 | 1.021 |

## 4K–16K · first-token priority with promotion

responsive raw data (`runs/responsive.jsonl`) · Per request (`responsive-requests.csv`) · Per policy (`responsive-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_front` | 15.93 | 525.3 / 733.9 | 320.2 / 504.8 | 1,619.2 | 22,942.5 / 25,741.0 | 216,609.19 | 24.19 |
| `sym_hybrid` | 15.41 | 683.6 / 975.8 | 328.3 / 511.9 | 922.6 | 23,581.7 / 25,641.8 | 213,084.28 | 23.91 |
| `sym_priority-q2` | 17.43 | 620.2 / 723.9 | 123.9 / 740.7 | 1,246.4 | 19,682.9 / 22,381.0 | 293,716.97 | 1,277.16 |
| `torch_front` | 16.23 | 515.1 / 722.4 | 314.5 / 471.6 | 1,592.3 | 21,941.4 / 24,753.2 | 216,609.19 | 24.19 |
| `torch_hybrid` | 16.30 | 698.4 / 893.9 | 311.7 / 480.3 | 953.7 | 22,258.6 / 23,699.2 | 213,084.28 | 23.91 |
| `torch_priority-q2` | 16.89 | 615.1 / 774.2 | 123.1 / 733.5 | 1,108.1 | 21,028.5 / 22,627.1 | 293,716.97 | 1,277.16 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_front` | 114.0 | 0.0 | 2.0 | 279.0 | 191.8 / 434.5 | 59.45 | 13,048 |
| `sym_hybrid` | 112.0 | 0.0 | 2.0 | 281.0 | 306.7 / 832.9 | 61.59 | 13,048 |
| `sym_priority-q2` | 201.0 | 192.0 | 0.0 | 0.0 | 226.2 / 563.2 | 54.16 | 12,402 |
| `torch_front` | 114.0 | 0.0 | 2.0 | 279.0 | 190.9 / 435.3 | 58.32 | 13,048 |
| `torch_hybrid` | 112.0 | 0.0 | 2.0 | 281.0 | 333.2 / 679.8 | 58.01 | 13,048 |
| `torch_priority-q2` | 201.0 | 192.0 | 0.0 | 0.0 | 246.4 / 568.3 | 55.97 | 12,402 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_front` | 1,619.2 | 0 | 0.0 | 13,804 | 1,045 |
| `sym_hybrid` | 922.6 | 0 | 0.0 | 14,448 | 401 |
| `sym_priority-q2` | 1,246.4 | 0 | 0.0 | 15,376 | 0 |
| `torch_front` | 1,592.3 | 0 | 0.0 | 13,804 | 1,045 |
| `torch_hybrid` | 953.0 | 0 | 0.0 | 14,448 | 401 |
| `torch_priority-q2` | 1,105.5 | 0 | 0.0 | 15,376 | 0 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_front` | 2 / 6 | 0.987 | 0.860 | 1.060 |
| `sym_hybrid` | 1 / 6 | 0.941 | 0.911 | 1.029 |
| `sym_priority-q2` | 3 / 6 | 1.009 | 0.973 | 1.111 |

## 4K–16K · first-token priority and limited graph coverage

livegraph raw data (`runs/livegraph.jsonl`) · Per request (`livegraph-requests.csv`) · Per policy (`livegraph-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_fixed-q4` | 15.07 | 722.2 / 897.9 | 66.7 / 1,266.3 | 1,717.6 | 21,369.5 / 25,637.9 | 154,783.83 | 1,276.88 |
| `sym_graph-q4` | 17.76 | 709.6 / 908.4 | 47.0 / 1,187.3 | 1,668.0 | 19,557.7 / 21,751.2 | 154,783.83 | 1,276.88 |
| `sym_priority-q4` | 15.76 | 707.7 / 887.2 | 64.1 / 1,261.7 | 1,657.7 | 22,056.2 / 24,909.4 | 154,783.83 | 1,276.88 |
| `torch_fixed-q4` | 15.25 | 713.2 / 919.9 | 68.6 / 1,283.9 | 1,714.8 | 23,670.3 / 25,341.6 | 154,783.83 | 1,276.88 |
| `torch_graph-q4` | 17.05 | 723.3 / 912.0 | 50.0 / 1,212.4 | 3,699.4 | 20,310.0 / 23,594.3 | 154,783.83 | 1,276.88 |
| `torch_priority-q4` | 15.69 | 692.2 / 866.1 | 65.6 / 1,262.7 | 2,750.1 | 22,581.7 / 25,927.7 | 154,783.83 | 1,276.88 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_fixed-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 288.7 / 648.0 | 62.85 | 14,753 |
| `sym_graph-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 259.9 / 642.4 | 53.00 | 14,753 |
| `sym_priority-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 287.4 / 652.3 | 59.97 | 14,753 |
| `torch_fixed-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 287.4 / 648.5 | 62.04 | 14,753 |
| `torch_graph-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 298.2 / 643.7 | 55.07 | 14,753 |
| `torch_priority-q4` | 106.0 | 101.0 | 0.0 | 0.0 | 298.9 / 627.2 | 60.33 | 14,753 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_fixed-q4` | 1,519.0 | 0 | 50,961.7 | 17,770 | 0 |
| `sym_graph-q4` | 1,228.5 | 144 | 50,961.7 | 17,770 | 0 |
| `sym_priority-q4` | 1,410.1 | 0 | 0.0 | 17,770 | 0 |
| `torch_fixed-q4` | 1,492.9 | 0 | 50,961.7 | 20,098 | 0 |
| `torch_graph-q4` | 1,240.0 | 144 | 50,961.7 | 20,098 | 0 |
| `torch_priority-q4` | 1,408.1 | 0 | 0.0 | 20,098 | 0 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_fixed-q4` | 3 / 6 | 1.011 | 0.933 | 1.179 |
| `sym_graph-q4` | 4 / 6 | 1.061 | 0.960 | 1.102 |
| `sym_priority-q4` | 5 / 6 | 1.030 | 0.909 | 1.099 |

## 16K · 4 requests · reassign space at EOS

eos16 raw data (`runs/eos16.jsonl`) · Per request (`eos16-requests.csv`) · Per policy (`eos16-results.csv`) · Each round has 4 requests and 279 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 4 of 4.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_elastic` | 19.24 | 240.7 / 385.5 | 186.6 / 317.9 | 439.9 | 13,827.6 / 16,414.9 | 221,793.61 | 19.58 |
| `sym_flow` | 10.25 | 241.5 / 388.1 | 379.1 / 413.2 | 480.3 | 25,946.7 / 27,331.6 | 651,646.97 | 56.11 |
| `sym_partition` | 17.37 | 241.3 / 386.2 | 197.2 / 338.6 | 443.0 | 14,943.5 / 17,842.7 | 259,104.92 | 21.82 |
| `torch_elastic` | 18.34 | 249.3 / 398.7 | 183.4 / 330.4 | 530.1 | 14,421.0 / 16,229.9 | 221,793.61 | 19.58 |
| `torch_flow` | 10.24 | 243.8 / 387.2 | 379.1 / 419.1 | 580.4 | 26,152.0 / 27,466.4 | 651,646.97 | 56.11 |
| `torch_partition` | 18.28 | 257.4 / 387.7 | 190.0 / 317.7 | 404.1 | 14,483.2 / 16,296.3 | 259,104.92 | 21.82 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_elastic` | 238.0 | 0.0 | 2.0 | 43.0 | 144.9 / 289.5 | 51.33 | 13,747 |
| `sym_flow` | 279.0 | 0.0 | 0.0 | 0.0 | 145.9 / 292.4 | 97.61 | 8,128 |
| `sym_partition` | 279.0 | 0.0 | 0.0 | 0.0 | 145.6 / 289.9 | 57.01 | 13,747 |
| `torch_elastic` | 238.0 | 0.0 | 2.0 | 43.0 | 153.8 / 302.7 | 53.93 | 13,747 |
| `torch_flow` | 279.0 | 0.0 | 0.0 | 0.0 | 144.5 / 291.5 | 97.64 | 8,128 |
| `torch_partition` | 279.0 | 0.0 | 0.0 | 0.0 | 145.0 / 291.5 | 54.10 | 13,747 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_elastic` | 379.6 | 0 | 0.0 | 13,950 | 899 |
| `sym_flow` | 389.4 | 0 | 0.0 | 8,142 | 6,881 |
| `sym_partition` | 359.9 | 0 | 0.0 | 13,950 | 899 |
| `torch_elastic` | 425.5 | 0 | 0.0 | 13,950 | 899 |
| `torch_flow` | 391.6 | 0 | 0.0 | 8,142 | 6,881 |
| `torch_partition` | 386.4 | 0 | 0.0 | 13,950 | 899 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_elastic` | 4 / 6 | 1.057 | 0.891 | 1.149 |
| `sym_flow` | 3 / 6 | 1.002 | 0.992 | 1.027 |
| `sym_partition` | 2 / 6 | 0.967 | 0.800 | 1.088 |

## 32K · 2 requests · reassign space at EOS

eos32 raw data (`runs/eos32.jsonl`) · Per request (`eos32-requests.csv`) · Per policy (`eos32-results.csv`) · Each round has 2 requests and 125 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 2 of 2.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_elastic` | 12.11 | 282.6 / 377.1 | 188.2 / 201.7 | 293.8 | 9,458.7 / 11,292.5 | 217,968.61 | 10.69 |
| `sym_flow` | 5.38 | 282.8 / 378.1 | 371.7 / 372.4 | 375.8 | 20,094.2 / 23,265.8 | 579,909.94 | 26.02 |
| `sym_partition` | 10.14 | 281.6 / 376.7 | 188.3 / 225.9 | 299.0 | 10,726.8 / 12,560.3 | 294,585.33 | 13.01 |
| `torch_elastic` | 11.75 | 282.4 / 377.3 | 188.1 / 218.5 | 323.6 | 9,696.0 / 11,178.1 | 217,968.61 | 10.69 |
| `torch_flow` | 5.38 | 282.3 / 376.8 | 371.7 / 375.4 | 379.1 | 20,110.3 / 23,325.9 | 579,909.94 | 26.02 |
| `torch_partition` | 10.37 | 282.7 / 378.1 | 188.1 / 201.1 | 291.1 | 10,606.1 / 12,446.9 | 294,585.33 | 13.01 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_elastic` | 92.0 | 0.0 | 1.0 | 34.0 | 94.2 / 189.0 | 80.87 | 13,012 |
| `sym_flow` | 125.0 | 0.0 | 0.0 | 0.0 | 94.2 / 189.3 | 186.00 | 8,513 |
| `sym_partition` | 125.0 | 0.0 | 0.0 | 0.0 | 93.5 / 188.5 | 97.12 | 13,012 |
| `torch_elastic` | 92.0 | 0.0 | 1.0 | 34.0 | 94.1 / 188.7 | 83.46 | 13,012 |
| `torch_flow` | 125.0 | 0.0 | 0.0 | 0.0 | 94.2 / 188.8 | 185.95 | 8,513 |
| `torch_partition` | 125.0 | 0.0 | 0.0 | 0.0 | 94.1 / 189.4 | 94.94 | 13,012 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_elastic` | 293.8 | 0 | 0.0 | 13,698 | 1,151 |
| `sym_flow` | 375.8 | 0 | 0.0 | 9,018 | 6,005 |
| `sym_partition` | 299.0 | 0 | 0.0 | 13,698 | 1,151 |
| `torch_elastic` | 292.7 | 0 | 0.0 | 13,698 | 1,151 |
| `torch_flow` | 374.5 | 0 | 0.0 | 9,018 | 6,005 |
| `torch_partition` | 283.4 | 0 | 0.0 | 13,698 | 1,151 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_elastic` | 3 / 6 | 1.023 | 0.890 | 1.113 |
| `sym_flow` | 2 / 6 | 1.000 | 0.998 | 1.003 |
| `sym_partition` | 1 / 6 | 0.977 | 0.961 | 1.026 |

## 64K · 1 request · run to EOS

eos64 raw data (`runs/eos64.jsonl`) · Per request (`eos64-requests.csv`) · Per policy (`eos64-results.csv`) · Each round has 1 request and 10 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 1 of 1.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_flow` | 2.72 | 371.2 / 381.3 | 367.1 / 375.9 | 375.9 | 3,677.1 / 3,764.0 | 92,429.16 | 5.62 |
| `sym_partition` | 4.91 | 372.2 / 373.7 | 184.7 / 185.5 | 185.9 | 2,034.7 / 2,043.5 | 50,833.76 | 2.81 |
| `torch_flow` | 2.73 | 371.4 / 373.7 | 366.1 / 368.3 | 368.4 | 3,666.3 / 3,668.6 | 92,429.16 | 5.62 |
| `torch_partition` | 4.92 | 371.7 / 373.2 | 184.7 / 185.3 | 185.4 | 2,034.3 / 2,040.3 | 50,833.76 | 2.81 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_flow` | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 367.31 | 9,284 |
| `sym_partition` | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 184.69 | 13,644 |
| `torch_flow` | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 366.07 | 9,284 |
| `torch_partition` | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 184.65 | 13,644 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_flow` | 375.9 | 0 | 0.0 | 9,312 | 5,711 |
| `sym_partition` | 185.9 | 0 | 0.0 | 13,936 | 913 |
| `torch_flow` | 368.4 | 0 | 0.0 | 9,312 | 5,711 |
| `torch_partition` | 185.3 | 0 | 0.0 | 13,936 | 917 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_flow` | 2 / 6 | 0.997 | 0.975 | 1.019 |
| `sym_partition` | 1 / 6 | 0.999 | 0.994 | 1.001 |

## 16K · EOS and switching interval · prototype

adapting16 raw data (`runs/adapting16.jsonl`) · Per request (`adapting16-requests.csv`) · Per policy (`adapting16-results.csv`) · Each round has 4 requests and 279 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 4 of 4.

Every Sym path here used the [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch).

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_outonly-q4` | 21.74 | 308.4 / 448.7 | 46.4 / 645.3 | 904.0 | 10,803.0 / 15,324.3 | 172,802.53 | 55.12 |
| `sym_ring-q4` | 29.43 | 305.9 / 447.6 | 29.8 / 453.0 | 826.2 | 8,924.2 / 10,564.9 | 172,802.53 | 55.12 |
| `sym_ring-q6` | 30.37 | 307.0 / 449.0 | 26.9 / 544.4 | 1,360.8 | 8,570.5 / 10,117.0 | 119,077.73 | 54.28 |
| `sym_tune-q6` | 25.98 | 306.8 / 449.2 | 30.2 / 397.9 | 631.9 | 9,778.7 / 11,114.5 | 219,634.03 | 55.69 |
| `torch_outonly-q4` | 19.69 | 307.7 / 450.1 | 60.1 / 720.3 | 1,058.1 | 13,179.4 / 15,449.6 | 172,802.53 | 55.12 |
| `torch_ring-q4` | 27.52 | 308.3 / 449.6 | 30.1 / 485.3 | 851.0 | 9,119.7 / 12,036.2 | 172,802.53 | 55.12 |
| `torch_ring-q6` | 29.75 | 309.2 / 448.0 | 27.1 / 496.8 | 1,238.0 | 8,501.9 / 9,852.3 | 119,077.73 | 54.28 |
| `torch_tune-q6` | 25.28 | 306.2 / 449.4 | 30.4 / 403.0 | 618.1 | 10,174.9 / 11,239.4 | 219,634.03 | 55.69 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_outonly-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 227.0 / 367.1 | 45.18 | 12,668 |
| `sym_ring-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 225.8 / 367.3 | 32.81 | 12,668 |
| `sym_ring-q6` | 51.0 | 49.0 | 0.0 | 0.0 | 226.8 / 368.3 | 31.75 | 12,668 |
| `sym_tune-q6` | 94.0 | 92.0 | 0.0 | 0.0 | 225.9 / 368.3 | 37.39 | 12,668 |
| `torch_outonly-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 226.4 / 368.2 | 49.88 | 12,668 |
| `torch_ring-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 227.5 / 368.2 | 35.23 | 12,668 |
| `torch_ring-q6` | 51.0 | 49.0 | 0.0 | 0.0 | 228.1 / 367.9 | 32.44 | 12,668 |
| `torch_tune-q6` | 94.0 | 92.0 | 0.0 | 0.0 | 225.9 / 367.7 | 38.49 | 12,668 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_outonly-q4` | 588.7 | 0 | 0.0 | 12,730 | 929 |
| `sym_ring-q4` | 310.3 | 144 | 0.0 | 12,730 | 925 |
| `sym_ring-q6` | 408.4 | 144 | 0.0 | 12,730 | 918 |
| `sym_tune-q6` | 408.7 | 144 | 0.0 | 12,730 | 925 |
| `torch_outonly-q4` | 752.9 | 0 | 0.0 | 12,730 | 929 |
| `torch_ring-q4` | 310.2 | 144 | 0.0 | 12,730 | 925 |
| `torch_ring-q6` | 409.3 | 144 | 0.0 | 12,730 | 925 |
| `torch_tune-q6` | 407.5 | 144 | 0.0 | 12,730 | 929 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_outonly-q4` | 4 / 6 | 1.094 | 0.844 | 1.471 |
| `sym_ring-q4` | 4 / 6 | 1.050 | 0.900 | 1.301 |
| `sym_ring-q6` | 3 / 6 | 0.970 | 0.873 | 1.162 |
| `sym_tune-q6` | 4 / 6 | 1.025 | 0.941 | 1.108 |

## 4K–16K · priority for delayed decodes

fairness raw data (`runs/fairness.jsonl`) · Per request (`fairness-requests.csv`) · Per policy (`fairness-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_fair` | 16.98 | 594.3 / 719.8 | 295.5 / 475.0 | 941.7 | 21,280.8 / 24,015.8 | 213,084.28 | 23.91 |
| `sym_front` | 17.21 | 467.3 / 685.2 | 300.9 / 457.3 | 1,569.6 | 21,009.5 / 23,676.2 | 216,609.19 | 24.19 |
| `sym_hybrid` | 16.15 | 642.1 / 930.0 | 311.7 / 498.6 | 907.6 | 22,364.1 / 23,871.3 | 213,084.28 | 23.91 |
| `torch_fair` | 17.10 | 592.6 / 715.5 | 292.1 / 449.0 | 986.4 | 20,753.9 / 22,713.7 | 213,084.28 | 23.91 |
| `torch_front` | 15.80 | 465.7 / 699.9 | 317.8 / 493.4 | 1,560.8 | 22,410.3 / 24,455.3 | 216,609.19 | 24.19 |
| `torch_hybrid` | 16.73 | 648.3 / 867.1 | 302.6 / 491.4 | 927.9 | 21,807.0 / 24,821.9 | 213,084.28 | 23.91 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_fair` | 112.0 | 0.0 | 2.0 | 281.0 | 218.2 / 527.4 | 55.75 | 13,048 |
| `sym_front` | 114.0 | 0.0 | 2.0 | 279.0 | 142.1 / 402.0 | 54.97 | 13,048 |
| `sym_hybrid` | 112.0 | 0.0 | 2.0 | 281.0 | 284.9 / 692.1 | 58.64 | 13,048 |
| `torch_fair` | 112.0 | 0.0 | 2.0 | 281.0 | 195.5 / 487.7 | 55.36 | 13,048 |
| `torch_front` | 114.0 | 0.0 | 2.0 | 279.0 | 156.0 / 429.9 | 60.18 | 13,048 |
| `torch_hybrid` | 112.0 | 0.0 | 2.0 | 281.0 | 255.7 / 621.5 | 56.57 | 13,049 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_fair` | 941.7 | 0 | 0.0 | 13,804 | 1,045 |
| `sym_front` | 1,569.6 | 0 | 0.0 | 13,804 | 1,045 |
| `sym_hybrid` | 907.6 | 0 | 0.0 | 14,448 | 394 |
| `torch_fair` | 981.9 | 0 | 0.0 | 13,804 | 1,045 |
| `torch_front` | 1,560.8 | 0 | 0.0 | 13,804 | 1,045 |
| `torch_hybrid` | 829.6 | 0 | 0.0 | 14,448 | 401 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_fair` | 2 / 6 | 0.977 | 0.887 | 1.062 |
| `sym_front` | 5 / 6 | 1.083 | 0.948 | 1.162 |
| `sym_hybrid` | 2 / 6 | 0.976 | 0.933 | 1.102 |

## 4K–16K · fixed buffers by length · prototype

mixedslots raw data (`runs/mixedslots.jsonl`) · Per request (`mixedslots-requests.csv`) · Per policy (`mixedslots-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

Every Sym path here used the [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch).

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_bank-q2` | 20.59 | 556.4 / 698.9 | 117.9 / 609.1 | 1,093.0 | 16,654.5 / 18,008.6 | 293,109.47 | 1,277.02 |
| `sym_bank-q4` | 23.54 | 548.5 / 722.6 | 28.8 / 950.4 | 1,346.7 | 13,492.6 / 16,384.5 | 154,178.58 | 1,276.73 |
| `sym_home-q4` | 19.93 | 565.2 / 710.6 | 51.7 / 1,129.5 | 1,612.6 | 17,648.8 / 21,377.0 | 154,178.58 | 1,276.73 |
| `sym_shift-q4` | 20.85 | 570.5 / 737.4 | 68.8 / 704.2 | 3,061.4 | 16,153.0 / 21,246.5 | 243,696.94 | 1,277.02 |
| `torch_bank-q2` | 21.38 | 587.3 / 724.4 | 117.3 / 604.1 | 1,118.6 | 16,307.8 / 18,203.8 | 293,109.47 | 1,277.02 |
| `torch_bank-q4` | 23.24 | 560.9 / 725.4 | 29.8 / 950.2 | 1,504.0 | 14,473.7 / 16,738.9 | 154,178.58 | 1,276.73 |
| `torch_home-q4` | 19.88 | 545.2 / 701.4 | 50.2 / 1,070.9 | 1,576.0 | 17,736.2 / 20,388.7 | 154,178.58 | 1,276.73 |
| `torch_shift-q4` | 23.47 | 564.5 / 717.6 | 48.9 / 573.6 | 1,094.8 | 14,244.0 / 16,305.8 | 243,696.94 | 1,277.02 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_bank-q2` | 200.0 | 188.0 | 0.0 | 0.0 | 184.4 / 538.6 | 45.10 | 13,041 |
| `sym_bank-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 191.3 / 548.1 | 38.84 | 13,041 |
| `sym_home-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 192.7 / 559.4 | 46.71 | 13,041 |
| `sym_shift-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 204.7 / 547.9 | 44.45 | 13,041 |
| `torch_bank-q2` | 200.0 | 188.0 | 0.0 | 0.0 | 200.7 / 546.7 | 43.12 | 13,041 |
| `torch_bank-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 207.4 / 554.5 | 39.51 | 13,041 |
| `torch_home-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 188.9 / 528.3 | 46.84 | 13,041 |
| `torch_shift-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 200.4 / 548.6 | 39.07 | 13,041 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_bank-q2` | 1,046.2 | 144 | 0.0 | 13,714 | 0 |
| `sym_bank-q4` | 1,101.5 | 144 | 0.0 | 13,714 | 0 |
| `sym_home-q4` | 1,399.8 | 0 | 0.0 | 13,714 | 0 |
| `sym_shift-q4` | 1,104.2 | 144 | 0.0 | 13,714 | 0 |
| `torch_bank-q2` | 1,069.8 | 144 | 0.0 | 13,714 | 0 |
| `torch_bank-q4` | 1,089.5 | 144 | 0.0 | 13,714 | 0 |
| `torch_home-q4` | 1,447.6 | 0 | 0.0 | 13,714 | 0 |
| `torch_shift-q4` | 1,062.8 | 144 | 0.0 | 13,714 | 0 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_bank-q2` | 2 / 6 | 0.960 | 0.925 | 1.066 |
| `sym_bank-q4` | 4 / 6 | 1.067 | 0.827 | 1.168 |
| `sym_home-q4` | 3 / 6 | 0.989 | 0.835 | 1.163 |
| `sym_shift-q4` | 0 / 6 | 0.883 | 0.748 | 0.980 |

## 16K · reassign space at EOS · 12 more rounds

paireos16 raw data (`runs/paireos16.jsonl`) · Per request (`paireos16-requests.csv`) · Per policy (`paireos16-results.csv`) · Each round has 4 requests and 279 output tokens in total. Each path ran for 12 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 4 of 4.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_elastic` | 17.48 | 248.7 / 388.6 | 193.8 / 338.3 | 510.0 | 14,188.2 / 17,257.5 | 221,793.61 | 19.58 |
| `sym_partition` | 17.56 | 235.7 / 380.7 | 193.4 / 332.8 | 475.3 | 14,717.3 / 17,142.2 | 259,104.92 | 21.82 |
| `torch_elastic` | 19.01 | 235.4 / 380.7 | 185.6 / 325.8 | 507.7 | 13,975.7 / 15,909.0 | 221,793.61 | 19.58 |
| `torch_partition` | 18.11 | 236.7 / 380.8 | 192.5 / 326.5 | 513.5 | 14,373.6 / 17,134.2 | 259,104.92 | 21.82 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_elastic` | 238.0 | 0.0 | 2.0 | 43.0 | 156.0 / 294.0 | 56.64 | 13,747 |
| `sym_partition` | 279.0 | 0.0 | 0.0 | 0.0 | 141.7 / 285.8 | 56.40 | 13,747 |
| `torch_elastic` | 238.0 | 0.0 | 2.0 | 43.0 | 141.4 / 284.9 | 52.02 | 13,747 |
| `torch_partition` | 279.0 | 0.0 | 0.0 | 0.0 | 143.5 / 285.0 | 54.63 | 13,747 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_elastic` | 375.8 | 0 | 0.0 | 13,950 | 934 |
| `sym_partition` | 359.0 | 0 | 0.0 | 13,950 | 934 |
| `torch_elastic` | 358.8 | 0 | 0.0 | 13,950 | 938 |
| `torch_partition` | 378.4 | 0 | 0.0 | 13,950 | 927 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_elastic` | 5 / 12 | 0.962 | 0.776 | 1.262 |
| `sym_partition` | 5 / 12 | 0.951 | 0.808 | 1.272 |

## 64K · second document · run to EOS

eos64b raw data (`runs/eos64b.jsonl`) · Per request (`eos64b-requests.csv`) · Per policy (`eos64b-results.csv`) · Each round has 1 request and 62 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 1 of 1.

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_flow` | 2.75 | 370.5 / 371.2 | 365.0 / 366.2 | 370.4 | 22,507.1 / 22,630.7 | 573,310.12 | 12.94 |
| `sym_partition` | 5.35 | 370.1 / 370.8 | 184.0 / 184.9 | 186.4 | 11,594.6 / 11,602.4 | 291,274.24 | 6.47 |
| `torch_flow` | 2.76 | 369.0 / 370.9 | 364.2 / 369.8 | 370.7 | 22,502.5 / 22,804.8 | 573,310.12 | 12.94 |
| `torch_partition` | 5.37 | 368.6 / 371.0 | 183.4 / 184.2 | 184.8 | 11,538.4 / 11,575.4 | 291,274.24 | 6.47 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_flow` | 62.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 362.88 | 9,284 |
| `sym_partition` | 62.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 184.00 | 13,644 |
| `torch_flow` | 62.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 362.96 | 9,284 |
| `torch_partition` | 62.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 183.13 | 13,644 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_flow` | 365.9 | 0 | 0.0 | 9,312 | 5,711 |
| `sym_partition` | 183.9 | 0 | 0.0 | 13,936 | 838 |
| `torch_flow` | 365.7 | 0 | 0.0 | 9,312 | 5,711 |
| `torch_partition` | 184.1 | 0 | 0.0 | 13,936 | 849 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_flow` | 3 / 6 | 0.999 | 0.994 | 1.020 |
| `sym_partition` | 1 / 6 | 0.995 | 0.987 | 1.012 |

## 16K · 72 graphs with prefetch · prototype

bank16 raw data (`runs/bank16.jsonl`) · Per request (`bank16-requests.csv`) · Per policy (`bank16-results.csv`) · Each round has 4 requests and 279 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 4 of 4.

Every Sym path here used the [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch).

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_fold-q4` | 35.60 | 322.4 / 475.7 | 22.0 / 336.7 | 342.8 | 7,190.1 / 8,018.2 | 172,802.53 | 55.12 |
| `sym_fold-q6` | 39.70 | 320.1 / 476.3 | 21.4 / 431.4 | 448.2 | 6,418.9 / 7,096.5 | 119,077.73 | 54.28 |
| `sym_unroll-q4` | 20.53 | 321.3 / 474.9 | 46.0 / 646.3 | 1,107.8 | 12,531.7 / 14,951.3 | 172,802.53 | 55.12 |
| `sym_wait-q4` | 21.27 | 415.0 / 668.3 | 20.3 / 629.7 | 632.6 | 12,237.0 / 13,167.6 | 172,802.53 | 55.12 |
| `torch_fold-q4` | 36.01 | 321.2 / 475.0 | 21.9 / 336.6 | 451.9 | 7,238.8 / 7,894.0 | 172,802.53 | 55.12 |
| `torch_fold-q6` | 38.98 | 322.3 / 476.0 | 21.6 / 438.3 | 448.8 | 6,394.2 / 7,221.7 | 119,077.73 | 54.28 |
| `torch_unroll-q4` | 19.28 | 322.8 / 475.1 | 62.5 / 783.3 | 1,221.7 | 13,664.1 / 16,430.6 | 172,802.53 | 55.12 |
| `torch_wait-q4` | 21.82 | 408.0 / 666.6 | 20.3 / 629.2 | 633.2 | 12,105.0 / 12,874.8 | 172,802.53 | 55.12 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_fold-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 232.1 / 384.4 | 26.74 | 12,659 |
| `sym_fold-q6` | 51.0 | 49.0 | 0.0 | 0.0 | 230.2 / 385.6 | 23.81 | 12,659 |
| `sym_unroll-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 231.0 / 384.2 | 47.67 | 12,659 |
| `sym_wait-q4` | 74.0 | 0.0 | 0.0 | 0.0 | 249.6 / 501.7 | 45.28 | 12,655 |
| `torch_fold-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 231.4 / 384.9 | 26.42 | 12,659 |
| `torch_fold-q6` | 51.0 | 49.0 | 0.0 | 0.0 | 232.3 / 384.7 | 24.28 | 12,659 |
| `torch_unroll-q4` | 74.0 | 73.0 | 0.0 | 0.0 | 232.2 / 384.3 | 50.89 | 12,659 |
| `torch_wait-q4` | 74.0 | 0.0 | 0.0 | 0.0 | 245.0 / 500.8 | 44.07 | 12,655 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_fold-q4` | 342.3 | 261 | 169,824.2 | 12,708 | 858 |
| `sym_fold-q6` | 448.2 | 261 | 113,991.6 | 12,708 | 785 |
| `sym_unroll-q4` | 648.8 | 0 | 169,824.2 | 12,708 | 836 |
| `sym_wait-q4` | 630.6 | 261 | 0.0 | 12,708 | 774 |
| `torch_fold-q4` | 342.7 | 261 | 169,824.2 | 12,708 | 774 |
| `torch_fold-q6` | 448.4 | 261 | 113,991.6 | 12,708 | 759 |
| `torch_unroll-q4` | 792.9 | 0 | 169,824.2 | 12,708 | 774 |
| `torch_wait-q4` | 630.6 | 261 | 0.0 | 12,708 | 872 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_fold-q4` | 4 / 6 | 1.004 | 0.951 | 1.041 |
| `sym_fold-q6` | 4 / 6 | 1.025 | 0.973 | 1.046 |
| `sym_unroll-q4` | 4 / 6 | 1.063 | 0.919 | 1.436 |
| `sym_wait-q4` | 0 / 6 | 0.978 | 0.958 | 0.998 |

## 4K–16K · misses and buffer reuse · prototype

mixedown raw data (`runs/mixedown.jsonl`) · Per request (`mixedown-requests.csv`) · Per policy (`mixedown-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

Every Sym path here used the [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch).

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_adaptive-q4` | 23.60 | 552.0 / 692.6 | 47.5 / 657.8 | 1,472.4 | 14,911.2 / 16,498.3 | 206,516.39 | 1,277.02 |
| `sym_bank-q4` | 23.48 | 570.4 / 733.1 | 29.5 / 931.9 | 1,302.0 | 14,227.6 / 16,318.5 | 154,178.58 | 1,276.73 |
| `sym_cached-q2` | 21.03 | 534.0 / 697.9 | 110.7 / 677.5 | 1,468.7 | 16,573.9 / 18,840.6 | 255,928.92 | 1,277.02 |
| `sym_cached-q4` | 23.17 | 569.3 / 754.5 | 29.4 / 1,006.6 | 1,554.5 | 14,352.2 / 18,169.0 | 135,892.27 | 1,276.73 |
| `sym_fill-q4` | 23.03 | 591.5 / 752.8 | 30.7 / 1,004.1 | 1,807.1 | 14,635.0 / 16,861.5 | 154,178.58 | 1,276.73 |
| `sym_shift-q4` | 21.21 | 590.5 / 745.7 | 65.0 / 661.0 | 1,137.6 | 16,021.0 / 17,397.0 | 243,696.94 | 1,277.02 |
| `torch_adaptive-q4` | 22.78 | 567.2 / 709.4 | 55.8 / 643.9 | 1,504.5 | 15,650.4 / 16,688.3 | 206,516.39 | 1,277.02 |
| `torch_bank-q4` | 23.35 | 561.4 / 699.8 | 29.0 / 969.3 | 1,718.5 | 14,725.3 / 15,996.4 | 154,178.58 | 1,276.73 |
| `torch_cached-q2` | 21.67 | 550.8 / 696.4 | 100.2 / 606.1 | 1,491.7 | 16,453.7 / 17,556.7 | 255,928.92 | 1,277.02 |
| `torch_cached-q4` | 23.75 | 544.3 / 709.6 | 29.1 / 1,000.4 | 1,621.2 | 14,348.6 / 17,102.0 | 135,892.27 | 1,276.73 |
| `torch_fill-q4` | 23.68 | 563.9 / 719.3 | 29.5 / 964.3 | 1,522.2 | 14,469.8 / 16,167.1 | 154,178.58 | 1,276.73 |
| `torch_shift-q4` | 22.27 | 543.9 / 694.5 | 62.3 / 611.7 | 1,078.1 | 15,165.0 / 17,015.2 | 243,696.94 | 1,277.02 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_adaptive-q4` | 139.0 | 135.0 | 0.0 | 0.0 | 193.5 / 434.8 | 38.80 | 12,168 |
| `sym_bank-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 218.0 / 548.0 | 38.99 | 13,041 |
| `sym_cached-q2` | 175.0 | 171.0 | 0.0 | 0.0 | 181.0 / 443.1 | 44.09 | 12,168 |
| `sym_cached-q4` | 93.0 | 90.0 | 0.0 | 0.0 | 214.5 / 471.5 | 39.54 | 12,168 |
| `sym_fill-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 218.7 / 533.9 | 39.83 | 12,168 |
| `sym_shift-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 218.5 / 558.4 | 43.58 | 13,041 |
| `torch_adaptive-q4` | 139.0 | 135.0 | 0.0 | 0.0 | 213.5 / 461.8 | 40.38 | 12,168 |
| `torch_bank-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 190.3 / 533.0 | 39.27 | 13,041 |
| `torch_cached-q2` | 175.0 | 171.0 | 0.0 | 0.0 | 195.8 / 438.7 | 42.68 | 12,168 |
| `torch_cached-q4` | 93.0 | 90.0 | 0.0 | 0.0 | 190.0 / 441.1 | 38.47 | 12,168 |
| `torch_fill-q4` | 105.0 | 98.0 | 0.0 | 0.0 | 195.6 / 562.0 | 38.75 | 12,168 |
| `torch_shift-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 195.8 / 540.0 | 41.38 | 13,041 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_adaptive-q4` | 1,472.4 | 144 | 0.0 | 12,690 | 801 |
| `sym_bank-q4` | 1,104.2 | 144 | 0.0 | 13,714 | 0 |
| `sym_cached-q2` | 1,468.7 | 144 | 0.0 | 12,690 | 890 |
| `sym_cached-q4` | 1,552.6 | 144 | 0.0 | 12,690 | 812 |
| `sym_fill-q4` | 1,123.5 | 144 | 0.0 | 12,690 | 803 |
| `sym_shift-q4` | 1,111.0 | 144 | 0.0 | 13,714 | 0 |
| `torch_adaptive-q4` | 1,504.5 | 144 | 0.0 | 12,690 | 801 |
| `torch_bank-q4` | 1,082.1 | 144 | 0.0 | 13,714 | 0 |
| `torch_cached-q2` | 1,491.7 | 144 | 0.0 | 12,690 | 777 |
| `torch_cached-q4` | 1,505.7 | 144 | 0.0 | 12,690 | 863 |
| `torch_fill-q4` | 1,075.4 | 144 | 0.0 | 12,690 | 800 |
| `torch_shift-q4` | 1,052.8 | 144 | 0.0 | 13,714 | 0 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_adaptive-q4` | 4 / 6 | 1.052 | 0.949 | 1.105 |
| `sym_bank-q4` | 3 / 6 | 1.001 | 0.939 | 1.103 |
| `sym_cached-q2` | 1 / 6 | 0.972 | 0.924 | 1.013 |
| `sym_cached-q4` | 2 / 6 | 0.975 | 0.847 | 1.166 |
| `sym_fill-q4` | 2 / 6 | 0.966 | 0.882 | 1.095 |
| `sym_shift-q4` | 1 / 6 | 0.962 | 0.901 | 1.008 |

## 4K–16K · host instrumentation · prototype

phaseprobe raw data (`runs/phaseprobe.jsonl`) · Per request (`phaseprobe-requests.csv`) · Per policy (`phaseprobe-results.csv`) · Each round has 6 requests and 393 output tokens in total. Each path ran for 6 rounds. Transfer totals cover the entire trial. Times are in ms.

Generation stopped at EOS or 128 tokens. Requests reaching EOS numbered 6 of 6.

This separate run enabled [host probes](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/host-probe.csv). The primary performance sample excludes it.

Every Sym path here used the [experimental output-buffer patch](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/slot_restore.patch).

| Policy | Tokens/s | TTFT p50 / p95 | ITL p50 / p95 | Longest gap p95 | Completion p50 / p95 | Read MiB | Write MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_adaptive-q4` | 24.08 | 579.3 / 760.5 | 49.0 / 616.4 | 1,558.4 | 14,518.0 / 17,341.0 | 206,516.39 | 1,277.02 |
| `sym_bound-q4` | 22.13 | 570.1 / 717.9 | 62.9 / 635.3 | 1,118.0 | 15,212.4 / 18,104.7 | 243,696.94 | 1,277.02 |
| `sym_shift-q4` | 22.61 | 565.6 / 719.1 | 58.5 / 626.5 | 1,122.4 | 15,110.9 / 17,128.0 | 243,696.94 | 1,277.02 |
| `torch_adaptive-q4` | 23.15 | 574.2 / 723.3 | 47.7 / 656.7 | 1,506.5 | 14,722.7 / 17,343.4 | 206,516.39 | 1,277.02 |
| `torch_bound-q4` | 21.53 | 565.3 / 726.4 | 67.0 / 708.0 | 1,105.7 | 15,830.3 / 17,999.4 | 243,696.94 | 1,277.02 |
| `torch_shift-q4` | 22.09 | 551.9 / 707.1 | 63.5 / 635.6 | 1,118.1 | 15,258.6 / 17,632.1 | 243,696.94 | 1,277.02 |

| Policy | Restore turns | Prefetched | Promoted | Resident decode tokens | Queue p50 / p95 | Decode ms/token | Peak MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `sym_adaptive-q4` | 139.0 | 135.0 | 0.0 | 0.0 | 214.9 / 477.0 | 37.89 | 12,168 |
| `sym_bound-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 209.2 / 537.2 | 41.67 | 12,168 |
| `sym_shift-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 215.2 / 541.0 | 40.60 | 13,041 |
| `torch_adaptive-q4` | 139.0 | 135.0 | 0.0 | 0.0 | 199.6 / 477.7 | 39.62 | 12,168 |
| `torch_bound-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 204.1 / 556.9 | 42.81 | 12,168 |
| `torch_shift-q4` | 164.0 | 152.0 | 0.0 | 0.0 | 184.7 / 535.7 | 41.75 | 13,041 |

| Policy | First gap p95 | Graph replays | Extra staging MiB | Peak reserved MiB | Minimum free MiB at end |
|:---|---:|---:|---:|---:|---:|
| `sym_adaptive-q4` | 1,558.4 | 144 | 0.0 | 12,690 | 812 |
| `sym_bound-q4` | 1,089.0 | 144 | 0.0 | 12,690 | 801 |
| `sym_shift-q4` | 1,093.7 | 144 | 0.0 | 13,714 | 0 |
| `torch_adaptive-q4` | 1,506.5 | 144 | 0.0 | 12,690 | 691 |
| `torch_bound-q4` | 1,078.6 | 144 | 0.0 | 12,690 | 899 |
| `torch_shift-q4` | 1,092.3 | 144 | 0.0 | 13,714 | 0 |

| Policy | Sym wins | Ratio p50 | Minimum | Maximum |
|:---|---:|---:|---:|---:|
| `sym_adaptive-q4` | 4 / 6 | 1.021 | 0.879 | 1.120 |
| `sym_bound-q4` | 4 / 6 | 1.020 | 0.980 | 1.066 |
| `sym_shift-q4` | 4 / 6 | 1.020 | 0.951 | 1.130 |

## CUDA Graph setup cost

Setup and validation include capture. One replay decodes the entire batch. The estimated break-even count divides setup and validation time by the difference in median trial times and rounds up. It is omitted if both paths share the graphs or replay saves no time. [Details](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/qwen-serving-issue302-2026-12-14-v2/graph-costs.csv)

| Run | Before | After | Graphs | Capture ms | Setup and checks ms | Replays per trial | Break-even trials |
|:---|---:|---:|---:|---:|---:|---:|---:|
| graph8 | `sym_fixed-q4` | `sym_graph-q4` | 16 | 439.9 | 1,043.9 | 64.0 | 1 |
| graph8 | `torch_fixed-q4` | `torch_graph-q4` | 16 | 439.9 | 1,043.9 | 64.0 | 1 |
| direct8 | `torch_plain-q4` | `torch_direct-q4` | 32 | 867.4 | 2,134.6 | 64.0 | 2 |
| hold16 | `sym_held` | `sym_heldgraph` | 16 | 473.3 | 1,297.1 | 16.0 | 3 |
| hold16 | `torch_held` | `torch_heldgraph` | 16 | 473.3 | 1,297.1 | 16.0 | 3 |
| slots8 | `sym_stage` | `sym_into` | 32 | 869.2 | 2,083.7 | 64.0 | — |
| slots8 | `torch_stage` | `torch_into` | 32 | 869.2 | 2,083.7 | 64.0 | — |
| slots8 | `sym_stage-q4` | `sym_into-q4` | 32 | 869.2 | 2,083.7 | 64.0 | — |
| slots8 | `torch_stage-q4` | `torch_into-q4` | 32 | 869.2 | 2,083.7 | 64.0 | — |
| slots16 | `sym_stage` | `sym_into` | 32 | 872.6 | 2,534.8 | 64.0 | — |
| slots16 | `torch_stage` | `torch_into` | 32 | 872.6 | 2,534.8 | 64.0 | — |
| slots16 | `sym_stage-q4` | `sym_into-q4` | 32 | 872.6 | 2,534.8 | 64.0 | — |
| slots16 | `torch_stage-q4` | `torch_into-q4` | 32 | 872.6 | 2,534.8 | 64.0 | — |
| slotsbatch16 | `sym_rawout-q8` | `sym_single-q8` | 16 | 422.7 | 1,584.9 | 32.0 | 3 |
| slotsbatch16 | `torch_rawout-q8` | `torch_single-q8` | 16 | 422.7 | 1,584.9 | 32.0 | 3 |
| slots16r | `sym_stage` | `sym_into` | 32 | 893.1 | 2,525.3 | 64.0 | — |
| slots16r | `torch_stage` | `torch_into` | 32 | 893.1 | 2,525.3 | 64.0 | — |
| slots16r | `sym_stage-q4` | `sym_into-q4` | 32 | 893.1 | 2,525.3 | 64.0 | — |
| slots16r | `torch_stage-q4` | `torch_into-q4` | 32 | 893.1 | 2,525.3 | 64.0 | — |
| graph16 | `sym_fixed-q4` | `sym_graph-q4` | 16 | 455.8 | 1,287.9 | 64.0 | 1 |
| graph16 | `torch_fixed-q4` | `torch_graph-q4` | 16 | 455.8 | 1,287.9 | 64.0 | 1 |
| direct16 | `torch_plain-q4` | `torch_direct-q4` | 32 | 886.2 | 2,565.9 | 64.0 | 2 |
| livegraph | `sym_priority-q4` | `sym_graph-q4` | 72 | 2,060.8 | 4,707.8 | 144.0 | 2 |
| livegraph | `torch_priority-q4` | `torch_graph-q4` | 72 | 2,060.8 | 4,707.8 | 144.0 | 3 |
| livegraph | `sym_fixed-q4` | `sym_graph-q4` | 72 | 2,060.8 | 4,707.8 | 144.0 | 2 |
| livegraph | `torch_fixed-q4` | `torch_graph-q4` | 72 | 2,060.8 | 4,707.8 | 144.0 | 2 |
| adapting16 | `sym_outonly-q4` | `sym_ring-q4` | 72 | 1,958.7 | 4,474.6 | 144.0 | 2 |
| adapting16 | `torch_outonly-q4` | `torch_ring-q4` | 72 | 1,958.7 | 4,474.6 | 144.0 | 2 |
| adapting16 | `sym_outonly-q4` | `sym_tune-q6` | 72 | 1,958.7 | 4,474.6 | 144.0 | 3 |
| adapting16 | `torch_outonly-q4` | `torch_tune-q6` | 72 | 1,958.7 | 4,474.6 | 144.0 | 2 |
| mixedslots | `sym_home-q4` | `sym_bank-q4` | 72 | 1,845.7 | 4,546.7 | 144.0 | 2 |
| mixedslots | `torch_home-q4` | `torch_bank-q4` | 72 | 1,845.7 | 4,546.7 | 144.0 | 2 |
| bank16 | `sym_unroll-q4` | `sym_fold-q4` | 72 | 1,997.2 | 4,325.6 | 261.0 | 1 |
| bank16 | `torch_unroll-q4` | `torch_fold-q4` | 72 | 1,997.2 | 4,325.6 | 261.0 | 1 |

## CUDA traces

Each row aggregates GPU activities attributed to the CPU range that issued them. Times are in ms. The main performance sample excludes these instrumented trials. Kernels can overlap transfers.

### trace8

Nsight Systems CUDA and NVTX events (`runs/trace8.sqlite`) · CUDA copies (`trace8-copies.csv`) · Kernels (`trace8-kernels.csv`) · Stages (`trace8-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sym_bind` | first | 2 | 2 | 91.260 | 93.260 | 0.000 | 0.000 | 100.235 |
| `sym_bind` | decode | 8 | 6 | 366.609 | 279.818 | 0.000 | 0.000 | 189.328 |
| `torch_full` | first | 2 | 2 | 91.284 | 93.266 | 0.000 | 12.084 | 100.379 |
| `torch_full` | decode | 8 | 6 | 366.584 | 279.815 | 0.000 | 48.605 | 168.143 |
| `sym_full` | first | 2 | 2 | 91.239 | 93.271 | 0.000 | 12.088 | 101.401 |
| `sym_full` | decode | 8 | 6 | 366.643 | 279.879 | 0.000 | 50.789 | 167.594 |
| `sym_delta` | first | 2 | 2 | 91.240 | 0.362 | 0.000 | 0.000 | 99.661 |
| `sym_delta` | decode | 16 | 6 | 366.687 | 0.042 | 0.000 | 0.000 | 189.377 |
| `sym_pipe` | first | 2 | 2 | 91.733 | 0.362 | 0.000 | 0.000 | 86.141 |
| `sym_pipe` | decode | 16 | 6 | 414.009 | 0.042 | 156.276 | 0.000 | 195.944 |
| `torch_pipe` | first | 2 | 2 | 91.681 | 0.362 | 0.000 | 0.000 | 86.764 |
| `torch_pipe` | decode | 16 | 6 | 414.591 | 0.042 | 151.506 | 0.000 | 196.552 |
| `sym_slab` | first | 2 | 2 | 91.681 | 0.362 | 0.000 | 0.000 | 86.298 |
| `sym_slab` | decode | 16 | 6 | 368.283 | 0.041 | 0.000 | 0.000 | 146.316 |

### boundary16

Nsight Systems CUDA and NVTX events (`runs/boundary16.sqlite`) · CUDA copies (`boundary16-copies.csv`) · Kernels (`boundary16-kernels.csv`) · Stages (`boundary16-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sym_full` | first | 2 | 2 | 183.154 | 186.814 | 0.000 | 25.350 | 164.557 |
| `sym_full` | decode | 32 | 30 | 3,096.162 | 2,946.121 | 0.000 | 1,352.792 | 881.858 |

### boundary16r

Nsight Systems CUDA and NVTX events (`runs/boundary16r.sqlite`) · CUDA copies (`boundary16r-copies.csv`) · Kernels (`boundary16r-kernels.csv`) · Stages (`boundary16r-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sym_full` | first | 2 | 2 | 182.324 | 185.917 | 0.000 | 24.090 | 161.197 |
| `sym_full` | decode | 32 | 30 | 2,924.517 | 2,790.588 | 0.000 | 387.372 | 875.876 |

### pretrace8

Nsight Systems CUDA and NVTX events (`runs/pretrace8.sqlite`) · CUDA copies (`pretrace8-copies.csv`) · Kernels (`pretrace8-kernels.csv`) · Stages (`pretrace8-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cold` | prefill | 0 | 0 | 0.000 | 0.000 | 0.000 | 6.153 | 1,253.603 |
| `torch_view` | prefill | 1 | 0 | 45.807 | 0.000 | 0.000 | 6.079 | 50.203 |
| `sym_view` | prefill | 1 | 0 | 45.810 | 0.000 | 0.000 | 6.416 | 49.921 |
| `torch_bind` | prefill | 1 | 0 | 45.790 | 0.000 | 0.000 | 0.000 | 49.287 |
| `sym_bind` | prefill | 1 | 0 | 45.796 | 0.000 | 0.000 | 0.000 | 49.090 |
| `torch_loop` | prefill | 0 | 72 | 0.000 | 46.663 | 0.000 | 0.000 | 0.000 |
| `torch_stack` | prefill | 0 | 1 | 0.000 | 46.626 | 0.000 | 0.000 | 0.000 |
| `sym_evict` | prefill | 0 | 1 | 0.000 | 46.750 | 0.000 | 0.000 | 0.000 |

### pretrace16

Nsight Systems CUDA and NVTX events (`runs/pretrace16.sqlite`) · CUDA copies (`pretrace16-copies.csv`) · Kernels (`pretrace16-kernels.csv`) · Stages (`pretrace16-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cold` | prefill | 0 | 0 | 0.000 | 0.000 | 0.000 | 12.157 | 2,994.203 |
| `torch_view` | prefill | 1 | 0 | 91.444 | 0.000 | 0.000 | 12.096 | 81.863 |
| `sym_view` | prefill | 1 | 0 | 91.492 | 0.000 | 0.000 | 12.435 | 80.942 |
| `torch_bind` | prefill | 1 | 0 | 91.469 | 0.000 | 0.000 | 0.000 | 81.651 |
| `sym_bind` | prefill | 1 | 0 | 91.515 | 0.000 | 0.000 | 0.000 | 80.850 |
| `torch_loop` | prefill | 0 | 72 | 0.000 | 93.165 | 0.000 | 0.000 | 0.000 |
| `torch_stack` | prefill | 0 | 1 | 0.000 | 93.105 | 0.000 | 0.000 | 0.000 |
| `sym_evict` | prefill | 0 | 1 | 0.000 | 93.089 | 0.000 | 0.000 | 0.000 |

### grouptrace8

Nsight Systems CUDA and NVTX events (`runs/grouptrace8.sqlite`) · CUDA copies (`grouptrace8-copies.csv`) · Kernels (`grouptrace8-kernels.csv`) · Stages (`grouptrace8-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sym_g3` | first | 24 | 2 | 92.254 | 0.368 | 64.624 | 0.000 | 88.884 |
| `sym_g3` | decode | 104 | 6 | 370.719 | 0.044 | 129.629 | 0.000 | 154.829 |
| `torch_hf` | first | 148 | 144 | 94.517 | 93.850 | 78.128 | 0.000 | 100.209 |
| `torch_hf` | decode | 576 | 576 | 370.248 | 375.557 | 159.285 | 0.000 | 175.141 |
| `sym_g1` | first | 72 | 2 | 92.225 | 0.368 | 76.945 | 0.000 | 87.932 |
| `sym_g1` | decode | 296 | 6 | 370.909 | 0.044 | 115.863 | 0.000 | 154.094 |
| `sym_g6h18` | first | 8 | 2 | 92.177 | 0.186 | 35.377 | 0.000 | 88.010 |
| `sym_g6h18` | decode | 32 | 6 | 185.417 | 0.026 | 57.865 | 0.000 | 150.374 |
| `sym_pipe` | first | 2 | 2 | 91.978 | 0.367 | 0.000 | 0.000 | 87.022 |
| `sym_pipe` | decode | 16 | 6 | 370.256 | 0.042 | 69.986 | 0.000 | 150.963 |
| `sym_early` | first | 2 | 2 | 92.146 | 0.367 | 36.538 | 0.000 | 87.218 |
| `sym_early` | decode | 16 | 6 | 370.295 | 0.042 | 89.222 | 0.000 | 152.002 |
| `torch_g3` | first | 24 | 2 | 92.206 | 0.368 | 43.663 | 0.000 | 87.176 |
| `torch_g3` | decode | 104 | 6 | 370.508 | 0.044 | 107.308 | 0.000 | 153.540 |

### trace64

Nsight Systems CUDA and NVTX events (`runs/trace64.sqlite`) · CUDA copies (`trace64-copies.csv`) · Kernels (`trace64-kernels.csv`) · Stages (`trace64-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch_r1h18` | first | 36 | 1 | 401.815 | 0.093 | 279.393 | 0.000 | 287.038 |
| `torch_r1h18` | decode | 57 | 2 | 561.004 | 0.009 | 98.864 | 0.000 | 104.996 |
| `sym_r1h18` | first | 36 | 1 | 378.108 | 0.093 | 252.551 | 0.000 | 260.172 |
| `sym_r1h18` | decode | 57 | 2 | 555.963 | 0.009 | 98.968 | 0.000 | 105.115 |
| `torch_g3` | first | 12 | 1 | 387.305 | 0.185 | 253.064 | 0.000 | 275.101 |
| `torch_g3` | decode | 39 | 2 | 1,116.384 | 0.015 | 93.606 | 0.000 | 105.070 |
| `sym_g3` | first | 12 | 1 | 370.402 | 0.185 | 227.974 | 0.000 | 250.174 |
| `sym_g3` | decode | 39 | 2 | 1,111.190 | 0.015 | 93.586 | 0.000 | 104.969 |
| `torch_serial` | first | 36 | 1 | 369.886 | 0.193 | 0.000 | 0.000 | 289.303 |
| `torch_serial` | decode | 111 | 2 | 1,110.395 | 0.014 | 0.000 | 0.000 | 259.927 |
| `torch_r1h24` | first | 36 | 1 | 398.101 | 0.064 | 274.063 | 0.000 | 287.306 |
| `torch_r1h24` | decode | 39 | 2 | 370.941 | 0.006 | 97.320 | 0.000 | 105.326 |
| `sym_r1h24` | first | 36 | 1 | 401.648 | 0.063 | 279.007 | 0.000 | 286.700 |
| `sym_r1h24` | decode | 39 | 2 | 370.642 | 0.006 | 98.479 | 0.000 | 104.674 |

### gap16

Nsight Systems CUDA and NVTX events (`runs/gap16.sqlite`) · CUDA copies (`gap16-copies.csv`) · Kernels (`gap16-kernels.csv`) · Stages (`gap16-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch_reuse` | first | 1 | 0 | 92.743 | 0.000 | 0.000 | 0.000 | 68.897 |
| `torch_reuse` | decode | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 327.154 |
| `sym_reuse` | first | 1 | 0 | 92.734 | 0.000 | 0.000 | 0.000 | 68.583 |
| `sym_reuse` | decode | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 327.295 |
| `torch_once` | first | 1 | 0 | 92.479 | 0.000 | 0.000 | 12.215 | 82.730 |
| `torch_once` | decode | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 443.171 |
| `sym_once` | first | 1 | 0 | 92.433 | 0.000 | 0.000 | 12.567 | 82.449 |
| `sym_once` | decode | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 443.345 |

### tracebatch16

Nsight Systems CUDA and NVTX events (`runs/tracebatch16.sqlite`) · CUDA copies (`tracebatch16-copies.csv`) · Kernels (`tracebatch16-kernels.csv`) · Stages (`tracebatch16-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch_r2h22` | first | 36 | 2 | 375.587 | 0.292 | 192.791 | 0.000 | 206.285 |
| `torch_r2h22` | decode | 128 | 14 | 1,171.880 | 0.086 | 350.193 | 0.000 | 427.243 |
| `sym_r2h22` | first | 36 | 2 | 375.666 | 0.292 | 193.682 | 0.000 | 206.892 |
| `sym_r2h22` | decode | 128 | 14 | 1,171.805 | 0.084 | 362.019 | 0.000 | 427.869 |
| `torch_r1h22` | first | 72 | 2 | 375.642 | 0.292 | 198.893 | 0.000 | 206.631 |
| `torch_r1h22` | decode | 240 | 14 | 1,172.130 | 0.087 | 375.440 | 0.000 | 429.140 |
| `sym_r1h22` | first | 72 | 2 | 375.631 | 0.295 | 199.408 | 0.000 | 207.152 |
| `sym_r1h22` | decode | 240 | 14 | 1,172.262 | 0.087 | 373.447 | 0.000 | 428.909 |

### traceslot8

Nsight Systems CUDA and NVTX events (`runs/traceslot8.sqlite`) · CUDA copies (`traceslot8-copies.csv`) · Kernels (`traceslot8-kernels.csv`) · Stages (`traceslot8-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | first | 4 | 4 | 189.013 | 0.751 | 88.854 | 0.000 | 178.906 |
| `torch_into` | decode | 64 | 28 | 1,516.675 | 0.208 | 612.982 | 0.000 | 631.146 |
| `sym_into` | first | 4 | 4 | 189.040 | 0.751 | 110.970 | 0.000 | 179.705 |
| `sym_into` | decode | 64 | 28 | 1,516.496 | 0.210 | 609.400 | 0.000 | 627.559 |
| `torch_stage` | first | 4 | 4 | 188.972 | 0.751 | 89.972 | 0.000 | 177.565 |
| `torch_stage` | decode | 64 | 28 | 1,516.504 | 0.211 | 591.015 | 0.000 | 628.124 |
| `sym_stage` | first | 4 | 4 | 188.929 | 0.751 | 76.067 | 0.000 | 178.046 |
| `sym_stage` | decode | 64 | 28 | 1,516.391 | 0.215 | 591.349 | 0.000 | 627.695 |

### traceslot16

Nsight Systems CUDA and NVTX events (`runs/traceslot16.sqlite`) · CUDA copies (`traceslot16-copies.csv`) · Kernels (`traceslot16-kernels.csv`) · Stages (`traceslot16-stages.csv`)

| Path | Phase | H2D copies | D2H copies | H2D | D2H | H2D overlap with model kernels | Cache init kernels | Model kernels |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch_into` | first | 4 | 4 | 378.151 | 0.754 | 213.800 | 0.000 | 283.403 |
| `torch_into` | decode | 64 | 28 | 3,028.677 | 0.214 | 682.069 | 0.000 | 702.645 |
| `sym_into` | first | 4 | 4 | 378.148 | 0.755 | 214.228 | 0.000 | 283.304 |
| `sym_into` | decode | 64 | 28 | 3,028.637 | 0.215 | 679.787 | 0.000 | 700.374 |
| `torch_stage` | first | 4 | 4 | 378.177 | 0.754 | 215.182 | 0.000 | 285.012 |
| `torch_stage` | decode | 64 | 28 | 3,028.881 | 0.214 | 660.528 | 0.000 | 701.647 |
| `sym_stage` | first | 4 | 4 | 378.037 | 0.754 | 168.550 | 0.000 | 282.479 |
| `sym_stage` | decode | 64 | 28 | 3,028.605 | 0.220 | 657.905 | 0.000 | 698.897 |
