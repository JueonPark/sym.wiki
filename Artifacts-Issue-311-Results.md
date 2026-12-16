# Completed calls

Three fresh processes per arm. All times in ms. Brackets span process statistics. Cold includes launch, imports, input and model preparation, setup and first completion. Totals include setup and every completed request through each horizon. Only 120 includes actual retirement. Warm uses calls 9–120. Each fallback count is per process.

## caller

Arm | Cold | Warm p50 | Warm p95 | 36 calls | 120 calls | Fallbacks | Native path
--- | --- | --- | --- | --- | --- | --- | ---
eager | 1065.638 | 0.229 [0.191, 0.243] | 0.266 [0.234, 0.280] | 1075.387 | 1096.174 | — | —
stock | 10486.070 | 0.270 [0.269, 0.305] | 0.359 [0.335, 0.389] | 10495.968 | 10519.392 | — | —
precise | 11125.200 | 0.246 [0.232, 0.323] | 0.355 [0.324, 0.378] | 11134.497 | 11161.447 | — | —
default | 1812.727 | 0.659 [0.649, 0.665] | 0.783 [0.753, 0.819] | 1836.927 | 1893.431 | 0 | cpu_reference
prepared | 1810.895 | 0.495 [0.413, 0.498] | 0.588 [0.480, 0.608] | 1839.456 | 1882.387 | 1 | cuda_relocate_f32
immediate | 1776.703 | 0.484 [0.407, 0.496] | 0.596 [0.457, 0.626] | 1791.821 | 1826.938 | 0 | cuda_relocate_f32
cpu | 1877.468 | 0.510 [0.488, 0.529] | 0.583 [0.574, 0.635] | 1897.798 | 1942.370 | 0 | cpu_reference
pinned | 1843.993 | 0.378 [0.377, 0.398] | 0.469 [0.442, 0.534] | 1859.818 | 1893.431 | 0 | cpu_reference
uncached | 1834.899 | 0.478 [0.466, 0.480] | 0.586 [0.549, 0.621] | 1853.093 | 1895.191 | 0 | cpu_reference

Within-round warm p50 differences from eager in ms, positive means slower.

- stock  0.041 / 0.062 / 0.078
- precise  0.017 / 0.079 / 0.041
- default  0.436 / 0.416 / 0.458
- prepared  0.184 / 0.255 / 0.304
- immediate  0.178 / 0.240 / 0.306
- cpu  0.259 / 0.286 / 0.319
- pinned  0.148 / 0.135 / 0.207
- uncached  0.237 / 0.235 / 0.289

## photos

Arm | Cold | Warm p50 | Warm p95 | 36 calls | 120 calls | Fallbacks | Native path
--- | --- | --- | --- | --- | --- | --- | ---
eager | 1428.741 | 1.727 [1.661, 1.775] | 6.533 [3.576, 6.859] | 1514.188 | 1678.753 | — | —
stock | 10886.234 | 1.918 [1.721, 2.380] | 4.972 [4.847, 4.996] | 11088.685 | 11247.585 | — | —
precise | 10711.211 | 1.819 [1.606, 4.519] | 4.737 [2.301, 6.792] | 10865.944 | 11075.627 | — | —
default | 2162.438 | 2.250 [2.232, 2.267] | 5.376 [5.070, 7.101] | 2274.243 | 2497.297 | 0 | cpu_reference
prepared | 2308.751 | 1.798 [1.781, 4.591] | 6.100 [5.265, 6.940] | 2422.925 | 2634.379 | 2 | cuda_relocate_f32

Within-round warm p50 differences from eager in ms, positive means slower.

- stock  0.257 / 0.605 / -0.007
- precise  -0.055 / 0.044 / 2.792
- default  0.589 / 0.456 / 0.540
- prepared  2.930 / 0.006 / 0.070

## quant

Arm | Cold | Warm p50 | Warm p95 | 36 calls | 120 calls | Fallbacks | Native path
--- | --- | --- | --- | --- | --- | --- | ---
eager | 1507.358 | 2.066 [1.935, 4.813] | 7.058 [6.963, 7.071] | 1698.117 | 1980.290 | — | —
precise | 10924.056 | 2.027 [1.643, 2.091] | 6.720 [1.889, 6.978] | 11155.504 | 11408.988 | — | —
prepared | 2211.636 | 2.349 [1.948, 3.485] | 6.549 [5.055, 7.257] | 2392.727 | 2659.084 | 26 | cuda_dequant_relocate
immediate | 2232.609 | 2.029 [2.028, 3.586] | 5.271 [4.910, 7.160] | 2394.609 | 2683.065 | 0 | cuda_dequant_relocate

Within-round warm p50 differences from eager in ms, positive means slower.

- precise  -0.292 / -2.786 / 0.025
- prepared  0.013 / -1.328 / 0.282
- immediate  1.651 / -2.784 / -0.038

## Single-server arrivals

Median of three process statistics. Each 120-call trace keeps the logits. The deadline column uses a descriptive 3 ms threshold on individual sojourns, separate from the planner’s p95 deadline. Counts sum over three runs.

Period ms | Arm | Service p50 / p95 ms | Sojourn p50 / p95 ms | Completed/s | Late / attempted | Torch peak MiB
--- | --- | --- | --- | --- | --- | ---
4.000 | eager | 4.373 / 6.789 | 8.130 / 38.594 | 247.1 | 306 / 360 | 6.8
4.000 | compiled | 4.585 / 7.258 | 21.264 / 68.105 | 219.3 | 303 / 360 | 6.8
4.000 | materialized | 2.426 / 5.204 | 2.717 / 7.797 | 250.8 | 141 / 360 | 6.8
4.000 | folded | 2.390 / 5.171 | 2.597 / 7.397 | 250.8 | 132 / 360 | 6.8
1.000 | eager | 1.895 / 6.987 | 189.702 / 285.637 | 288.9 | 358 / 360 | 6.8
1.000 | compiled | 1.849 / 6.875 | 103.043 / 216.978 | 352.1 | 358 / 360 | 6.8
1.000 | materialized | 2.259 / 5.294 | 112.982 / 205.095 | 362.5 | 357 / 360 | 6.8
1.000 | folded | 2.235 / 5.020 | 108.227 / 182.305 | 386.5 | 359 / 360 | 6.8

## Direction and staging

30 alternating warm pairs per size. Median and interquartile range in ms. A separate profiled pass reports CPU work and DMA timestamps on a common axis. The final column is their observed intersection, subject to clock alignment. No GPU transform kernel is expected for the forced CPU path.

Direction, elements, slots | p50 | Q1–Q3 | CPU spans | Copies | GPU kernels | Intersection μs
--- | --- | --- | --- | --- | --- | ---
d2h-131072-1 | 0.141 | 0.132–0.162 | 1 | 1 | 0 | 3.8
d2h-131072-2 | 0.145 | 0.139–0.156 | 1 | 1 | 0 | 4.1
d2h-8388608-1 | 3.040 | 2.942–3.159 | 1 | 1 | 0 | 0.0
d2h-8388608-2 | 3.026 | 2.918–3.110 | 1 | 1 | 0 | 0.0
h2d-131072-1 | 0.102 | 0.098–0.113 | 1 | 1 | 0 | 0.0
h2d-131072-2 | 0.099 | 0.096–0.113 | 1 | 1 | 0 | 0.0
h2d-8388608-1 | 1.791 | 1.659–1.878 | 16 | 16 | 0 | 66.2
h2d-8388608-2 | 1.430 | 1.218–1.470 | 16 | 16 | 0 | 413.6
