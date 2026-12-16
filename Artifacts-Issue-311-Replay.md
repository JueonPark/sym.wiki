# Replay component check

Live 32 × 4096 FP32 activations and a 4096-element weight, followed by ReLU. Three fresh processes rotate the order. Wall times in microseconds include GPU completion. Each result is a median of process statistics. A dash denotes no replay owner.

Arm | Prepare | Capture within prepare | First | Warm 9–40 | Other shape | Retire
--- | --- | --- | --- | --- | --- | ---
plain | — | — | 88.19 | 79.58 | 58.76 | —
off | 6154.44 | — | 257.17 | 180.64 | 109.69 | 21.34
on | 7448.38 | 3781.17 | 199.43 | 131.41 | 144.30 | 97.29

Both owners used 40/40 admitted calls, then 10/10 ordinary fallbacks at batch 16. All 40 retained outputs remained distinct and unchanged through retirement.

Separate serialized diagnostics, 30 calls per component per process. Each step includes its own completion fence. The values cannot be added to predict normal asynchronous cost.

Arm | Activation copy | Parameter refresh | Compute or replay | Fresh output copy
--- | --- | --- | --- | ---
off | 29.50 | 26.42 | 34.35 | 30.05
on | 32.47 | 28.38 | 29.65 | 30.57
