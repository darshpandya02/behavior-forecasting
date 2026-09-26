**Unseen users (5-fold cross-user CV)** (79,035 target slots, 60 users; mean over seeds, 95% user-bootstrap CI)

| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |
|---|---|---|---|---|
| Same slot yesterday | 0.292 [0.269, 0.316] | 0.600 [0.572, 0.626] | 0.170 [0.147, 0.185] | 2.697 [2.580, 2.822] |
| Same slot last week (fallback: yesterday) | 0.290 [0.264, 0.313] | 0.599 [0.571, 0.626] | 0.171 [0.149, 0.186] | 2.702 [2.584, 2.829] |
| Persistence (last observed token) | 0.430 [0.411, 0.450] | 0.668 [0.644, 0.690] | 0.284 [0.262, 0.300] | 2.328 [2.225, 2.432] |
| Per-user majority | 0.270 [0.244, 0.297] | 0.578 [0.546, 0.611] | 0.110 [0.092, 0.118] | 2.324 [2.237, 2.412] |
| Per-user time-of-day profile | 0.314 [0.289, 0.337] | 0.603 [0.575, 0.630] | 0.175 [0.152, 0.185] | 2.452 [2.345, 2.566] |
| Transformer encoder | 0.432 [0.411, 0.452] | 0.708 [0.685, 0.730] | 0.225 [0.205, 0.236] | 1.877 [1.791, 1.972] |
| TCN (causal dilated CNN) | 0.401 [0.380, 0.421] | 0.682 [0.657, 0.703] | 0.195 [0.178, 0.204] | 1.915 [1.833, 2.001] |
| LSTM | 0.404 [0.382, 0.426] | 0.683 [0.659, 0.707] | 0.185 [0.169, 0.194] | 1.918 [1.834, 2.003] |
| Transformer + MC Dropout (30 samples) | 0.424 [0.402, 0.445] | 0.704 [0.681, 0.725] | 0.212 [0.193, 0.224] | 1.843 [1.768, 1.924] |

**Unseen users (5-fold cross-user CV), only targets whose slot one week earlier was observed** (3,195 target slots, 27 users; mean over seeds, 95% user-bootstrap CI)

| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |
|---|---|---|---|---|
| Same slot last week (fallback: yesterday) | 0.287 [0.144, 0.430] | 0.664 [0.603, 0.724] | 0.204 [0.121, 0.302] | 2.373 [2.067, 2.696] |
| Same slot yesterday | 0.336 [0.236, 0.449] | 0.674 [0.619, 0.723] | 0.156 [0.108, 0.199] | 2.253 [2.033, 2.492] |
| Persistence (last observed token) | 0.424 [0.367, 0.485] | 0.712 [0.653, 0.763] | 0.231 [0.196, 0.272] | 2.056 [1.835, 2.264] |
| Per-user time-of-day profile | 0.346 [0.282, 0.430] | 0.675 [0.613, 0.731] | 0.189 [0.128, 0.235] | 2.081 [1.901, 2.286] |
| Transformer encoder | 0.444 [0.345, 0.542] | 0.725 [0.632, 0.813] | 0.202 [0.145, 0.252] | 1.840 [1.418, 2.217] |

**Per-user temporal holdout (last 30% of each user)** (23,772 target slots, 60 users; mean over seeds, 95% user-bootstrap CI)

| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |
|---|---|---|---|---|
| Same slot yesterday | 0.299 [0.264, 0.334] | 0.620 [0.579, 0.658] | 0.156 [0.130, 0.174] | 2.632 [2.440, 2.833] |
| Same slot last week (fallback: yesterday) | 0.291 [0.252, 0.325] | 0.619 [0.578, 0.657] | 0.165 [0.135, 0.187] | 2.650 [2.454, 2.851] |
| Persistence (last observed token) | 0.449 [0.420, 0.477] | 0.698 [0.669, 0.727] | 0.289 [0.255, 0.309] | 2.181 [2.032, 2.333] |
| Per-user majority | 0.275 [0.231, 0.323] | 0.586 [0.533, 0.635] | 0.098 [0.071, 0.111] | 2.278 [2.151, 2.406] |
| Per-user time-of-day profile | 0.336 [0.299, 0.373] | 0.625 [0.585, 0.663] | 0.175 [0.137, 0.198] | 2.377 [2.195, 2.561] |
| Transformer encoder | 0.441 [0.411, 0.472] | 0.714 [0.684, 0.743] | 0.218 [0.190, 0.232] | 1.845 [1.727, 1.971] |
| TCN (causal dilated CNN) | 0.414 [0.385, 0.444] | 0.685 [0.656, 0.713] | 0.196 [0.177, 0.207] | 1.910 [1.790, 2.033] |
| LSTM | 0.424 [0.397, 0.452] | 0.692 [0.664, 0.721] | 0.191 [0.169, 0.204] | 1.883 [1.769, 1.991] |
| Transformer, fine-tuned per user | 0.440 [0.412, 0.470] | 0.726 [0.697, 0.753] | 0.222 [0.191, 0.239] | 1.829 [1.718, 1.943] |
| Transformer + MC Dropout (30 samples) | 0.441 [0.406, 0.472] | 0.712 [0.680, 0.743] | 0.208 [0.183, 0.223] | 1.813 [1.713, 1.919] |

**Per-user temporal holdout (last 30% of each user), only targets whose slot one week earlier was observed** (2,989 target slots, 27 users; mean over seeds, 95% user-bootstrap CI)

| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |
|---|---|---|---|---|
| Same slot last week (fallback: yesterday) | 0.272 [0.141, 0.426] | 0.670 [0.605, 0.733] | 0.202 [0.121, 0.304] | 2.383 [2.052, 2.711] |
| Same slot yesterday | 0.331 [0.230, 0.449] | 0.680 [0.621, 0.728] | 0.157 [0.108, 0.200] | 2.246 [2.033, 2.497] |
| Persistence (last observed token) | 0.425 [0.359, 0.485] | 0.715 [0.652, 0.767] | 0.231 [0.194, 0.272] | 2.048 [1.832, 2.264] |
| Per-user time-of-day profile | 0.338 [0.269, 0.429] | 0.679 [0.613, 0.734] | 0.182 [0.126, 0.228] | 2.080 [1.895, 2.290] |
| Transformer encoder | 0.443 [0.347, 0.538] | 0.733 [0.649, 0.816] | 0.202 [0.150, 0.250] | 1.783 [1.405, 2.149] |
