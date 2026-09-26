# Behavior forecasting from smartphone sensing (ExtraSensory, transformer vs. routine baselines)

Rebuilt from scratch in 2026. The original 2022-23 project code was not preserved.

**Live dashboard:** https://behavior-forecasting.vercel.app (static site, reads precomputed JSON, nothing runs on a server)

Each participant's phone sensor stream (GPS, accelerometer, battery state) is converted into one discrete behavior
token per 30-minute slot. A small transformer encoder forecasts the next 6 slots (3 hours) from the previous 48 slots
(24 hours). It is compared against a TCN (causal dilated CNN), an LSTM and five routine baselines, on participants it
never saw during training and on a per-participant temporal holdout. MC Dropout supplies uncertainty; a
deviation-from-personal-baseline score is evaluated with injected synthetic routine changes.

Headline, measured on 60 held-out participants (5-fold cross-user CV):

- On **top-1 accuracy the transformer does not beat the persistence baseline** ("the next slots look like the last
  observed one"): 43.2% vs 43.0%, a difference of +0.2 points with a 95% CI of [-0.7, +1.1]. On **macro-F1 it is worse**
  (0.225 vs 0.284), because it predicts the frequent tokens more and the rare ones less.
- It is better on the probabilistic metrics: top-3 accuracy 70.8% vs 66.8%, and NLL 1.88 vs 2.32 nats for the best
  baseline (a 0.45-nat reduction, CI [0.37, 0.53]). Persistence wins for the first 60 minutes; from 90 minutes ahead
  onward the transformer is ahead (36.6% vs 31.0% at 3 hours).
- MC Dropout (30 samples) lowers the expected calibration error from 0.077 to 0.018 on unseen participants.
- Detecting injected routine changes is weak with the model-based score (AUROC 0.57 to 0.63). A plain per-person
  time-of-day profile is a better detector for two of the three change types (up to 0.80).

## Data and license

[ExtraSensory](http://extrasensory.ucsd.edu/) (Vaizman, Ellis and Lanckriet, "Recognizing Detailed Human Context
In-the-Wild from Smartphones and Smartwatches", IEEE Pervasive Computing 16(4), 2017). 60 participants in San Diego,
2015-2016, one 20-second sensor recording per minute while the app was running, 377,346 recorded minutes in total.

- **License / terms:** the site says the dataset is publicly available and "everyone is invited to download the dataset
  for free and use it (conditioned on citing our original paper)"; the README in the archive repeats the citation
  requirement. There is no license text granting redistribution, so **the raw files are not committed**.
  `uv run python -m bf.data` downloads them from UCSD and checks their SHA-256. The repository and the dashboard
  contain only derived tokens and model outputs, keyed by the first 8 characters of the dataset's own random UUIDs; no
  sensor values or coordinates are published.
- Files used: the primary per-user features/labels archive (accelerometer magnitude std per minute, battery state) and
  the additional per-user absolute-location archive (latitude/longitude per minute). No self-reported labels are used as
  model inputs or targets; `LOC_home` is only used as a sanity check of the place clustering (below).
- Timelines are short: the median participant spans 8 calendar days (range 4 to 123), and only 46.5% of all 30-minute
  slots have any recording. Only 4.0% of forecast targets have an observed slot exactly one week earlier, which limits
  what any "last week" method can do.

## Behavioral tokenization

`src/bf/tokenize.py`. Local time is America/Los_Angeles, verified against the dataset's own `time_of_day` flags.

| Facet | Values | Rule |
|---|---|---|
| place | `A`, `B`, `other`, `unknown` | DBSCAN on the participant's GPS fixes (haversine, eps 150 m, min 15 minutes). `A` / `B` are the two clusters with the most minutes, `other` is any other fix (another place or in transit), `unknown` means no fix in the slot. The slot takes the majority place of its minutes. |
| motion | `still`, `handled`, `active` | Per-minute std of accelerometer magnitude: < 0.005 g at rest, >= 0.05 g active. A slot is `active` if >= 25% of its minutes are active, else `still` if >= 50% are at rest, else `handled`. |
| charge | `unplugged`, `plugged` | Majority of minutes with battery state charging or full. |

4 x 3 x 2 = **24 behavior tokens** (for example `A|still|plugged`). Slots with fewer than 3 recorded minutes are
`MISSING`; they are model inputs but never targets. Two more input-only ids exist (`MISSING`, `MASK`).

Measured over the 13,934 observed slots: place A 49.9%, B 17.2%, other 15.1%, unknown 17.8%; still 60.3%, handled
12.3%, active 27.4%; plugged 37.1%. The most common token is `A|still|plugged` (2,653 slots), the rarest
`B|active|plugged` (48). Place A lines up with self-reported home more than the other places: the mean `LOC_home` label
is 0.67 in A slots, 0.19 in B and 0.04 in other. Full counts are in `results/tokenization.json`.

## Task and methods

Forecast origin t: the input is the 48 tokens before t (MISSING before a timeline starts) plus 6 MASK positions, each
position also carrying slot-of-day, weekday and a weekend flag. The target is the 6 tokens at t .. t+5; unobserved
targets are ignored. Windows whose 24-hour history has fewer than 6 observed slots are skipped.

| Model | Mixer | Parameters |
|---|---|---|
| Transformer | 2-layer pre-norm encoder, d=64, 4 heads, FF 128, dropout 0.3, learned positions; the MASK positions attend to the whole context | 77,400 |
| TCN | 6 causal residual blocks, kernel 3, dilations 1..32 | 155,096 |
| LSTM | 2-layer unidirectional LSTM, hidden 128 | 239,832 |

All three share the embedding and output head. Trained with AdamW (lr 1e-3, weight decay 0.01, batch 128) and early
stopping on validation NLL (patience 6). The transformer size and dropout come from a small sweep (5 sizes x 2
learning rates) on one train/validation split of participants made before the cross-validation; those participants
also appear as test users in some CV folds, so the tuning is not fully nested. 3 seeds per model; tables report the
seed mean.

Baselines, all computed online from the participant's own slots before the forecast origin:
same slot yesterday, same slot last week (falls back to yesterday when that slot is missing), persistence (last
observed token), per-user majority, and a per-user time-of-day profile (most frequent token at this time +-1 slot on
earlier days, smoothed toward the user's overall histogram). Point forecasts become distributions as
(1 - eps) * one-hot + eps * profile, with eps fitted on training data and capped at 0.5 so the baseline's own forecast
stays top-1 (that keeps its accuracy and F1 unchanged while making NLL finite).

Evaluation protocols:

- **Cross-user (generalization across users):** 5 folds of 12 participants. Each fold trains on 42 participants,
  early-stops on 6 others and forecasts the 12 unseen participants' whole timelines.
- **Per-user temporal holdout:** the last 30% of each participant's observed slots are the test period. One pooled model
  trains on everyone's earlier slots (the last 15% of those for early stopping). A copy of the transformer is then
  fine-tuned on each participant's own early slots (lr 3e-4, up to 10 epochs, early stop on their own validation slots).

Confidence intervals are 95% participant-level bootstrap intervals (1,000 resamples of whole participants), so they
reflect between-person variation, not just the number of slots.

## Results

### Unseen participants (5-fold cross-user CV): 79,035 target slots, 60 participants

| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |
|---|---|---|---|---|
| Same slot yesterday | 0.292 [0.269, 0.316] | 0.600 [0.572, 0.626] | 0.170 [0.147, 0.185] | 2.697 [2.580, 2.822] |
| Same slot last week (fallback: yesterday) | 0.290 [0.264, 0.313] | 0.599 [0.571, 0.626] | 0.171 [0.149, 0.186] | 2.702 [2.584, 2.829] |
| Persistence (last observed token) | 0.430 [0.411, 0.450] | 0.668 [0.644, 0.690] | **0.284** [0.262, 0.300] | 2.328 [2.225, 2.432] |
| Per-user majority | 0.270 [0.244, 0.297] | 0.578 [0.546, 0.611] | 0.110 [0.092, 0.118] | 2.324 [2.237, 2.412] |
| Per-user time-of-day profile | 0.314 [0.289, 0.337] | 0.603 [0.575, 0.630] | 0.175 [0.152, 0.185] | 2.452 [2.345, 2.566] |
| Transformer encoder | **0.432** [0.411, 0.452] | **0.708** [0.685, 0.730] | 0.225 [0.205, 0.236] | 1.877 [1.791, 1.972] |
| TCN (causal dilated CNN) | 0.401 [0.380, 0.421] | 0.682 [0.657, 0.703] | 0.195 [0.178, 0.204] | 1.915 [1.833, 2.001] |
| LSTM | 0.404 [0.382, 0.426] | 0.683 [0.659, 0.707] | 0.185 [0.169, 0.194] | 1.918 [1.834, 2.003] |
| Transformer + MC Dropout (30 samples) | 0.424 [0.402, 0.445] | 0.704 [0.681, 0.725] | 0.212 [0.193, 0.224] | **1.843** [1.768, 1.924] |

Paired differences against the best baseline (participant bootstrap):

| Model | Top-1 vs persistence | Macro-F1 vs persistence | NLL vs best-NLL baseline (per-user majority) |
|---|---|---|---|
| Transformer | +0.002 [-0.007, +0.011] | -0.060 [-0.070, -0.048] | -0.447 [-0.525, -0.367] |
| TCN | -0.029 [-0.042, -0.018] | -0.090 [-0.101, -0.076] | -0.409 [-0.486, -0.326] |
| LSTM | -0.026 [-0.038, -0.016] | -0.100 [-0.113, -0.084] | -0.406 [-0.483, -0.327] |

So: the transformer ties persistence on top-1, is clearly worse on macro-F1, and is clearly better on top-3 and NLL.
It is the best of the three neural models on every metric. The transformer beats persistence for 35 of the 60
participants individually (median per-participant difference +0.6 points, range -18.1 to +8.1).

Top-1 accuracy by forecast step (unseen participants):

| Step | +30 min | +60 | +90 | +120 | +150 | +180 |
|---|---|---|---|---|---|---|
| Persistence | **0.611** | **0.496** | 0.430 | 0.384 | 0.343 | 0.310 |
| Transformer | 0.531 | 0.471 | **0.433** | **0.404** | **0.385** | **0.366** |
| Time-of-day profile | 0.400 | 0.305 | 0.300 | 0.296 | 0.293 | 0.290 |

History length (transformer, one seed, same folds): 1 day of context 0.432 top-1 / 1.877 NLL, 2 days 0.432 / 1.867,
3 days 0.429 / 1.890. Longer history does not help with timelines this short.

### Per-user temporal holdout (last 30% of each participant): 23,772 target slots, 60 participants

| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |
|---|---|---|---|---|
| Same slot yesterday | 0.299 [0.264, 0.334] | 0.620 [0.579, 0.658] | 0.156 [0.130, 0.174] | 2.632 [2.440, 2.833] |
| Same slot last week (fallback: yesterday) | 0.291 [0.252, 0.325] | 0.619 [0.578, 0.657] | 0.165 [0.135, 0.187] | 2.650 [2.454, 2.851] |
| Persistence (last observed token) | **0.449** [0.420, 0.477] | 0.698 [0.669, 0.727] | **0.289** [0.255, 0.309] | 2.181 [2.032, 2.333] |
| Per-user majority | 0.275 [0.231, 0.323] | 0.586 [0.533, 0.635] | 0.098 [0.071, 0.111] | 2.278 [2.151, 2.406] |
| Per-user time-of-day profile | 0.336 [0.299, 0.373] | 0.625 [0.585, 0.663] | 0.175 [0.137, 0.198] | 2.377 [2.195, 2.561] |
| Transformer encoder | 0.441 [0.411, 0.472] | 0.714 [0.684, 0.743] | 0.218 [0.190, 0.232] | 1.845 [1.727, 1.971] |
| TCN (causal dilated CNN) | 0.414 [0.385, 0.444] | 0.685 [0.656, 0.713] | 0.196 [0.177, 0.207] | 1.910 [1.790, 2.033] |
| LSTM | 0.424 [0.397, 0.452] | 0.692 [0.664, 0.721] | 0.191 [0.169, 0.204] | 1.883 [1.769, 1.991] |
| Transformer, fine-tuned per user | 0.440 [0.412, 0.470] | **0.726** [0.697, 0.753] | 0.222 [0.191, 0.239] | 1.829 [1.718, 1.943] |
| Transformer + MC Dropout (30 samples) | 0.441 [0.406, 0.472] | 0.712 [0.680, 0.743] | 0.208 [0.183, 0.223] | **1.813** [1.713, 1.919] |

Here persistence is nominally ahead on top-1 (transformer -0.7 points, CI [-2.8, +1.1]) and clearly ahead on
macro-F1; the transformer again wins on NLL (-0.34 nats vs persistence, CI [-0.45, -0.22]). Per-user fine-tuning
(5.7 epochs on average) changes little: +1.2 points top-3 and -0.016 NLL, and it helps 33 of 60 participants.

### "Same slot last week", on the targets where it is defined

Only 3,195 cross-user targets (27 participants) have an observed slot exactly 7 days earlier. On that subset:
last week 0.287 top-1, yesterday 0.336, time-of-day profile 0.346, persistence 0.424, transformer 0.444 (CI
[0.345, 0.542]). Weekly periodicity cannot be learned or exploited from about one week of data per person.

Full numbers, per-participant accuracy, seed spreads and training logs: `results/forecast_results.json`,
`results/forecast_tables.md`.

## Uncertainty (MC Dropout) and calibration

30 stochastic forward passes with dropout left on (seeded, CPU). Reliability diagram:
`results/figures/reliability_cross_user.png`.

| Unseen participants | ECE (15 bins) [95% CI] | Mean confidence | Accuracy | Entropy as error detector (AUROC) |
|---|---|---|---|---|
| Transformer, deterministic | 0.077 [0.057, 0.096] | 0.508 | 0.432 | 0.737 |
| Transformer + MC Dropout | **0.018** [0.012, 0.034] | 0.411 | 0.424 | 0.726 |
| Persistence baseline | 0.190 [0.174, 0.208] | 0.620 | 0.430 | 0.680 |
| Time-of-day profile | 0.137 [0.124, 0.153] | 0.452 | 0.314 | 0.655 |

- On unseen participants the deterministic transformer is overconfident; averaging MC samples removes most of it
  (slightly underconfident at high confidence afterwards). On the temporal holdout, where the participants were seen
  in training, both are similar (0.046 vs 0.043).
- Most of the predictive entropy is aleatoric: total 1.85 nats, of which the mutual information (epistemic part) is
  0.095. Mutual information alone flags errors with AUROC 0.63; total entropy does better (0.73).
- Selective forecasting works: keeping the 25% of forecasts with the lowest MC entropy gives 72.6% top-1 accuracy
  (vs 42.4% for all forecasts), 50% gives 57.9%.

## Deviation from personal baseline, with injected routine changes

`src/bf/anomaly.py`. There is no ground truth for real anomalies, so changes are planted. For every held-out
participant (scored by the fold model that never saw them) and every day with at least 12 recorded slots and a
previous day of history, one altered copy of the timeline is made per change type, touching that day only:

- **weekend swap**: a weekday's tokens are replaced by the same slots of one of the participant's weekend days
- **3 h shift**: the day's routine is delayed by 3 hours
- **other participant**: the day is replaced by a random other participant's day

The altered day keeps its missingness pattern, so recording volume gives nothing away. A day's score is its mean
1-step-ahead surprisal, turned into a z-score against the same participant's other real days (leave-one-out).
362 real days from 60 participants are the negatives; 243 / 355 / 354 injected days are the positives (on average 64%,
61% and 71% of their observed slots changed).

| Scorer (personal-baseline z-score) | Weekend swap | 3 h shift | Other participant | All pooled |
|---|---|---|---|---|
| Transformer surprisal | 0.579 [0.538, 0.624] | 0.584 [0.558, 0.609] | 0.622 [0.584, 0.659] | 0.597 [0.575, 0.622] |
| Transformer + MC Dropout surprisal | 0.569 [0.530, 0.613] | 0.580 [0.556, 0.603] | 0.626 [0.592, 0.663] | 0.594 [0.574, 0.616] |
| MC surprisal minus predictive entropy | 0.553 [0.508, 0.603] | 0.562 [0.538, 0.588] | 0.588 [0.550, 0.635] | 0.569 [0.546, 0.596] |
| Time-of-day profile surprisal (same day type) | **0.636** [0.591, 0.687] | 0.590 [0.562, 0.617] | **0.800** [0.774, 0.827] | **0.680** [0.658, 0.704] |
| Hamming distance to profile | 0.579 [0.534, 0.626] | **0.593** [0.567, 0.621] | 0.731 [0.703, 0.761] | 0.641 [0.618, 0.663] |
| Transformer MC + profile (sum of z) | 0.620 [0.579, 0.664] | 0.594 [0.569, 0.618] | 0.746 [0.715, 0.779] | 0.657 [0.636, 0.679] |

AUROC with 95% participant-bootstrap CIs; 0.5 is chance. What this shows:

- The forecasting model is a weak change detector. A 1-step-ahead model adapts within a slot or two to whatever the
  day is doing, so a changed routine is only surprising at its transitions. Subtracting the model's own uncertainty
  makes it worse, not better.
- A person's own time-of-day profile (built from their other days of the same type) is the stronger detector,
  especially when the day comes from someone else (0.80). Adding the transformer to it does not help.
- At the dashboard's flag threshold (MC surprisal z > 2), 27 of 362 real days (7.5%) are flagged, while only 9.9%,
  14.7% and 24.5% of the injected days are, which is the weak separation above seen from another angle.
- An earlier version built the profile from all other days. That includes the exact weekend day a weekend swap copies
  from, and the swapped days then looked more typical than real ones (AUROC 0.21). That was a flaw in the evaluation,
  so the profile is now day-type aware; the transformer numbers did not change.

## Dashboard

https://behavior-forecasting.vercel.app, source in `web/` (plain HTML, CSS and SVG, no build step). It reads
`web/data/index.json` and one `web/data/users/<id>.json` per participant (1.3 MB total), written by
`python -m bf.export`. Per participant:

- routine heatmap (days x 30-minute slots, coloured by place, motion or charging), with the start of the temporal test
  period marked; click a day to inspect it
- forecast vs actual for that day (30 min or 3 h ahead), with actual / transformer / persistence strips, the probability
  given to what actually happened with a +-1 std MC Dropout band, and predictive entropy
- daily deviation z-scores with flagged days (z > 2) and the scores of that day's injected variants
- cross-participant view: per-participant transformer vs persistence accuracy, accuracy by forecast step,
  reliability diagram, the injected-change AUROC table and both results tables

Participants are identified only by the first 8 characters of the dataset's random UUIDs.

## Reproducing

```bash
uv sync --group dev
make all          # download (SHA-256 checked), tokenize, both protocols + context ablation, evaluation, anomaly study, export
make test         # 15 tests on synthetic data: tokenizer, no-future-leakage in windows, baselines, metrics,
                  # model shapes, MC Dropout, injections
make serve        # dashboard at http://localhost:8000
```

Seeds, thresholds and every setting live in `src/bf/config.py`. Training uses the Apple GPU (MPS) when available and
PyTorch is capped at 4 CPU threads; `BF_DEVICE=cpu` forces CPU. MPS kernels are not bit-for-bit deterministic, so a
rerun on MPS matches to within seed noise rather than exactly; the MC Dropout sampling for the transformer runs on CPU
and is exactly reproducible. The full pipeline took about an hour on an Apple M5 laptop. GitHub Actions
(`.github/workflows/ci.yml`) runs the tests with CPU-only PyTorch and checks the committed dashboard data; it does not
download the dataset.

Layout: `src/bf/` (`data`, `tokenize`, `windows`, `baselines`, `models`, `train`, `experiment`, `evaluate`,
`metrics`, `anomaly`, `export`), `tests/`, `results/` (committed JSON, Markdown and figure), `web/` (dashboard).

## Limitations

- Short, gappy timelines: about 8 days per participant with fewer than half the slots recorded. Weekly routine, and
  therefore "same slot last week", is nearly untestable, and personal baselines rest on a handful of days.
- The tokens are coarse proxies. "Place A" is the most visited cluster, not a verified home (it matches self-reported
  home 67% of the time); 17.8% of slots have no GPS fix at all and 11 participants have GPS in fewer than half their
  minutes. Accelerometer thresholds are fixed by hand, not learned.
- Missingness is not random (the app was more often running at some times than others), and missing slots are never
  scored, so all accuracies describe recorded time only.
- Injected changes are synthetic stand-ins. Detection AUROC on them says little about real-world events such as
  illness or travel, and the flag threshold has not been validated against any real outcome.
- 60 participants, mostly from one university campus in one city; cross-user generalization means across these
  people, not across populations or devices.
- Hyperparameters were tuned only lightly and not in a nested way (see Methods), and models are small by
  design. Larger models were not tried, and with this much data they would not be expected to help.
