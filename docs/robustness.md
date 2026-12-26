# PhysGrasp independent robustness validation

The original low-data force advantage did not hold across additional training
draws. On 24 fresh matched-distribution objects, the original three models
per method again averaged a 4.59 N reduction with the prior. Removing seed 11
changed the direction to a 1.55 N increase. With 20 new training seeds, the
physics-informed model averaged **84.0% success at 12.40 N per finger** and
the data-only model averaged **84.2% at 8.19 N**. The paired mean difference
was **+4.22 N** (95% crossed-bootstrap interval +0.71 to +8.71 N). Only
one of the 20 seed pairs had both lower mean force and at least the same
observed success with the prior.

The force sweep identified a controller limitation relevant to feasibility.
Under softer contact, 23 of 24 objects could be lifted at some tested force,
while 38 N succeeded on only 13. Twelve objects had a force-success reversal
as command force increased. Under the combined gravity and contact stress,
three objects failed at every tested force. No frozen policy met the 85%
success confidence criterion across all conditions. Treat the system as a
constrained MuJoCo prototype. For a robust force-selection policy, the
highest-force fallback needs separate validation under contact variation.

## What was tested

The replication freezes all 20 previously selected policies, including the validation cutoffs and trained weights. A new sampling seed supplies 24 objects, balanced between boxes and cylinders. Every object is evaluated under eight conditions. The physical force ladder is swept under five settings. Observation-noise conditions reuse the reference physics and differ only in the inputs given to each policy. The logged observations hold the fixed per-object noise draws, shared across policies.

The physical stresses are 1.25× gravity, a pad contact time constant of 22 ms instead of 12 ms, the two jointly, and a lateral offset of ±9 mm. Noise uses the original log-normal mass and friction scales (0.30 and 0.32), applied separately and together. Every controller and label criterion is identical to the original experiment.

960 unique MuJoCo runs support 3,840 frozen-policy decisions.

## Can any ladder force complete the task?

This diagnostic uses the result of every candidate force after simulation. It is an in-hindsight bound for this controller and force ladder. A nonmonotone case has at least one transition from success to failure as force increases.

| Physical setting | Any force succeeds | 38 N succeeds | Nonmonotone cases |
| --- | ---: | ---: | ---: |
| Matched inputs | 24/24 | 21/24 | 4/24 |
| Higher gravity | 24/24 | 21/24 | 4/24 |
| Softer contact | 23/24 | 13/24 | 12/24 |
| Gravity + contact change | 21/24 | 14/24 | 10/24 |
| 9 mm lateral offset | 24/24 | 21/24 | 3/24 |

## Frozen closed-loop results

Each cell gives the observed success rate and mean force per finger, including unsuccessful decisions. Learned models use all 60 training objects and average over three archived seeds.

| Condition | Fixed | Analytical | Data-only | Physics-informed |
| --- | ---: | ---: | ---: | ---: |
| Matched inputs | 95.8% / 18.00 N | 83.3% / 6.08 N | 81.9% / 6.29 N | 86.1% / 6.47 N |
| Mass noise | 95.8% / 18.00 N | 70.8% / 7.27 N | 72.2% / 6.89 N | 80.6% / 7.08 N |
| Friction noise | 95.8% / 18.00 N | 70.8% / 6.25 N | 63.9% / 6.42 N | 65.3% / 6.21 N |
| Both estimates noisy | 95.8% / 18.00 N | 62.5% / 7.10 N | 61.1% / 6.78 N | 62.5% / 6.72 N |
| Higher gravity | 95.8% / 18.00 N | 45.8% / 6.08 N | 50.0% / 6.29 N | 62.5% / 6.47 N |
| Softer contact | 70.8% / 18.00 N | 83.3% / 6.08 N | 80.6% / 6.29 N | 84.7% / 6.47 N |
| Gravity + contact change | 70.8% / 18.00 N | 45.8% / 6.08 N | 48.6% / 6.29 N | 61.1% / 6.47 N |
| 9 mm lateral offset | 95.8% / 18.00 N | 83.3% / 6.08 N | 81.9% / 6.29 N | 86.1% / 6.47 N |

## Nine-object training budget

Differences are physics-informed minus data-only. Brackets give 95% paired intervals from scenario resampling within shape, holding the three training seeds fixed. Dropping seed 11 repeats the average for the other two seeds. The full per-seed and leave-one-seed-out values are in the run's metrics.json.

| Condition | Success difference | Mean force difference | Mean force difference without seed 11 |
| --- | ---: | ---: | ---: |
| Matched inputs | +2.8 pp [-2.8, +8.3] | -4.59 N [-6.49, -2.74] | +1.55 N |
| Mass noise | +5.6 pp [-1.4, +12.5] | -4.88 N [-6.63, -3.28] | +0.82 N |
| Friction noise | +4.2 pp [-4.2, +12.5] | -4.90 N [-6.81, -3.08] | +1.21 N |
| Both estimates noisy | +4.2 pp [-2.8, +11.1] | -5.32 N [-6.99, -3.60] | +0.69 N |
| Higher gravity | +9.7 pp [+2.8, +18.1] | -4.59 N [-6.42, -2.67] | +1.55 N |
| Softer contact | +1.4 pp [-6.9, +9.7] | -4.59 N [-6.42, -2.67] | +1.55 N |
| Gravity + contact change | +6.9 pp [-0.0, +13.9] | -4.59 N [-6.41, -2.76] | +1.55 N |
| 9 mm lateral offset | +1.4 pp [-4.2, +6.9] | -4.59 N [-6.41, -2.72] | +1.55 N |

## Twenty additional training draws

Forty models were paired across 20 new seeds, disjoint from the original three, with the same existing training pool, nine training objects per model and the original validation criterion. This gives 7,680 decisions against the complete, independently simulated force ladders above. Training and checkpoint selection used the original training and validation data. These draws share one training pool and one held-out cohort. The 95% exploratory intervals resample paired seeds and paired test cases within shape. Equal observed success does not establish equivalence.

| Condition | Success difference | Mean force difference | Seeds with lower force | Seeds with lower force and at least equal observed success |
| --- | ---: | ---: | ---: | ---: |
| Matched inputs | -0.2 pp [-4.6, +4.2] | +4.22 N [+0.71, +8.71] | 3/20 | 1/20 |
| Mass noise | -0.4 pp [-5.4, +5.0] | +4.05 N [+0.61, +8.54] | 6/20 | 2/20 |
| Friction noise | +4.0 pp [-1.2, +10.6] | +4.34 N [+0.89, +8.73] | 6/20 | 3/20 |
| Both estimates noisy | +4.2 pp [-1.7, +11.5] | +4.27 N [+0.86, +8.68] | 3/20 | 2/20 |
| Higher gravity | +1.9 pp [-3.5, +8.3] | +4.22 N [+0.71, +8.71] | 3/20 | 1/20 |
| Softer contact | -4.4 pp [-10.4, +0.6] | +4.22 N [+0.71, +8.71] | 3/20 | 1/20 |
| Gravity + contact change | -1.2 pp [-7.1, +4.6] | +4.22 N [+0.71, +8.71] | 3/20 | 1/20 |
| 9 mm lateral offset | -0.4 pp [-5.0, +4.2] | +4.22 N [+0.71, +8.71] | 3/20 | 1/20 |

## Feasibility criterion

A policy/condition passes the stricter check if its one-sided nominal 95% Wilson lower bound reaches the original 85% success target. On 24 cases this requires 24 successes. This is a per-policy, exploratory interval on a simulation cohort, with no multiple-comparison adjustment. It does not validate performance in other object distributions or on hardware.

| Condition | Frozen policies meeting confidence gate |
| --- | --- |
| Matched inputs | physics_0.15_11 |
| Mass noise | physics_0.15_11 |
| Friction noise | None |
| Both estimates noisy | physics_0.15_11 |
| Higher gravity | physics_0.15_11 |
| Softer contact | None |
| Gravity + contact change | None |
| 9 mm lateral offset | None |

## Reproduce and inspect

From the repo root, with the same Python environment as the original run:

```powershell
.venv/Scripts/python -m unittest discover -s tests
.venv/Scripts/python -u -m validation.replicate --source-run runs/research --out runs/replication
.venv/Scripts/python -u -m validation.seed_panel --source-run runs/research --replication runs/replication --out runs/seed-panel
```

If the frozen artifacts are unavailable, use the README's original research command first. The replication output includes the frozen-source fingerprint, observation inputs, SQLite trial store, decisions, force-ladder diagnostics, and summary metrics. Rerun with the same output directory to resume. Use a new output directory for changes to the protocol.
