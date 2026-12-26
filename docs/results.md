# PhysGrasp research run

With nine training objects per seed, the physics-informed policy averaged
**88.9% success at 12.90 N per finger** on the matched distribution. The
data-only policy averaged **86.1% at 17.78 N**. The paired force difference
was −4.88 N (95% scenario-bootstrap interval −6.59 to −3.20 N). Seed 11
drove the average force reduction. Its data-only policy selected the maximum
38 N on every matched case, while its physics-informed counterpart averaged
23.25 N. At the other two seeds, the physics-informed policy used slightly
more force.

The low-data policy also improved measured lift success under the joint gravity
and contact shift, from 50.0% to 65.3% at lower mean force. Both rates were
below the 85% operating target. The low-data prior slightly improved Brier
scores on IID and noisy inputs. The data-only model had lower Brier scores at
the two larger budgets. With all 60 training objects and matched inputs, the
analytical baseline achieved 91.7% success at 7.00 N, compared with 87.5% at
7.35 N for the physics-informed policy. Overall, the average low-data advantage
was sensitive to seed and did not extend consistently across training budgets.

## Study size

The research run used 480 training trials across 60 objects and 192 validation trials across 24 objects. Each object was swept across eight forces. The training budgets were 9, 24 and 60 objects, each evaluated with three seeds. Twenty policies produced 1,920 decisions across 96 held-out scenario–condition cases. Identical physical actions share their deterministic simulation trial. All force values below are commands per finger.

## Held-out lift and hold

Each cell gives binary success rate and mean force over all decisions. The learned policies here use all 60 training objects and average over the three seeds.

| Condition | Fixed force | Analytical | Data-only | Physics-informed |
| --- | ---: | ---: | ---: | ---: |
| Matched distribution | 95.8% / 18.00 N | 91.7% / 7.00 N | 90.3% / 6.97 N | 87.5% / 7.35 N |
| Noisy mass and friction | 95.8% / 18.00 N | 66.7% / 7.75 N | 66.7% / 7.69 N | 66.7% / 7.64 N |
| Unseen ellipsoids | 100.0% / 18.00 N | 87.5% / 5.75 N | 83.3% / 5.66 N | 90.3% / 5.92 N |
| Gravity and contact shift | 66.7% / 18.00 N | 45.8% / 7.00 N | 44.4% / 6.97 N | 54.2% / 7.35 N |

## Low-data closed-loop comparison

Each model used nine training objects per seed. Differences are physics-informed minus data-only. Brackets give 95% paired scenario-bootstrap intervals, with seed averages computed within each scenario.

| Condition | Data-only | Physics-informed | Success difference | Force difference |
| --- | ---: | ---: | ---: | ---: |
| Matched distribution | 86.1% / 17.78 N | 88.9% / 12.90 N | +2.8 pp [+0.0, +6.9] | -4.88 N [-6.59, -3.20] |
| Noisy mass and friction | 79.2% / 18.30 N | 81.9% / 13.94 N | +2.8 pp [-2.8, +8.3] | -4.35 N [-6.17, -2.57] |
| Unseen ellipsoids | 97.2% / 16.99 N | 98.6% / 11.61 N | +1.4 pp [-2.8, +5.6] | -5.38 N [-7.18, -3.40] |
| Gravity and contact shift | 50.0% / 17.78 N | 65.3% / 12.90 N | +15.3 pp [+6.9, +25.0] | -4.88 N [-6.59, -3.20] |

## Held-out prediction

Brier scores and ROC AUC are averaged across three training seeds. Lower Brier score and higher AUC indicate better probability and ranking performance, respectively.

| Input condition | Training objects | Data-only Brier | Physics Brier | Data-only AUC | Physics AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched distribution | 9 | 0.083 | 0.082 | 0.926 | 0.941 |
| Matched distribution | 24 | 0.044 | 0.060 | 0.960 | 0.962 |
| Matched distribution | 60 | 0.030 | 0.038 | 0.961 | 0.979 |
| Noisy mass and friction | 9 | 0.132 | 0.125 | 0.897 | 0.911 |
| Noisy mass and friction | 24 | 0.103 | 0.115 | 0.920 | 0.907 |
| Noisy mass and friction | 60 | 0.099 | 0.104 | 0.925 | 0.922 |

## Operating points and limits

The fixed policy selected 18.0 N. The analytical policy selected a safety factor of 1.02. 20 of 20 policies met the 85% validation target. Some achieved it by using the top of the force ladder. Held-out success was measured separately.

These results cover one set of sampled MuJoCo scenarios, with 24 cases per condition and three network training seeds. Intervals resample scenarios and hold the training seeds fixed. The gravity/contact shift combines two parameter changes, so its results describe their joint effect. The experiment did not test equivalence in lift success or performance on a physical robot.

The repository archives the resolved configuration, batch log, SQLite trials, weights, metrics, per-decision CSV, held-out probabilities and plots in runs/research. The README gives the reproduction commands.
