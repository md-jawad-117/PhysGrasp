# PhysGrasp bounded fallback validation

The bounded fallback raised held-out success on abstaining objects at the
22 ms contact setting from **16/36 (44.4%) to 35/36 (97.2%)**, a paired
increase of 52.8 percentage points (95% object-bootstrap interval 36.1 to
69.4 points). Both fallbacks succeeded on 36/36 objects at nominal contact.
The bounded command averaged 8.34 N per finger on abstaining decisions.

Across all frozen-policy decisions at 22 ms, success rose from 80.0% to
83.4%. The fallback fired on 151 of 2,160 decisions, which limits its
effect on the overall rate. With both estimates noisy, bounded fallback
success was 32/36 and overall success was 71.4%. The new rule addresses
abstentions. Success under noisy estimates remains below the project’s
85% target.

## The force rule

When a policy abstains, estimate 1.25 × mass × gravity / (2 × friction), round up to the force ladder, and bound the command between 3 and 27 N per finger. The rule uses the same estimated mass and friction available before the grasp. Its force cap applies to abstentions. A model-approved command at the top of the ladder is counted separately from an automatic fallback.

The earlier robustness cohort provided the calibration data. We evaluated fixed bounded commands and bounded load-based rules. The prespecified selection metric maximized 22 ms contact success subject to nominal success within two percentage points of the legacy fallback. Ties favor higher nominal success and lower mean force. The selected rule's calibration rates were 100.0% nominal and 95.8% at 22 ms, compared with 87.5% and 54.2% for 38 N. These are calibration scores.

## Fresh paired test

The rule was frozen before generating 36 fresh objects, balanced between boxes and cylinders. Sixty frozen policies supplied their legacy choices. Both commands were executed in MuJoCo when the bounded fallback changed the action. Identical actions on the same physical case reuse a deterministic rollout. A total of 645 distinct rollouts covered 8,640 paired policy decisions.

The primary comparison is on abstaining decisions at a 22 ms contact time constant. Additional tests cover nominal contact, 26 ms contact, and 22 ms contact with joint mass and friction estimation noise. Success probabilities are averages over objects. Each object's success is the mean of its relevant policy outcomes. Intervals are descriptive 95% paired object-bootstrap intervals with the trained policies held fixed.

| Condition | Objects with abstentions | Abstaining decisions | 38 N success | Bounded success | Difference [95% interval] | Mean bounded force | Rescues / regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal contact, 12 ms | 36 | 151 | 100.0% | 100.0% | +0.0 pp [+0.0, +0.0] | 8.34 N | 0 / 0 |
| Softer contact, 22 ms | 36 | 151 | 44.4% | 97.2% | +52.8 pp [+36.1, +69.4] | 8.34 N | 74 / 0 |
| Softer contact, 26 ms | 36 | 151 | 47.2% | 94.4% | +47.2 pp [+30.6, +63.9] | 8.34 N | 61 / 3 |
| 22 ms with noisy inputs | 36 | 162 | 44.4% | 88.9% | +44.4 pp [+27.8, +61.1] | 10.04 N | 68 / 4 |

The all-decision denominator includes every policy, including ones that never abstain. Explicit maximum counts are eligible actions at 38 N.

| Condition | Legacy success | Bounded success | Difference [95% interval] | Explicit maximum commands |
| --- | ---: | ---: | ---: | ---: |
| Nominal contact, 12 ms | 87.1% | 87.1% | +0.0 pp [+0.0, +0.0] | 16 |
| Softer contact, 22 ms | 80.0% | 83.4% | +3.4 pp [+2.3, +4.7] | 16 |
| Softer contact, 26 ms | 75.9% | 78.6% | +2.7 pp [+1.6, +3.8] | 16 |
| 22 ms with noisy inputs | 68.5% | 71.4% | +3.0 pp [+1.6, +4.3] | 26 |

## Fixed-force comparison

The best fixed force meeting the calibration constraint was 12 N. It was
selected by the same calibration ranking. This secondary analysis compares
it and the previously tuned 18 N baseline on the same abstaining objects.
It used 31 additional MuJoCo rollouts for fixed-12 N actions that the
primary trial store did not already contain.

| Condition | 38 N | Fixed 12 N | Fixed 18 N | Load-based fallback |
| --- | ---: | ---: | ---: | ---: |
| Nominal contact, 12 ms | 36/36 | 34/36 | 36/36 | 36/36 |
| Softer contact, 22 ms | 16/36 | 33/36 | 31/36 | 35/36 |
| Softer contact, 26 ms | 17/36 | 29/36 | 24/36 | 34/36 |
| 22 ms with noisy inputs | 16/36 | 33/36 | 31/36 | 32/36 |

At 22 ms with nominal estimates, the load-based rule gained two successful
objects over fixed 12 N. With both estimates noisy, fixed 12 N succeeded on
one more object. That comparison is exploratory and uses the same cohort.
The load-based rule improved on the legacy maximum under every softer
contact condition tested, with weaker gains over a tuned fixed force.

## Reproduce and use

The source experiment, robustness replication, and additional seed panel supply the trained checkpoints and calibration trials. Follow the README and robustness report to regenerate those archives if needed. Run the following from the repository root.

```powershell
.venv/Scripts/python -m unittest discover -s tests
.venv/Scripts/python -u -m deployment.fallback evaluate --source-run runs/research --replication runs/replication --seed-panel runs/seed-panel --out runs/bounded-fallback
.venv/Scripts/python -m deployment.static_benchmark --primary runs/bounded-fallback --out runs/fallback-static
.venv/Scripts/python -m deployment.fallback select --source-run runs/research --calibration deployment/soft_contact_rule.json --policy data_0.15_11 --object object.json
```

The object input is JSON with shape (box, cylinder or ellipsoid), width, depth and height in meters, estimated mass in kilograms, and an estimated friction coefficient. The command prints the selected force per finger and whether the fallback was used. See runs/bounded-fallback for the candidate scores, configuration, recorded observations, paired decisions, trial database and metrics.
