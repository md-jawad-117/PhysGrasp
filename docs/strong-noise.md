# PhysGrasp at 1.5× estimate noise

The expanded selector matched the existing noise-aware selector on the
60-object primary test at **53/60**. It used **11.95 N per finger versus
9.93 N**. Both were ahead of the bounded rule and fixed 12 N at **49/60**
each. The paired difference against the current selector was 0.0 percentage
points, with a 95% object-bootstrap interval from −6.7 to +6.7 points.

On the separate 48-object cohort used to test repeated readings, the expanded
selector's one-reading setting held **42/48**, compared with **37/48** for
the current one-reading selector, **38/48** for the bounded rule, and
**37/48** for fixed 12 N. It used 12.58 N versus 10.63 N for the current
selector. The two cohorts show a tradeoff. The expanded rule used more force
in both, and the observed reliability gain depended on the cohort.

## Expanded calibration and primary comparison

Both tests used 22 ms pad contact, with independent log-scale errors of 0.45
for mass and 0.48 for friction in each individual reading. All first-attempt
comparators received the same single noisy estimate per object. Both fresh
cohorts were balanced between boxes and cylinders.

Calibration used the 24 objects from the robustness run and 48 objects from
the prior noise-aware run. We ran 64 missing force trials to complete those
ladders through 27 N. The fitting search evaluated load ratio, separate
mass and friction likelihoods, shape, and jaw-axis width. It used 32 high-noise
draws per calibration object and excluded that entire object from each
corresponding prediction. The selected model used the load ratio, a 0.14
smoothing bandwidth, half weight across shapes, and a width bandwidth of
0.018 m. It selected the highest estimated success score on the bounded
ladder. Separate mass and friction likelihoods were available in the search.
The selected weight on them was zero.

| Selector | First attempt | Mean first force per finger | With the same optional recovery |
| --- | ---: | ---: | ---: |
| Expanded selector | 53/60 | 11.95 N | 53/60 |
| Current noise-aware | 53/60 | 9.93 N | 53/60 |
| Bounded fallback rule | 49/60 | 9.73 N | 49/60 |
| Fixed 12 N | 49/60 | 12.00 N | 50/60 |

The comparison used 176 unique first-attempt MuJoCo rollouts. Identical force
commands on the same simulated object reuse the same trajectory. Compared with
the bounded rule, the expanded rule's first-attempt gain was 6.7 percentage
points (95% paired object-bootstrap interval −3.3 to +16.7). Compared with
fixed 12 N, the gain was 6.7 points (−1.7 to +16.7). Intervals resample cases
within shape and hold calibration fixed.

## What prevented recovery

After a failed hold, the recovery policy picks a different force using
calibration examples that failed at the first force. In MuJoCo, the original
world stays live. The arm opens its fingers and waits for the object to
settle, then checks jaw travel, reach, and motion before descending. The
recovery uses the simulated settled object center as pose feedback.

The release check stopped 25 of 28 distinct failed-grasp recovery sequences
because the jaws did not open sufficiently. Two regrasp attempts failed and
one succeeded. The guarded run reused unchanged first-attempt trajectories
and reran all recovery trajectories. The guard was prompted by a separate
control fixture that showed the jaws could remain closed after the opening
command. This recovery mechanism gave no additional successful objects for
either learned selector in the fresh test.

## Separate repeat-measurement test

The 48-object cohort used its own fresh sampling seed. All one-reading
comparators used the same first measurement. For the two-reading arms,
each individual reading had the same 1.5× noise, and the errors in a second
reading were simulated with either zero or 0.5 correlation with the first.
Fusion averages the two log estimates and uses the corresponding variance.
The candidates and models were frozen for this study.

| Selector and readings | Successful grasps | Mean force per finger |
| --- | ---: | ---: |
| Current noise-aware, one | 37/48 | 10.63 N |
| Expanded selector, one | 42/48 | 12.58 N |
| Bounded fallback, one | 38/48 | 10.90 N |
| Fixed 12 N | 37/48 | 12.00 N |
| Current noise-aware, two independent | 39/48 | 10.42 N |
| Current noise-aware, two with error correlation 0.5 | 40/48 | 10.33 N |
| Expanded selector, two independent | 41/48 | 12.21 N |
| Expanded selector, two with error correlation 0.5 | 41/48 | 12.33 N |

The repeat-measurement study used 141 distinct MuJoCo runs. Neither
two-reading setting improved the expanded selector's observed success.
The one-reading expanded rule gained 10.4 percentage points over the current
one-reading rule in this cohort (95% paired interval +2.1 to +18.8). This
follow-up was run after observing the primary tie. The sensor repeats are
simulated perturbations, with no hardware measurement of their correlation.

## Reproduce

```powershell
.venv/Scripts/python -m unittest discover -s tests
.venv/Scripts/python -u -m strong_noise.selector evaluate --replication runs/replication --previous runs/noise-aware --bounded-rule deployment/soft_contact_rule.json --out runs/strong-noise
.venv/Scripts/python -u -m strong_noise.repeated_readings evaluate --current selection/soft_contact_selector.json --strong runs/strong-noise/selector.json --bounded-rule deployment/soft_contact_rule.json --out runs/repeated-readings
.venv/Scripts/python -m strong_noise.selector select --model strong_noise/soft_contact_1p5x.json --object object.json
```

The single-reading selector is available as an explicit operating mode. The
archives contain the calibrated model, decisions, noisy observations,
per-attempt MuJoCo outcomes, recoveries and summaries.
