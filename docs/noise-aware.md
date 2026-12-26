# PhysGrasp noise-aware force selection

With softer contact and standard estimate noise, the noise-aware selector
held **44/48 objects (91.7%) at 9.75 N per finger**. The standalone bounded
rule held **39/48 (81.3%) at 10.06 N**, and fixed 12 N held **40/48 (83.3%)**.
The paired success difference was +10.4 percentage points versus the
bounded rule (95% object-bootstrap interval +2.1 to +18.8 points), and
+8.3 points versus fixed 12 N (0.0 to +18.8 points).

The same selector with uncertainty set to zero held 40/48 on the primary
condition. Including uncertainty recovered four objects. At 1.5× estimate
noise, the noise-aware selector held 41/48, versus 39/48 for the bounded rule
and 40/48 for fixed 12 N. Both paired success intervals include zero in that
stress test. These results support trying the noise-aware mode for this
soft-contact simulation profile while keeping stronger-noise performance
under evaluation.

## Selector and study design

The selector uses the log mass-to-friction ratio as a proxy for Coulomb grip demand. Independent mass and friction noise contributes its variance to the uncertainty in that ratio. For each force, the model averages archived outcomes weighted by how compatible their ratios are with the observed estimate. A fitted bandwidth covers residual variation in the simulation. Each candidate force has its own estimated success probability, which allows a higher force to have a lower score.

The controller chooses the lowest ladder force within the calibrated margin of the best score. The search stops at 27 N per finger. Calibration used the complete 22 ms force ladders from the previous 24-object robustness cohort. Each candidate was scored under 32 simulated noisy observations per archived object, with that object's entire force ladder held out. The rule was frozen before drawing the fresh cohort. The selected log-ratio bandwidth was 0.28, cross-shape weight 1.00, and probability margin 0.08. Its cross-validated calibration success was 78.1%. The scores guide selection and have no deployment-confidence interpretation.

Forty-eight fresh objects, balanced between boxes and cylinders, produced 563 unique MuJoCo rollouts and 12,288 policy decisions. All methods see the same estimate for each case. The primary condition combines a 22 ms contact time constant with independent zero-mean log noise of 0.30 for mass and 0.32 for friction. The 1.5× stress scales the same draws. Nominal contact uses 12 ms. The bounded rule is the current load-based fallback applied directly. The current policy stack is the mean across 60 frozen policies that use that rule only when they abstain. The zero-noise ablation uses the same fitted selector and observed inputs with its runtime noise terms set to zero.

## Fresh results

Each cell gives success rate and mean command force per finger, including failed lifts.

| Condition | Noise-aware | Bounded rule | Fixed 12 N | Zero-noise ablation | Current policy stack |
| --- | ---: | ---: | ---: | ---: | ---: |
| Softer contact, standard noise | 91.7% / 9.75 N | 81.2% / 10.06 N | 83.3% / 12.00 N | 83.3% / 10.02 N | 75.1% / 9.98 N |
| Softer contact, 1.5× noise | 85.4% / 9.75 N | 81.2% / 11.73 N | 83.3% / 12.00 N | 83.3% / 11.75 N | 71.5% / 11.30 N |
| Softer contact, clean estimates | 93.8% / 8.16 N | 91.7% / 7.83 N | 83.3% / 12.00 N | 93.8% / 8.16 N | 79.8% / 8.03 N |
| Nominal contact, standard noise | 97.9% / 9.75 N | 93.8% / 10.06 N | 91.7% / 12.00 N | 95.8% / 10.02 N | 85.9% / 9.98 N |

## Paired comparisons on the primary condition

Differences are noise-aware minus comparator. Intervals describe 95% paired bootstrap resampling of the fresh objects within shape, with trained policies held fixed. Treat them as exploratory simulation intervals. They do not capture uncertainty from a different calibration cohort or deployment on a physical gripper.

| Comparator | Success difference [95% interval] | Mean force difference [95% interval] |
| --- | ---: | ---: |
| Zero-noise ablation | +8.3 pp [+2.1, +16.7] | -0.27 N [-1.11, +0.46] |
| Bounded rule | +10.4 pp [+2.1, +18.8] | -0.31 N [-1.29, +0.56] |
| Fixed 12 N | +8.3 pp [+0.0, +18.8] | -2.25 N [-3.90, -0.44] |
| Current policy stack | +16.6 pp [+8.5, +24.9] | -0.23 N [-0.95, +0.42] |

## Reproduce and use

Run from the repository root with the original research, robustness, and seed-panel archives available. The fitted selector is exported as a small JSON model.

```powershell
.venv/Scripts/python -m unittest discover -s tests
.venv/Scripts/python -u -m selection.noise_aware evaluate --source-run runs/research --calibration runs/replication --bounded-rule deployment/soft_contact_rule.json --seed-panel runs/seed-panel --out runs/noise-aware
.venv/Scripts/python -m selection.noise_aware select --model selection/soft_contact_selector.json --object object.json
```

The object JSON uses the same estimated geometry, mass, and friction fields as the deployment selector. Optional flags supply the standard deviations of the log-scale measurement errors. The CLI defaults to the standard test noise. The archive contains the frozen model, candidate calibration scores, exact observations, individual decisions, MuJoCo outcomes, and summary metrics.
