# PhysGrasp jaw release and retry validation

At 1.5× mass and friction estimate noise, the current noise-aware selector
held **68/80 fresh objects (85.0%)** on its first attempt. A guarded retry
with the jaw release fix held **72/80 (90.0%)**. It recovered four misses.
The legacy retry held **68/80**, with its jaws failing to open on every
initial miss.

## What jammed and what changed

In the repeatable box fixture, both finger slides compressed to about
−8 mm. The opposing fingertip pads remained in contact after the motors
commanded opening. The fixed release begins with the original opening
command. If the pads are still contacting each other after 120 ms and the
jaws remain below the opening threshold, it temporarily suppresses contact
between those pads. The mask preserves contacts with other geometries and
the explicitly assigned jaw–payload contacts. Normal contact handling is
restored once the jaws open to 35 mm per slider or the release window ends.

Release and regrasp run on a clone of the original failed attempt's full
MuJoCo integration state. The payload pose, velocity and simulation time
carry over. This gives the legacy and fixed release the same starting
state and preserves the first attempt as a paired comparator. Reapproach
requires open jaws and a settled payload within the reach envelope.
Reacquisition uses the settled payload position observed in the simulator.

## Fresh 1.5× noise comparison

The fresh cohort contained 40 boxes and 40 cylinders at 22 ms pad contact.
Each object had one noisy mass and friction estimate. Independent log-scale
noise used standard deviations of 0.45 for mass and 0.48 for friction.
The current noise-aware selector chose the first force for every arm of the
comparison. Both retry arms used the same alternate force, chosen by the
archived 1.5× noise model conditional on failure of the first command.

| Strategy | Completed lift and hold | Jaws reopened after a first-attempt miss |
| --- | ---: | ---: |
| Current selector, first attempt only | 68/80 (85.0%) | — |
| Current selector + legacy retry | 68/80 (85.0%) | 0/12 |
| Current selector + fixed release and retry | 72/80 (90.0%) | 12/12 |

With the fixed release, four of the 12 missed objects fell outside the
reacquisition envelope. Eight proceeded to a second grasp and four held.
The paired observed gain over stopping after the first attempt was
5.0 percentage points (descriptive 95% shape-stratified bootstrap interval
+1.25 to +10.0 points). The reliability estimate rests on four recovered
objects from one simulated cohort. The retry incurred 0.75 simulated seconds
for release on each miss and another 2.95 simulated seconds when it
proceeded to regrasp.

## Reproduce and use

```powershell
.venv/Scripts/python -m unittest discover -s tests
.venv/Scripts/python -u -m jaw_release.evaluate --current selection/soft_contact_selector.json --retry-selector strong_noise/soft_contact_1p5x.json --out runs/jaw-release
.venv/Scripts/python -m jaw_release.grasp --current selection/soft_contact_selector.json --retry-selector strong_noise/soft_contact_1p5x.json --object object.json --estimate estimate.json
```

For a single simulated grasp, the object JSON holds physical parameters and
the estimate JSON holds the geometry and estimated mass and friction supplied
to the selector. The archive includes the exact inputs, the three paired
outcomes, trial database, configuration, progress log, and aggregate metrics.
