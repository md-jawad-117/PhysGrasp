<h1 align="center">🤖 PhysGrasp: Physics-Informed Grasp Force Selection</h1>

<p align="center">PhysGrasp is a MuJoCo research prototype for a Franka Panda arm. It tests how much force the gripper needs to pick up a rigid object when the robot has noisy estimates of its mass and friction.</p>

<p align="center">The arm approaches the object from above, pinches it, lifts it, and checks whether it can hold it. After a miss, the recovery controller can release the jaws, locate the settled object in the simulator, and try once more.</p>

---

<h2 align="center">🎬 Simulator demo</h2>

<p align="center"><img src="assets/demo/jaw-release.gif" alt="MuJoCo replay of the same failed Panda grasp with legacy release on the left and fixed release with a successful retry on the right" width="100%"></p>

<p align="center">Replay of held-out case <code>box-018</code> at 1.5× estimate noise. Both panels start with the same failed <strong>8 N per finger</strong> attempt. On the left, the legacy jaws stay wedged. On the right, the fixed release opens the jaws and an <strong>18 N per finger</strong> retry lifts and holds the box.</p>

## 🎯 Goal of the work

- Select the lowest practical closing force for a top-down pinch.
- Compare a physics-informed predictor against data-only, analytical, and fixed-force baselines.
- Measure what happens when mass and friction estimates are inaccurate or the simulated contact properties change.
- Recover from a failed grasp when the jaws can open and the settled object remains within reach.

## ✨ Features

| Feature | What it does |
| --- | --- |
| Scripted Panda grasp | Approaches, pinches, lifts, and holds boxes, cylinders, and ellipsoids. |
| Force selection | Chooses from a discrete force ladder and measures commands in newtons per finger. |
| Noise-aware selection | Scores individual forces using calibration examples weighted by the uncertainty in estimated mass and friction. |
| Bounded fallback | Uses a load-based command between 3 and 27 N per finger when a confidence-based policy abstains. |
| Guarded retry | Releases wedged pads, checks jaw opening and the settled object pose, then tries one alternate force. |
| Reproducible evaluation | Stores simulation trials, configurations, seeds, model checkpoints, and paired comparisons. |

## 🧰 What we used

| Component | Technology | Role |
| --- | --- | --- |
| Physics and robot | MuJoCo + Franka Panda from MuJoCo Menagerie | Contact, motion, and the top-down pinch scene. |
| Control and estimation | Python + NumPy | Inverse kinematics, candidate force scoring, and retry logic. |
| Learned baselines | PyTorch on CPU | Training data-only and physics-informed grasp-success predictors. |
| Experiments and plots | SQLite + Matplotlib | Resumable trial storage, metrics, and comparison plots. |

## 🧩 How it works

1. **Estimate the load.** The selector receives the nominal grasp geometry and estimates of object mass and friction.
2. **Choose a force.** The policy scores candidate commands. The research model tests a Coulomb-inspired prior based on the ratio `2 × friction × force / (mass × gravity)`.
3. **Execute and check the grasp.** The arm approaches, closes, and lifts. A hold passes when the object stays at least 0.10 m above its start and both jaws remain in contact throughout the sampled 0.55 s hold.
4. **Recover after a miss.** The controller opens the jaws. If the opposing pads are wedged in MuJoCo, a temporary release filter clears their mutual contact. Normal contact handling resumes before the guarded reapproach.

## 📊 Selected results

| Held-out simulation | Comparison | Lift-and-hold success |
| --- | --- | --- |
| Softer contact with standard estimate noise, 48 objects | Noise-aware selector, bounded fallback, fixed 12 N | **44/48**, 39/48, 40/48 |
| Softer contact with 1.5× estimate noise, 80 fresh objects | Current selector, current selector with fixed release and one retry | **68/80 (85%) → 72/80 (90%)** |

In the 80-object retry study, the fixed release reopened the jaws after all 12 first-attempt misses. Four retries held the object. These are measurements from the specified MuJoCo scenes and noise model.

## 📁 Project structure

```text
PhysGrasp/
├── assets/
│   ├── demo/           # Simulator replay and the paired demo inputs
│   └── franka_emika_panda/
├── configs/            # Smoke and research study profiles
├── physgrasp/          # Simulator, data, training, evaluation, and media
├── deployment/        # Calibrated bounded fallback
├── selection/         # Noise-aware selector and calibration
├── strong_noise/      # Higher-noise selector and repeat-reading study
├── jaw_release/       # Same-world release, retry, and paired evaluation
├── validation/        # Independent robustness and seed studies
├── tests/             # Unit and MuJoCo regression tests
└── docs/              # Study reports and reproduction commands
```

## ⚙️ Setup on Windows

Use 64-bit Python 3.12. Run the following in PowerShell from the repository root.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m unittest discover -s tests
```

On macOS and Linux, use `.venv/bin/python` in place of `.venv/Scripts/python`. Both paths run Python from `.venv`, the project's virtual environment. Simulation trials run without a window. Rendering a new GIF requires OpenGL.

## ▶️ Run the grasp shown above

This reloads the physical object and noisy estimate used in the GIF, runs the current selector and a guarded retry, then prints the measured outcome as JSON.

```powershell
.venv/Scripts/python -m jaw_release.grasp --current selection/soft_contact_selector.json --retry-selector strong_noise/soft_contact_1p5x.json --object assets/demo/box-018-object.json --estimate assets/demo/box-018-estimate.json
```

To generate the simple side-by-side weak and strong force visualization, run `.venv/Scripts/python -m physgrasp demo --out runs/demo`.

## 🔬 Reproduce the experiments

```powershell
.venv/Scripts/python -u -m physgrasp run --config configs/smoke.json --out runs/smoke
.venv/Scripts/python -u -m physgrasp run --config configs/research.json --out runs/research
.venv/Scripts/python -m physgrasp plot --out runs/research
```

Use `generate` in place of `run` to stop after the training and validation sweeps. Use the same output directory and configuration to resume a run. Each run is configured for one active writer.

| Report | What it covers |
| --- | --- |
| [Initial study](docs/results.md) | Baseline comparison across data budgets and held-out conditions. |
| [Independent robustness](docs/robustness.md) | Contact and sensor stress tests, plus 20 additional training seeds. |
| [Bounded fallback](docs/bounded-fallback.md) | Replacing the 38 N abstention action and benchmarking fixed 12 N. |
| [Noise-aware selection](docs/noise-aware.md) | Accounting for uncertain mass and friction. |
| [High-noise tests](docs/strong-noise.md) | 1.5× noise and the repeat-reading comparison. |
| [Jaw release and retry](docs/jaw-release.md) | Mechanism, paired fresh-object outcomes, and reproduction. |

Generated logs, datasets, and checkpoints live under `runs/`. Run configuration, manifests, and the trial database record the provenance of each experiment.
