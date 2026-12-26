"""Test a second noisy reading on a separate fresh object cohort."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from deployment.fallback import BoundedFallback, json_load
from physgrasp import data
from physgrasp.evaluate import write_csv
from physgrasp.sim import ObjectSpec
from selection.noise_aware import NoiseAwareSelector, SHAPES, load_ratio
from .selector import StrongSelector

SEED = 813376
PER_SHAPE = 24
MASS_SD, FRICTION_SD = .45, .48
CORRELATIONS = (0., .5)


def fuse(first, second, rho, mass_sd=MASS_SD, friction_sd=FRICTION_SD):
    if not 0 <= rho <= 1:
        raise ValueError("Expected nonnegative correlation no greater than one.")
    load_ratio(first)
    load_ratio(second)
    mass = float(np.exp((np.log(first.mass) + np.log(second.mass)) / 2))
    friction = float(np.exp((np.log(first.friction) + np.log(second.friction)) / 2))
    scale = np.sqrt((1+rho)/2)
    return replace(first, mass=mass, friction=friction), float(mass_sd*scale), float(friction_sd*scale)


def measure(spec, z):
    return replace(spec, mass=float(spec.mass*np.exp(MASS_SD*z[0])),
                   friction=float(spec.friction*np.exp(FRICTION_SD*z[1])))


def analyze(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["method"]][row["scenario"]] = row
    names = sorted(groups["current_single"])
    rng = np.random.default_rng([SEED, 3])
    strata = [[i for i, name in enumerate(names) if name.startswith(shape+"-")] for shape in SHAPES]
    idx = np.concatenate([rng.choice(s, (5000, len(s))) for s in strata], axis=1)
    arrays = {method: np.asarray([[rs[name][k] for k in ("success", "force_n")] for name in names])
              for method, rs in groups.items()}
    comparisons = {}
    for method, values in arrays.items():
        delta = values - arrays["current_single"]
        comparisons[method] = dict(success=float(values[:, 0].mean()),
                                   mean_force_n=float(values[:, 1].mean()),
                                   success_delta_vs_current=float(delta[:, 0].mean()),
                                   success_ci=np.percentile(delta[idx, 0].mean(axis=1), [2.5, 97.5]).tolist())
    return dict(objects=len(names), comparisons=comparisons)


def load_model(path, kind):
    record = json_load(path)
    record.pop("noise_sd")
    return (NoiseAwareSelector if kind == "current" else StrongSelector).restore(record)


def evaluate(args):
    current = load_model(args.current, "current")
    strong = load_model(args.strong, "strong")
    bounded_cfg = json_load(args.bounded_rule)
    bounded = BoundedFallback(**bounded_cfg["rule"])
    ladder = np.asarray(bounded_cfg["force_ladder_n"])
    files = [args.current, args.strong, args.bounded_rule]
    # Hash the rule inputs independently so relocating their directories keeps provenance stable.
    provenance = dict(seed=SEED, per_shape=PER_SHAPE, mass_log_sd=MASS_SD, friction_log_sd=FRICTION_SD,
                      correlations=list(CORRELATIONS),
                      selector_hashes=[data.file_digest([p]) for p in files],
                      code_sha256=data.file_digest([Path(__file__)]))
    rng = np.random.default_rng([SEED, 1])
    error = np.random.default_rng([SEED, 2])
    rows, observations = [], []
    with data.experiment(provenance, args.out) as (db, out):
        for shape in SHAPES:
            for index in range(PER_SHAPE):
                name = f"{shape}-{index:03d}"
                physical = replace(data.sample_object(rng, shape), contact_time=.022)
                z0, z1 = error.normal(size=(2, 2))
                first = measure(physical, z0)
                actions = dict(current_single=current.pick(first, MASS_SD, FRICTION_SD)[0],
                               strong_single=strong.pick(first, MASS_SD, FRICTION_SD)[0],
                               bounded=bounded.pick(first, ladder), fixed_12=12.)
                observed = {}
                for rho in CORRELATIONS:
                    second = measure(physical, rho*z0 + np.sqrt(1-rho*rho)*z1)
                    combined, m, f = fuse(first, second, rho)
                    for label, model in (("current", current), ("strong", strong)):
                        actions[f"{label}_two_rho_{rho}"] = model.pick(combined, m, f)[0]
                    observed[str(rho)] = dict(second=asdict(second), fused=asdict(combined))
                observations.append(dict(scenario=name, physical=asdict(physical), first=asdict(first),
                                         repeated=observed))
                results = {force: data.trial(db, "fresh_repeated_readings", name, physical, force)["success"]
                           for force in set(actions.values())}
                rows.extend(dict(scenario=name, method=k, force_n=v, success=results[v]) for k, v in actions.items())
                print(f"Complete {name}", flush=True)
        write_csv(out / "decisions.csv", rows)
        data.write_json(out / "observations.json", observations)
        trials, = db.execute("SELECT COUNT(*) FROM trials").fetchone()
        data.write_json(out / "metrics.json", analyze(rows) | {"trials": trials})


def select(args):
    model = load_model(args.model, args.model_kind)
    first, second = (ObjectSpec(**json_load(p)) for p in (args.first, args.second))
    estimate, m, f = fuse(first, second, args.correlation)
    force, score = model.pick(estimate, m, f)
    print(f"Force per finger: {force:.2f} N. Estimated success score: {score:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("evaluate")
    for name in ("current", "strong", "bounded-rule", "out"):
        run.add_argument(f"--{name}", required=True, type=Path)
    choose = modes.add_parser("select")
    for name in ("model", "first", "second"):
        choose.add_argument(f"--{name}", required=True, type=Path)
    choose.add_argument("--model-kind", choices=("current", "strong"), required=True)
    choose.add_argument("--correlation", type=float, required=True)
    args = parser.parse_args()
    (evaluate if args.mode == "evaluate" else select)(args)


if __name__ == "__main__":
    main()
