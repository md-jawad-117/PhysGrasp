"""Calibrate and test stronger single-shot force selection at 1.5× noise."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from deployment.fallback import BoundedFallback, json_load
from physgrasp import data
from physgrasp.evaluate import write_csv
from physgrasp.sim import ObjectSpec
from selection.noise_aware import NoiseAwareSelector, SHAPES, load_ratio
from validation.seed_panel import open_readonly
from .recovery import attempt_recovery


def features(spec):
    load_ratio(spec)  # Validate measurement inputs.
    return np.array([np.log(spec.mass), np.log(spec.friction), spec.width])


@dataclass
class StrongSelector:
    forces: np.ndarray
    features: np.ndarray
    shapes: np.ndarray
    labels: np.ndarray
    bandwidth: float
    joint_weight: float
    shape_weight: float
    width_bandwidth: float | None
    margin: float

    def weights(self, x, shape, mass_sd, friction_sd, exclude=None):
        if min(mass_sd, friction_sd) < 0 or not np.isfinite([mass_sd, friction_sd]).all():
            raise ValueError("Noise deviations must be finite and nonnegative.")
        delta = np.asarray(x)[..., None, :] - self.features
        dm, df, dw = np.moveaxis(delta, -1, 0)
        vm, vf = mass_sd**2 + self.bandwidth**2, friction_sd**2 + self.bandwidth**2
        ratio = (dm-df)**2 / (vm+vf)
        joint = dm**2/vm + df**2/vf
        logits = -.5*((1-self.joint_weight)*ratio + self.joint_weight*joint)
        if self.width_bandwidth is not None:
            logits -= .5*(dw/self.width_bandwidth)**2
        logits += np.where(np.asarray(shape)[..., None] == self.shapes, 0., np.log(self.shape_weight))
        if exclude is not None:
            logits[np.arange(len(exclude)), exclude] = -np.inf
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return weights / weights.sum(axis=-1, keepdims=True)

    def first_indices(self, probabilities):
        return (probabilities >= probabilities.max(axis=-1, keepdims=True)-self.margin).argmax(axis=-1)

    def pick(self, spec, mass_sd, friction_sd, failed_force=None):
        weights = self.weights(features(spec), spec.shape, mass_sd, friction_sd)
        if failed_force is None:
            p = weights @ self.labels
            index = self.first_indices(p)
        else:
            failed = np.flatnonzero(self.forces == failed_force)
            if len(failed) != 1:
                raise ValueError("The first force must be on the selector ladder.")
            failed = int(failed[0])
            conditioned = weights * (1-self.labels[:, failed])
            if conditioned.sum() > 1e-12:
                weights = conditioned / conditioned.sum()
            p = weights @ self.labels
            p[failed] = -np.inf
            index = p.argmax()
        return float(self.forces[index]), float(p[index])

    def export(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def restore(cls, artifact):
        return cls(**(artifact | {k: np.asarray(artifact[k]) for k in
                                  ("forces", "features", "shapes", "labels")}))


def pooled_calibration(archives, forces, db, contact_time):
    result = []
    for prefix, path, stage in archives:
        previous = defaultdict(dict)
        with open_readonly(path / "trials.sqlite") as source:
            for name, force, spec, outcome in source.execute(
                    "SELECT scenario, force_n, spec, result FROM trials WHERE stage=? ORDER BY scenario, force_n",
                    (stage,)):
                previous[name][force] = (ObjectSpec(**json.loads(spec)), json.loads(outcome))
        for index, (name, rows) in enumerate(previous.items(), 1):
            physical = next(iter(rows.values()))[0]
            if physical.contact_time != contact_time or any(spec != physical for spec, _ in rows.values()):
                raise ValueError(f"Calibration physics differs in {prefix}/{name}.")
            full_name = f"{prefix}-{name}"
            labels = [rows[f][1]["success"] if f in rows else
                      data.trial(db, "complete_calibration", full_name, physical, float(f))["success"]
                      for f in forces]
            result.append((full_name, physical, labels))
            if index % 12 == 0:
                print(f"Calibration {prefix} {index}/{len(previous)}", flush=True)
    return result


def tune(cases, forces, protocol):
    names, specs, labels = zip(*cases, strict=True)
    x = np.array([features(s) for s in specs])
    shape = np.array([s.shape for s in specs])
    y = np.array(labels)
    rng = np.random.default_rng([protocol["seed"], 17])
    repeated = np.repeat(np.arange(len(cases)), protocol["calibration_draws"])
    noisy = x[repeated].copy()
    m, f = [protocol[k] for k in ("mass_log_sd", "friction_log_sd")]
    noisy[:, :2] += rng.normal(size=(len(repeated), 2)) * [m, f]
    scores = []
    for bandwidth, joint, shape_weight, width in product((.14, .28), (0., .5, 1.), (.5, 1.), (None, .018)):
        model = StrongSelector(forces, x, shape, y, bandwidth, joint, shape_weight, width, 0.)
        p = model.weights(noisy, shape[repeated], m, f, exclude=repeated) @ y
        for margin in (0., .025, .05, .08):
            model.margin = margin
            indices = model.first_indices(p)
            scores.append(dict(bandwidth=bandwidth, joint_weight=joint, shape_weight=shape_weight,
                               width_bandwidth=width, margin=margin,
                               success=float(y[repeated, indices].mean()),
                               mean_force_n=float(forces[indices].mean())))
    best = min(scores, key=lambda r: (-r["success"], r["mean_force_n"]))
    settings = {k: v for k, v in best.items() if k not in ("success", "mean_force_n")}
    return StrongSelector(forces, x, shape, y, **settings), dict(chosen=best, candidates=scores,
                                                               calibration_scenarios=list(names))


def summarize(rows, protocol):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["method"]][row["scenario"]] = row
    names = sorted(grouped["strong_selector"])
    keys = ("first_success", "eventual_success", "first_force_n", "executed_retry")
    arrays = {method: np.asarray([[calls[n][k] for k in keys] for n in names])
              for method, calls in grouped.items()}
    rng = np.random.default_rng([protocol["seed"], 3])
    strata = [[i for i, name in enumerate(names) if name.startswith(shape + "-")] for shape in SHAPES]
    idx = np.concatenate([rng.choice(s, (protocol["bootstrap_samples"], len(s))) for s in strata if s], axis=1)
    summaries = {method: dict(zip(keys, x.mean(0).tolist(), strict=True)) for method, x in arrays.items()}
    comparisons = {}
    for method, x in arrays.items():
        if method == "strong_selector":
            continue
        delta = arrays["strong_selector"] - x
        confidence = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5], axis=0).T
        comparisons[method] = {key: dict(delta=float(diff), ci=bounds.tolist())
                               for key, diff, bounds in zip(keys, delta.mean(0), confidence, strict=True)}
    return dict(objects=len(names), summaries=summaries, comparisons=comparisons)


def cached_retry(db, name, physical, first, second):
    serialized = json.dumps(asdict(physical), sort_keys=True)
    args = (name, first, second)
    saved = db.execute("SELECT spec, result FROM retries WHERE scenario=? AND first=? AND second=?", args).fetchone()
    if saved:
        if saved[0] != serialized:
            raise ValueError(f"Recovery spec differs for {name}.")
        return json.loads(saved[1])
    result = attempt_recovery(physical, first, second)
    with db:
        db.execute("INSERT INTO retries VALUES (?, ?, ?, ?, ?)", (*args, serialized, json.dumps(result)))
    return result


def evaluate(args):
    protocol = json_load(args.config)
    old = json_load(args.previous / "run_config.json")["config"]["protocol"]
    prior = json_load(args.replication / "run_config.json")["config"]
    if protocol["seed"] in (old["seed"], prior["protocol"]["seed"], prior["source_run"]["config"]["seed"]):
        raise ValueError("Use a new testing seed.")
    files = [args.previous / "trials.sqlite", args.previous / "run_config.json",
             args.replication / "trials.sqlite", args.replication / "run_config.json"]
    bounded_cfg = json_load(args.bounded_rule)
    existing = json_load(args.previous / "selector.json")
    existing.pop("noise_sd")
    current = NoiseAwareSelector.restore(existing)
    bounded = BoundedFallback(**bounded_cfg["rule"])
    full_ladder = np.asarray(bounded_cfg["force_ladder_n"])
    forces = full_ladder[full_ladder <= protocol["force_cap_n"]]
    if not np.array_equal(current.forces, forces) or 12. not in forces:
        raise ValueError("Expected one shared comparison ladder containing 12 N.")
    provenance = dict(protocol=protocol, earlier_trials_sha256=data.file_digest(files),
                      comparators_sha256=data.file_digest([args.bounded_rule, args.previous / "selector.json"]),
                      study_sha256=data.file_digest([Path(__file__), Path(__file__).with_name("recovery.py")]))
    with data.experiment(provenance, args.out) as (db, out):
        cases = pooled_calibration((("replication", args.replication, "contact"),
                                    ("previous", args.previous, "soft")), forces, db, protocol["contact_time"])
        selector, tuning = tune(cases, forces, protocol)
        m, f = [protocol[k] for k in ("mass_log_sd", "friction_log_sd")]
        data.write_json(out / "selector.json", selector.export() | {"noise_sd": {"mass": m, "friction": f}})
        data.write_json(out / "calibration.json", tuning)
        print(f'Frozen selector: {tuning["chosen"]}. Testing fresh objects.', flush=True)
        db.execute("""CREATE TABLE IF NOT EXISTS retries
                   (scenario TEXT, first REAL, second REAL, spec TEXT, result TEXT,
                    PRIMARY KEY (scenario, first, second))""")
        rng = np.random.default_rng([protocol["seed"], 1])
        noise = np.random.default_rng([protocol["seed"], 2])
        rows, observations = [], []
        for shape in SHAPES:
            for index in range(protocol["objects_per_shape"]):
                name = f"{shape}-{index:03d}"
                physical = replace(data.sample_object(rng, shape), contact_time=protocol["contact_time"])
                z, v = noise.normal(size=2)
                estimate = replace(physical, mass=float(physical.mass*np.exp(m*z)),
                                   friction=float(physical.friction*np.exp(f*v)))
                observations.append(dict(scenario=name, physical=asdict(physical), estimate=asdict(estimate)))
                actions = (("strong_selector", selector.pick(estimate, m, f)[0]),
                           ("current_noise_aware", current.pick(estimate, m, f)[0]),
                           ("bounded", bounded.pick(estimate, full_ladder)),
                           ("fixed_12", 12.))
                for method, first in actions:
                    before = data.trial(db, "fresh", name, physical, first)["success"]
                    second, recovered, executed, status = None, 0, 0, "first_pass"
                    if not before:
                        second, _ = selector.pick(estimate, m, f, failed_force=first)
                        outcome = cached_retry(db, name, physical, first, second)
                        if outcome["first_success"] != before:
                            raise RuntimeError("Recovery replay changed first-attempt outcome.")
                        recovered = outcome["second_success"]
                        status = outcome["status"]
                        executed = int(status in ("regrasped", "regrasp_failed"))
                    rows.append(dict(scenario=name, method=method, first_force_n=first, first_success=before,
                                     second_force_n=second, executed_retry=executed,
                                     eventual_success=int(before or recovered), status=status))
                print(f"Complete {name}", flush=True)
        write_csv(out / "decisions.csv", rows)
        data.write_json(out / "observations.json", observations)
        metrics = summarize(rows, protocol)
        metrics["calibration_objects"] = len(cases)
        metrics["trials"] = dict(db.execute("SELECT stage, COUNT(*) FROM trials GROUP BY stage"))
        metrics["retry_rollouts"], = db.execute("SELECT COUNT(*) FROM retries").fetchone()
        data.write_json(out / "metrics.json", metrics)


def deploy(args):
    artifact = json_load(args.model)
    noise = artifact.pop("noise_sd")
    selector = StrongSelector.restore(artifact)
    force, score = selector.pick(ObjectSpec(**json_load(args.object)), noise["mass"], noise["friction"],
                                 args.failed_force)
    print(json.dumps(dict(force_n=force, expected_success=score)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("evaluate")
    for name in ("replication", "previous", "bounded-rule", "out"):
        run.add_argument(f"--{name}", required=True, type=Path)
    run.add_argument("--config", type=Path, default=Path(__file__).with_name("protocol.json"))
    select = modes.add_parser("select")
    select.add_argument("--model", required=True, type=Path)
    select.add_argument("--object", required=True, type=Path)
    select.add_argument("--failed-force", type=float)
    args = parser.parse_args()
    (evaluate if args.mode == "evaluate" else deploy)(args)


if __name__ == "__main__":
    main()
