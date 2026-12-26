"""Fit and prospectively test an uncertainty-aware force selector."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from deployment.fallback import BoundedFallback, json_load, policy_set, select_force
from physgrasp import data
from physgrasp.evaluate import write_csv
from physgrasp.sim import ObjectSpec
from validation.seed_panel import open_readonly

SHAPES = ("box", "cylinder")
STANDARD = "soft_noisy"


def load_ratio(spec):
    if not np.isfinite([spec.mass, spec.friction]).all() or min(spec.mass, spec.friction) <= 0:
        raise ValueError("Mass and friction must be finite and positive.")
    # The Coulomb force is proportional to this ratio.
    return np.log(spec.mass) - np.log(spec.friction)


@dataclass
class NoiseAwareSelector:
    forces: np.ndarray
    loads: np.ndarray
    shapes: np.ndarray
    labels: np.ndarray
    bandwidth: float
    shape_weight: float
    probability_margin: float

    def scores(self, loads, shapes, ratio_sd, exclude=None):
        sigma = np.hypot(ratio_sd, self.bandwidth)
        logits = -0.5 * ((np.asarray(loads)[..., None] - self.loads) / sigma)**2
        logits += np.where(np.asarray(shapes)[..., None] == self.shapes, 0., np.log(self.shape_weight))
        if exclude is not None:
            logits[np.arange(len(exclude)), exclude] = -np.inf
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return (weights @ self.labels) / weights.sum(axis=-1, keepdims=True)

    def indices(self, probabilities):
        acceptable = probabilities >= probabilities.max(axis=-1, keepdims=True) - self.probability_margin
        return acceptable.argmax(axis=-1)

    def pick(self, estimate, mass_sd, friction_sd):
        if min(mass_sd, friction_sd) < 0 or not np.isfinite([mass_sd, friction_sd]).all():
            raise ValueError("Expected finite, nonnegative log-scale noise.")
        p = self.scores(load_ratio(estimate), estimate.shape, np.hypot(mass_sd, friction_sd))
        choice = int(self.indices(p))
        return float(self.forces[choice]), float(p[choice])

    def export(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def restore(cls, artifact):
        arrays = {k: np.asarray(artifact[k]) for k in ("forces", "loads", "shapes", "labels")}
        return cls(**(artifact | arrays))


def calibration_cases(previous, forces):
    with open_readonly(previous / "trials.sqlite") as db:
        groups = defaultdict(list)
        for name, force, spec, result in db.execute(
                "SELECT scenario, force_n, spec, result FROM trials WHERE stage = 'contact' "
                "ORDER BY scenario, force_n"):
            if force in forces:
                groups[name].append((force, ObjectSpec(**json.loads(spec)), json.loads(result)["success"]))
    cases = []
    for name, rows in groups.items():
        if [r[0] for r in rows] != forces.tolist():
            raise ValueError(f"Incomplete calibration ladder for {name}.")
        spec = rows[0][1]
        if any(row[1] != spec for row in rows):
            raise ValueError(f"Mixed physical parameters for {name}.")
        cases.append((name, spec, [r[2] for r in rows]))
    if len(cases) < 2:
        raise ValueError("At least two calibration objects are required.")
    return cases


def fit_selector(cases, forces, protocol):
    names, specs, labels = zip(*cases, strict=True)
    loads = np.array([load_ratio(spec) for spec in specs])
    shapes = np.array([spec.shape for spec in specs])
    outcomes = np.array(labels)
    rng = np.random.default_rng([protocol["seed"], 17])
    n = protocol["calibration_draws"]
    repeated = np.repeat(np.arange(len(cases)), n)
    base_scale = np.hypot(protocol["mass_log_sd"], protocol["friction_log_sd"])
    scale = np.tile(np.linspace(.75, protocol["strong_noise_scale"], n), len(cases)) * base_scale
    noisy_load = loads[repeated] + rng.normal(size=len(repeated)) * scale
    candidates = []
    for bandwidth, shape_weight in product((.12, .28, .50), (.5, 1.)):
        candidate = NoiseAwareSelector(forces, loads, shapes, outcomes, bandwidth, shape_weight, 0.)
        for margin in (0., .02, .05, .08, .12):
            candidate.probability_margin = margin
            probabilities = candidate.scores(noisy_load, shapes[repeated], scale[:, None], exclude=repeated)
            commands = candidate.indices(probabilities)
            candidates.append(dict(bandwidth=bandwidth, shape_weight=shape_weight, probability_margin=margin,
                                   success=float(outcomes[repeated, commands].mean()),
                                   mean_force_n=float(forces[commands].mean())))
    best = min(candidates, key=lambda r: (-r["success"], r["mean_force_n"], r["bandwidth"]))
    selector = NoiseAwareSelector(forces, loads, shapes, outcomes, best["bandwidth"],
                                  best["shape_weight"], best["probability_margin"])
    return selector, dict(calibration_scenarios=list(names), chosen=best, candidates=candidates)


def fresh_cases(protocol):
    sampler = np.random.default_rng([protocol["seed"], 1])
    noise = np.random.default_rng([protocol["seed"], 2])
    for shape in SHAPES:
        for index in range(protocol["objects_per_shape"]):
            spec = data.sample_object(sampler, shape)
            soft = replace(spec, contact_time=protocol["contact_time"])
            z_mass, z_friction = noise.normal(size=2)
            m, f = (protocol[k] for k in ("mass_log_sd", "friction_log_sd"))
            strength = protocol["strong_noise_scale"]
            estimated = replace(spec, mass=float(spec.mass * np.exp(m*z_mass)),
                                friction=float(spec.friction * np.exp(f*z_friction)))
            strong = replace(spec, mass=float(spec.mass * np.exp(strength*m*z_mass)),
                             friction=float(spec.friction * np.exp(strength*f*z_friction)))
            yield f"{shape}-{index:03d}", (
                (STANDARD, "soft", soft, estimated, m, f),
                ("soft_strong_noise", "soft", soft, strong, strength*m, strength*f),
                ("soft_clean", "soft", soft, spec, 0., 0.),
                ("nominal_noisy", "nominal", spec, estimated, m, f),
            )


def summarize(rows, protocol):
    groups = defaultdict(dict)
    for row in rows:
        grouped = groups[row["condition"]].setdefault(row["method"], defaultdict(list))
        grouped[row["scenario"]].append(row)
    rng = np.random.default_rng([protocol["seed"], 3])
    results = {}
    for condition, methods in groups.items():
        names = sorted(methods["noise_aware"])
        strata = [[i for i, n in enumerate(names) if n.startswith(shape + "-")] for shape in SHAPES]
        draws = [rng.choice(s, size=(protocol["bootstrap_samples"], len(s))) for s in strata if s]
        indices = np.concatenate(draws, axis=1)
        values = {method: np.array([[np.mean([r[k] for r in cases[name]]) for k in ("success", "force_n")]
                                    for name in names]) for method, cases in methods.items()}
        summaries = {method: dict(success=float(v[:, 0].mean()), force_n=float(v[:, 1].mean()))
                     for method, v in values.items()}
        comparisons = {}
        for method, v in values.items():
            if method == "noise_aware":
                continue
            delta = values["noise_aware"] - v
            paired_ci = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5], axis=0)
            comparisons[method] = dict(success_delta=float(delta[:, 0].mean()),
                                       force_delta_n=float(delta[:, 1].mean()),
                                       success_ci=paired_ci[:, 0].tolist(),
                                       force_ci_n=paired_ci[:, 1].tolist(),
                                       improved_objects=int((delta[:, 0] > 0).sum()),
                                       worsened_objects=int((delta[:, 0] < 0).sum()))
        results[condition] = dict(objects=len(names), methods=summaries, comparisons=comparisons)
    return results


def evaluate(args):
    torch.set_num_threads(1)
    protocol = json_load(args.config)
    prior = json_load(args.calibration / "run_config.json")["config"]
    original, policies, checkpoints = policy_set(args.source_run, args.seed_panel)
    if prior["source_run"] != original or prior["protocol"]["contact_time"] != protocol["contact_time"]:
        raise ValueError("Calibration archive is incompatible with the experiment.")
    if protocol["seed"] in (prior["protocol"]["seed"], original["config"]["seed"]):
        raise ValueError("Held-out sampling requires a fresh seed.")
    forces = np.asarray(original["config"]["forces_n"], dtype=float)
    bounded_config = json_load(args.bounded_rule)
    if bounded_config["force_ladder_n"] != forces.tolist() or 12. not in forces:
        raise ValueError("The existing rule and fixed comparison require the archived ladder.")
    bounded = BoundedFallback(**bounded_config["rule"])
    eligible = forces[forces <= protocol["force_cap_n"]]
    cases = calibration_cases(args.calibration, eligible)
    selector, tuning = fit_selector(cases, eligible, protocol)
    provenance = dict(protocol=protocol, calibrator_sha256=data.file_digest(
                          [args.calibration / "trials.sqlite", args.calibration / "run_config.json"]),
                      panel_sha256=data.file_digest(checkpoints),
                      bounded_sha256=data.file_digest([args.bounded_rule]),
                      study_sha256=data.file_digest([Path(__file__)]))
    rows, observations = [], []
    standalone = ("noise_aware", "zero_noise_assumption", "bounded_rule", "fixed_12")
    with data.experiment(provenance, args.out) as (db, out):
        data.write_json(out / "calibration.json", tuning)
        data.write_json(out / "selector.json", selector.export() | {"noise_sd": {
            "mass": protocol["mass_log_sd"], "friction": protocol["friction_log_sd"]}})
        print(f'Frozen calibration {tuning["chosen"]}. Running fresh objects.', flush=True)
        for scenario, conditions in fresh_cases(protocol):
            for condition, stage, physical, estimate, mass_sd, friction_sd in conditions:
                observations.append(dict(scenario=scenario, condition=condition, stage=stage, physical=asdict(physical),
                                         estimate=asdict(estimate), mass_log_sd=mass_sd, friction_log_sd=friction_sd))
                chosen, score = selector.pick(estimate, mass_sd, friction_sd)
                ignored_noise, uncalibrated_score = selector.pick(estimate, 0., 0.)
                options = [(chosen, score), (ignored_noise, uncalibrated_score),
                           (bounded.pick(estimate, forces), None), (12., None)]
                actions = [(method, method, force, p, None)
                           for method, (force, p) in zip(standalone, options, strict=True)]
                for policy in policies:
                    action, abstained = select_force(policy, estimate, forces, bounded)
                    actions.append(("bounded_stack", policy.name, action, None, int(abstained)))
                results = {}
                for method, policy, force, p, fallback in actions:
                    if force not in results:
                        results[force] = data.trial(db, stage, scenario, physical, force)
                    rows.append(dict(condition=condition, stage=stage, scenario=scenario, method=method, policy=policy,
                                     force_n=force, score=p, fallback=fallback, success=results[force]["success"]))
            print(f"Complete {scenario}", flush=True)
        write_csv(out / "decisions.csv", rows)
        data.write_json(out / "observations.json", observations)
        trials, = db.execute("SELECT COUNT(*) FROM trials").fetchone()
        data.write_json(out / "metrics.json", dict(trials=trials, decisions=len(rows), panel_policies=len(policies),
                                                  primary=STANDARD, results=summarize(rows, protocol)))


def deploy(args):
    model = json_load(args.model)
    defaults = model.pop("noise_sd")
    selector = NoiseAwareSelector.restore(model)
    m = defaults["mass"] if args.mass_log_sd is None else args.mass_log_sd
    f = defaults["friction"] if args.friction_log_sd is None else args.friction_log_sd
    force, score = selector.pick(ObjectSpec(**json_load(args.object)), m, f)
    print(json.dumps(dict(force_n=force, estimated_success=score, mass_log_sd=m, friction_log_sd=f)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    experiment = sub.add_parser("evaluate")
    for name in ("source-run", "calibration", "bounded-rule", "out"):
        experiment.add_argument(f"--{name}", type=Path, required=True)
    experiment.add_argument("--seed-panel", type=Path)
    experiment.add_argument("--config", type=Path, default=Path(__file__).with_name("protocol.json"))
    select = sub.add_parser("select")
    select.add_argument("--model", type=Path, required=True)
    select.add_argument("--object", type=Path, required=True)
    select.add_argument("--mass-log-sd", type=float)
    select.add_argument("--friction-log-sd", type=float)
    args = parser.parse_args()
    (evaluate if args.command == "evaluate" else deploy)(args)


if __name__ == "__main__":
    main()
