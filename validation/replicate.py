"""Replicate frozen PhysGrasp policies and diagnose force-ladder feasibility."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import torch

from physgrasp import data
from physgrasp.evaluate import write_csv
from physgrasp.learn import Policy, Predictor

REFERENCE = "reference"


def new_cases(config):
    rng = np.random.default_rng([config["seed"], 1])
    for shape in config["shapes"]:
        for i in range(config["objects_per_shape"]):
            yield f"{shape}-{i:03d}", data.sample_object(rng, shape)


def conditions(config, spec, rng):
    mass = float(spec.mass * np.exp(rng.normal(0, config["mass_log_noise"])))
    friction = float(spec.friction * np.exp(rng.normal(0, config["friction_log_noise"])))
    offset = float(config["offset_m"] * rng.choice([-1, 1]))
    g = config["gravity_scale"]
    t = config["contact_time"]
    return (
        (REFERENCE, REFERENCE, spec, spec),
        ("mass_noise", REFERENCE, spec, replace(spec, mass=mass)),
        ("friction_noise", REFERENCE, spec, replace(spec, friction=friction)),
        ("both_noise", REFERENCE, spec, replace(spec, mass=mass, friction=friction)),
        ("gravity", "gravity", replace(spec, gravity_scale=g), spec),
        ("contact", "contact", replace(spec, contact_time=t), spec),
        ("gravity_contact", "gravity_contact", replace(spec, gravity_scale=g, contact_time=t), spec),
        ("offset", "offset", replace(spec, dy=offset), spec),
    )


def load_frozen(run):
    original = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    records = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["policies"]
    files = [run / "run_config.json", run / "metrics.json"]
    policies = []
    for record in records:
        fields = {key: value for key, value in record.items() if key != "name"}
        model = None
        if fields["method"] in ("data", "physics"):
            checkpoint = run / "checkpoints" / f'{record["name"]}.pt'
            files.append(checkpoint)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = Predictor(fields["method"] == "physics")
            model.load_state_dict(state["weights"])
            model.eval()
        policies.append(Policy(**fields, model=model))
    return original, policies, files


def ladder_fields(forces, labels):
    feasible = [f for f, success in zip(forces, labels, strict=True) if success]
    return dict(any_success=int(bool(feasible)), min_success_force_n=min(feasible, default=None),
                max_force_success=int(labels[-1]),
                nonmonotone=int(any(a and not b for a, b in zip(labels, labels[1:]))))


def lower_bound(successes, count):
    """One-sided 95% Wilson lower bound for a single frozen policy."""
    z = 1.6448536269514722
    p = successes / count
    center = p + z*z / (2*count)
    radius = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count))
    return max(0., (center-radius) / (1+z*z/count))


def summarize(rows, sweeps, config, target):
    grouped, sweeps_by_stage = defaultdict(list), defaultdict(list)
    for r in rows:
        grouped[r["condition"], r["policy"]].append(r)
    for s in sweeps:
        sweeps_by_stage[s["stage"]].append(s)
    groups = defaultdict(dict)
    stats = []
    for (condition, policy), values in grouped.items():
        successes = sum(r["success"] for r in values)
        n = len(values)
        bound = lower_bound(successes, n)
        successful = [r for r in values if r["success"]]
        method, fraction, seed = (values[0][k] for k in ("method", "fraction", "seed"))
        stats.append(dict(condition=condition, policy=policy, method=method, fraction=fraction,
                          seed=seed, cases=n, successes=successes, success=successes/n,
                          lower_95=bound, passes_target=bound >= target,
                          force_n=float(np.mean([r["force_n"] for r in values])),
                          fallback_rate=float(np.mean([r["fallback"] for r in values])),
                          successful_force_over_min_n=float(np.mean([r["regret_n"] for r in successful]))
                          if successful else None))
        if method in ("data", "physics"):
            for r in values:
                groups[condition, fraction, method].setdefault(r["scenario"], {})[seed] = r
    contrasts = []
    rng = np.random.default_rng([config["seed"], 3])
    for (condition, fraction, method), by_case in groups.items():
        if method != "physics":
            continue
        comparison = groups[condition, fraction, "data"]
        by_seed = defaultdict(list)
        for scenario, values in by_case.items():
            for seed, r in values.items():
                baseline = comparison[scenario][seed]
                by_seed[seed].append((r["success"] - baseline["success"],
                                      r["force_n"] - baseline["force_n"]))
        deltas = np.array(list(by_seed.values()), dtype=float)
        # Sample objects within their original shape strata and keep seed pairs intact.
        strata = np.array_split(np.arange(deltas.shape[1]), len(config["shapes"]))
        draws = np.concatenate([rng.choice(s, size=(config["bootstrap_samples"], len(s)))
                                for s in strata], axis=1)
        means = deltas.mean(axis=0)
        ci = np.percentile(means[draws].mean(axis=1), [2.5, 97.5], axis=0)
        contrasts.append(dict(condition=condition, fraction=fraction, delta=means.mean(axis=0).tolist(),
                              case_bootstrap_ci=ci.T.tolist(),
                              per_seed=[dict(seed=seed, delta=deltas[i].mean(axis=0).tolist())
                                        for i, seed in enumerate(by_seed)],
                              leave_one_seed_out=[dict(excluded_seed=seed,
                                  delta=np.delete(deltas, i, axis=0).mean(axis=(0, 1)).tolist())
                                  for i, seed in enumerate(by_seed)] if len(by_seed) > 1 else []))
    ceilings = {stage: {k: sum(r[k] for r in values) for k in
                        ("any_success", "max_force_success", "nonmonotone")} | {"cases": len(values)}
                for stage, values in sweeps_by_stage.items()}
    return dict(target=target, force_ladder=ceilings, frozen_policies=stats,
                contrasts=contrasts, contrast_columns=["success_fraction", "force_n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    original, policies, files = load_frozen(args.source_run)
    if config["seed"] == original["config"]["seed"]:
        raise ValueError("The replication needs an independent sampling seed.")
    forces = np.asarray(original["config"]["forces_n"], dtype=float)
    provenance = dict(protocol=config, source_run=original,
                      frozen_sha256=data.file_digest(files),
                      validation_sha256=data.file_digest([Path(__file__)]))
    rows, sweeps, observations = [], [], []
    noise_rng = np.random.default_rng([config["seed"], 2])
    cases = list(new_cases(config))
    with data.experiment(provenance, args.out) as (db, out):
        for i, (name, spec) in enumerate(cases, 1):
            signatures = {}
            for condition, stage, physical, estimate in conditions(config, spec, noise_rng):
                observations.append(dict(scenario=name, condition=condition, stage=stage,
                                         physical=asdict(physical), estimate=asdict(estimate)))
                if stage not in signatures:
                    results = {float(f): data.trial(db, stage, name, physical, float(f)) for f in forces}
                    labels = [results[f]["success"] for f in forces]
                    fields = ladder_fields(forces, labels)
                    sweeps.append(dict(scenario=name, stage=stage, **fields))
                    signatures[stage] = (results, fields)
                results, fields = signatures[stage]
                for policy in policies:
                    force, fallback = policy.pick(estimate, forces)
                    success = results[force]["success"]
                    rows.append(dict(scenario=name, condition=condition, stage=stage, policy=policy.name,
                                     method=policy.method, fraction=policy.fraction, seed=policy.seed,
                                     force_n=force, success=success, fallback=int(fallback),
                                     regret_n=force-fields["min_success_force_n"] if success else None))
            print(f"Independent objects {i}/{len(cases)}", flush=True)
        write_csv(out / "decisions.csv", rows)
        write_csv(out / "ladder_feasibility.csv", sweeps)
        data.write_json(out / "observations.json", observations)
        statistics = summarize(rows, sweeps, config, original["config"]["target_success"])
        with sqlite3.connect(out / "trials.sqlite") as audit:
            count, = audit.execute("SELECT COUNT(*) FROM trials").fetchone()
        if count != len(sweeps) * len(forces):
            raise RuntimeError("Unexpected number of stored simulation trials.")
        data.write_json(out / "metrics.json", statistics | {"trials": count, "decisions": len(rows)})


if __name__ == "__main__":
    main()
