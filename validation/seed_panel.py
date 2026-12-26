"""Test sensitivity to low-data training draws on independently simulated cases."""

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from physgrasp import data
from physgrasp.evaluate import write_csv
from physgrasp.learn import fit_policies
from physgrasp.sim import ObjectSpec

SEEDS = list(range(101, 121))
FRACTION = 0.15


def open_readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def load_training(run, cfg):
    groups = {}
    with open_readonly(run / "trials.sqlite") as db:
        for split in ("train", "validation"):
            cases = {}
            for name, spec in data.scenarios(cfg, split):
                saved = db.execute(
                    """SELECT force_n, spec, result FROM trials
                       WHERE stage = 'dataset' AND scenario = ? ORDER BY force_n""", (name,)
                ).fetchall()
                if [force for force, _, _ in saved] != cfg["forces_n"]:
                    raise ValueError(f"Incomplete archived force ladder for {name}.")
                if any(ObjectSpec(**json.loads(obj)) != spec for _, obj, _ in saved):
                    raise ValueError(f"Archived object parameters differ for {name}.")
                cases[name] = (spec, [json.loads(result) for _, _, result in saved])
            groups[split] = cases
    return groups


def summarize(rows, seeds, shapes, bootstrap_seed):
    conditions = dict.fromkeys(row["condition"] for row in rows)
    index = {(r["condition"], r["method"], r["seed"], r["scenario"]): r for r in rows}
    scenarios = sorted({r["scenario"] for r in rows})
    strata = [np.asarray([i for i, name in enumerate(scenarios) if name.startswith(shape + "-")])
              for shape in shapes]
    rng = np.random.default_rng(bootstrap_seed)
    samples = 3000
    seed_draws = rng.integers(0, len(seeds), (samples, len(seeds)))
    scenario_draws = np.concatenate([rng.choice(s, size=(samples, len(s))) for s in strata], axis=1)
    reports = []
    for case in conditions:
        per_method = np.asarray([[[[index[case, method, seed, name][k] for k in ("success", "force_n")]
                                   for name in scenarios] for seed in seeds]
                                 for method in ("data", "physics")])
        delta = per_method[1] - per_method[0]
        seed_means = delta.mean(axis=1)
        resampled = delta[seed_draws[:, :, None], scenario_draws[:, None, :]].mean(axis=(1, 2))
        ci = np.percentile(resampled, [2.5, 97.5], axis=0).T.tolist()
        n_savings = int((seed_means[:, 1] < 0).sum())
        n_no_loss = int(((seed_means[:, 1] < 0) & (seed_means[:, 0] >= 0)).sum())
        reports.append(dict(condition=case, delta=delta.mean(axis=(0, 1)).tolist(),
                            crossed_bootstrap_ci=ci, seeds_with_lower_force=n_savings,
                            seeds_with_lower_force_and_at_least_same_observed_success=n_no_loss,
                            data=per_method[0].mean(axis=(0, 1)).tolist(),
                            physics=per_method[1].mean(axis=(0, 1)).tolist(),
                            per_seed=dict(zip(seeds, seed_means.tolist(), strict=True))))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--replication", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source_config = args.source_run / "run_config.json"
    rep_config = args.replication / "run_config.json"
    rep_observations = args.replication / "observations.json"
    rep_trials = args.replication / "trials.sqlite"
    original = json.loads(source_config.read_text(encoding="utf-8"))
    frozen = json.loads(rep_config.read_text(encoding="utf-8"))["config"]
    if original != frozen["source_run"]:
        raise ValueError("The replication belongs to a different source run.")
    cfg = original["config"]
    if set(SEEDS) & set(cfg["training_seeds"]):
        raise ValueError("Training seeds must be disjoint from the original seeds.")
    provenance = dict(training_seeds=SEEDS, fraction=FRACTION,
                      training_sha256=data.file_digest([source_config, args.source_run / "trials.sqlite"]),
                      heldout_sha256=data.file_digest([rep_observations, rep_trials]),
                      study_sha256=data.file_digest([Path(__file__)]))
    training = load_training(args.source_run, cfg)
    options = cfg | {"training_seeds": SEEDS, "training_fractions": [FRACTION]}
    observations = json.loads(rep_observations.read_text(encoding="utf-8"))
    forces = np.asarray(cfg["forces_n"])
    with open_readonly(rep_trials) as db:
        labels = {(stage, name, force): json.loads(result)["success"] for stage, name, force, result
                  in db.execute("SELECT stage, scenario, force_n, result FROM trials")}
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run_config.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != provenance:
            raise ValueError("Seed panel provenance differs. Use a fresh output directory.")
    else:
        data.write_json(manifest, provenance)
    policies, records = fit_policies(options, training, out)
    data.write_json(out / "training.json", records)
    rows = []
    for policy in policies:
        if policy.model is None:
            continue
        for observation in observations:
            estimate = ObjectSpec(**observation["estimate"])
            stage, name, condition = (observation[k] for k in ("stage", "scenario", "condition"))
            force, capped = policy.pick(estimate, forces)
            rows.append(dict(condition=condition, scenario=name, method=policy.method,
                             seed=policy.seed, success=labels[stage, name, force],
                             force_n=force, fallback=int(capped)))
    write_csv(out / "decisions.csv", rows)
    reports = summarize(rows, SEEDS, frozen["protocol"]["shapes"], bootstrap_seed=74391)
    data.write_json(out / "metrics.json", dict(seeds=SEEDS, results=reports, decisions=len(rows)))
    print(f"Evaluated {len(records)} new models on {len(rows)} held-out policy decisions.", flush=True)


if __name__ == "__main__":
    main()
