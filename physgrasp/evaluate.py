"""Execute paired held-out policies and summarize their measured outcomes."""

import csv
from itertools import product

import numpy as np

from .data import CONDITIONS, test_cases, trial, write_json
from .learn import inputs


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def score_predictions(y, p):
    y = np.asarray(y, dtype=bool)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1-1e-7)
    positives = p[y, None]
    negatives = p[None, ~y]
    auc = None
    if positives.size and negatives.size:
        auc = float(((positives > negatives) + 0.5 * (positives == negatives)).mean())
    return dict(auc=auc, brier=float(np.mean((p-y)**2)),
                log_loss=float(-np.mean(np.where(y, np.log(p), np.log1p(-p)))))


def execute(cfg, db, policies, out):
    forces = np.asarray(cfg["forces_n"], dtype=float)
    rows, predictions = [], []
    for index, (name, condition, real, estimated) in enumerate(test_cases(cfg), 1):
        # Noise changes policy observations only. Identical simulated actions share a trial.
        stage = "closed_loop_iid" if condition == "noisy" else f"closed_loop_{condition}"
        for policy in policies:
            force, capped = policy.pick(estimated, forces)
            result = trial(db, stage, name, real, force)
            rows.append(dict(scenario=name, condition=condition, policy=policy.name,
                             method=policy.method, fraction=policy.fraction, seed=policy.seed,
                             force_n=force, max_fallback=int(capped), **result))
        if condition in ("iid", "noisy"):
            labels = [trial(db, stage, name, real, force)["success"] for force in forces]
            x = inputs(estimated, forces)
            for policy in policies:
                if policy.model is not None:
                    probabilities = policy.model.probabilities(x)
                    for force, label, prob in zip(forces, labels, probabilities, strict=True):
                        predictions.append(dict(scenario=name, condition=condition, policy=policy.name,
                                                force_n=force, success=label, probability=float(prob)))
        if index % 20 == 0 or index == 4 * cfg["test_objects"]:
            print(f"Held-out scenarios and conditions {index}/{4 * cfg['test_objects']}", flush=True)
    write_csv(out / "closed_loop.csv", rows)
    write_csv(out / "heldout_predictions.csv", predictions)
    metrics = summarize(cfg, rows, predictions, policies)
    write_json(out / "metrics.json", metrics)
    return metrics


def summarize(cfg, rows, predictions, policies):
    outcome_groups = [(method, fraction) for method in ("fixed", "analytical") for fraction in (None,)]
    outcome_groups += list(product(("data", "physics"), cfg["training_fractions"]))
    rng = np.random.default_rng([cfg["seed"], 10])
    draws = rng.integers(0, cfg["test_objects"],
                         size=(cfg["bootstrap_samples"], cfg["test_objects"]))
    summary, contrasts = [], []
    for condition in CONDITIONS:
        per_group = {}
        for method, fraction in outcome_groups:
            selected = [r for r in rows if (r["condition"], r["method"], r["fraction"]) ==
                        (condition, method, fraction)]
            cases = sorted({r["scenario"] for r in selected})
            values = np.asarray([[np.mean([r[k] for r in selected if r["scenario"] == case])
                                  for k in ("success", "force_n")] for case in cases])
            per_group[method, fraction] = values
            successful = [r["force_n"] for r in selected if r["success"]]
            summary.append(dict(condition=condition, method=method, fraction=fraction,
                                scenarios=len(cases), policy_decisions=len(selected),
                                success=float(values[:, 0].mean()), force_n=float(values[:, 1].mean()),
                                success_only_force_n=float(np.mean(successful)) if successful else None,
                                fallback_rate=float(np.mean([r["max_fallback"] for r in selected])),
                                success_ci=interval(values[:, 0], draws),
                                force_ci=interval(values[:, 1], draws)))
        for fraction in cfg["training_fractions"]:
            delta = per_group["physics", fraction] - per_group["data", fraction]
            contrasts.append(dict(condition=condition, fraction=fraction,
                                  delta_success=float(delta[:, 0].mean()),
                                  delta_force_n=float(delta[:, 1].mean()),
                                  delta_success_ci=interval(delta[:, 0], draws),
                                  delta_force_ci=interval(delta[:, 1], draws)))
    predictive = []
    for policy in policies:
        if policy.model is None:
            continue
        for condition in ("iid", "noisy"):
            selected = [r for r in predictions if r["policy"] == policy.name and r["condition"] == condition]
            predictive.append(dict(condition=condition, method=policy.method, fraction=policy.fraction,
                                   seed=policy.seed, **score_predictions([r["success"] for r in selected],
                                                                         [r["probability"] for r in selected])))
    return dict(target=cfg["target_success"], policies=[p.metadata() for p in policies],
                closed_loop=summary, physics_minus_data=contrasts, predictive=predictive)


def interval(values, draws):
    return np.percentile(values[draws].mean(axis=1), [2.5, 97.5]).tolist()
