"""Compare the bounded fallback to fixed-force alternatives on the same cases."""

import argparse
import csv
from pathlib import Path

from physgrasp import data
from physgrasp.sim import ObjectSpec
from validation.seed_panel import open_readonly
from .fallback import json_load
from physgrasp.evaluate import write_csv

import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    primary = args.primary
    calibrated = json_load(primary / "calibration.json")
    candidates = [r for r in calibrated["candidate_scores"]
                  if r["rule"]["multiplier"] == 0 and r["nominal_constraint"]]
    if not candidates:
        raise ValueError("No eligible fixed-force calibration rule.")
    fixed = min(candidates, key=lambda r: (-r["soft_success"], -r["nominal_success"], r["mean_force_n"]))
    command = fixed["mean_force_n"]
    with (primary / "decisions.csv").open(newline="", encoding="utf-8") as fp:
        decisions = list(csv.DictReader(fp))
    affected = {(r["condition"], r["scenario"]): r for r in decisions if r["fallback"] == "1"}
    old_fixed = {(r["condition"], r["scenario"]): r for r in decisions if r["policy"] == "fixed"}
    files = [primary / f for f in ("observations.json", "decisions.csv", "trials.sqlite", "calibration.json")]
    provenance = dict(primary_sha256=data.file_digest(files), fixed_rule=fixed["rule"],
                      benchmark_sha256=data.file_digest([Path(__file__)]))
    rows = []
    with open_readonly(primary / "trials.sqlite") as source, data.experiment(provenance, args.out) as (db, out):
        for obs in json_load(primary / "observations.json"):
            condition, case, stage = (obs[k] for k in ("condition", "scenario", "stage"))
            key = (condition, case)
            if key not in affected:
                continue
            record = source.execute("SELECT result FROM trials WHERE stage=? AND scenario=? AND force_n=?",
                                    (stage, case, command)).fetchone()
            result = (json.loads(record[0]) if record else
                      data.trial(db, stage, case, ObjectSpec(**obs["physical"]), command))
            base = affected[key]
            rows.append(dict(condition=condition, scenario=case, legacy_success=int(base["legacy_success"]),
                             fixed_calibrated_success=result["success"],
                             fixed_prior_success=int(old_fixed[key]["legacy_success"]),
                             bounded_success=int(base["bounded_success"])))
        write_csv(out / "decisions.csv", rows)
        conditions = {}
        for condition in dict.fromkeys(r["condition"] for r in rows):
            cases = [r for r in rows if r["condition"] == condition]
            conditions[condition] = {k: sum(r[k] for r in cases) for k in
                                     ("legacy_success", "fixed_calibrated_success",
                                      "fixed_prior_success", "bounded_success")} | {"cases": len(cases)}
        count, = db.execute("SELECT COUNT(*) FROM trials").fetchone()
        metrics = dict(fixed_force_n=command, additional_simulations=count, conditions=conditions)
        data.write_json(out / "metrics.json", metrics)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
