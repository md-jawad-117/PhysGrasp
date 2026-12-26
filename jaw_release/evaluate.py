"""Compare a targeted jaw release with first-only and legacy retry on fresh objects."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from deployment.fallback import json_load
from physgrasp import data
from physgrasp.evaluate import write_csv
from selection.noise_aware import NoiseAwareSelector, SHAPES
from strong_noise.selector import StrongSelector
from .retry import retry, snapshot


def load_model(path, cls):
    raw = json_load(path)
    raw.pop("noise_sd")
    return cls.restore(raw)


def analyze(rows, protocol):
    before = np.array([r["first_success"] for r in rows], dtype=int)
    stock = np.array([r["legacy_eventual"] for r in rows], dtype=int)
    fixed = np.array([r["fixed_eventual"] for r in rows], dtype=int)
    rng = np.random.default_rng([protocol["seed"], 3])
    by_shape = [[i for i, r in enumerate(rows) if r["scenario"].startswith(s+"-")] for s in SHAPES]
    idx = np.concatenate([rng.choice(s, (protocol["bootstrap_samples"], len(s))) for s in by_shape], axis=1)
    comparisons = {}
    for name, comparator in (("first_only", before), ("legacy_retry", stock)):
        difference = fixed - comparator
        comparisons[name] = dict(delta=float(difference.mean()), wins=int((difference>0).sum()),
                                 losses=int((difference<0).sum()),
                                 ci=np.percentile(difference[idx].mean(axis=1), [2.5, 97.5]).tolist())
    return dict(cases=len(rows), first_successes=int(before.sum()), legacy_successes=int(stock.sum()),
                fixed_successes=int(fixed.sum()), failed_first_attempts=int((1-before).sum()),
                opened_legacy=sum(r["legacy_status"] not in ("first_pass", "jaw_open_failed") for r in rows),
                opened_fixed=sum(r["fixed_status"] not in ("first_pass", "jaw_open_failed") for r in rows),
                legacy_status=dict(Counter(r["legacy_status"] for r in rows)),
                fixed_status=dict(Counter(r["fixed_status"] for r in rows)),
                fixed_filters=sum(bool(r["fixed_filter_steps"]) for r in rows), comparisons=comparisons)


def run(args):
    protocol = json_load(args.config)
    current = load_model(args.current, NoiseAwareSelector)
    second = load_model(args.retry_selector, StrongSelector)
    provenance = dict(protocol=protocol, selector_sha256=[data.file_digest([p]) for p in
                          (args.current, args.retry_selector)],
                      study_sha256=data.file_digest([Path(__file__), Path(__file__).with_name("retry.py")]))
    sampler = np.random.default_rng([protocol["seed"], 1])
    error = np.random.default_rng([protocol["seed"], 2])
    m, f = protocol["mass_log_sd"], protocol["friction_log_sd"]
    rows, observations = [], []
    with data.experiment(provenance, args.out) as (db, out):
        db.execute("""CREATE TABLE IF NOT EXISTS paired
                   (scenario TEXT PRIMARY KEY, input_json TEXT, outcomes_json TEXT)""")
        for shape in SHAPES:
            for i in range(protocol["objects_per_shape"]):
                name = f"{shape}-{i:03d}"
                physical = replace(data.sample_object(sampler, shape), contact_time=protocol["contact_time"])
                z, w = error.normal(size=2)
                estimate = replace(physical, mass=float(physical.mass*np.exp(m*z)),
                                   friction=float(physical.friction*np.exp(f*w)))
                command = current.pick(estimate, m, f)[0]
                alternate = second.pick(estimate, m, f, failed_force=command)[0]
                inputs = dict(scenario=name, physical=asdict(physical), estimate=asdict(estimate),
                              first_force_n=command, planned_retry_force_n=alternate)
                key = json.dumps(inputs, sort_keys=True)
                found = db.execute("SELECT input_json, outcomes_json FROM paired WHERE scenario=?", (name,)).fetchone()
                if found is None:
                    first, failed = snapshot(physical, command)
                    legacy = (retry(failed, alternate, fixed=False) if failed else
                              dict(success=0, status="first_pass", filter_steps=0))
                    fixed = (retry(failed, alternate, fixed=True) if failed else
                             dict(success=0, status="first_pass", filter_steps=0))
                    result = dict(first=first, legacy=legacy, fixed=fixed)
                    with db:
                        db.execute("INSERT INTO paired VALUES (?, ?, ?)", (name, key, json.dumps(result)))
                else:
                    if found[0] != key:
                        raise ValueError(f"Cached input changed for {name}.")
                    result = json.loads(found[1])
                    first, legacy, fixed = (result[k] for k in ("first", "legacy", "fixed"))
                before = first["success"]
                observations.append(inputs)
                rows.append(dict(scenario=name, first_force_n=command, first_success=before,
                                 retry_force_n=None if before else alternate,
                                 legacy_eventual=int(bool(before or legacy["success"])),
                                 fixed_eventual=int(bool(before or fixed["success"])),
                                 legacy_status=legacy["status"], fixed_status=fixed["status"],
                                 fixed_filter_steps=fixed["filter_steps"]))
                print(f"Complete {name}", flush=True)
        write_csv(out / "decisions.csv", rows)
        data.write_json(out / "observations.json", observations)
        data.write_json(out / "metrics.json", analyze(rows, protocol))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "retry-selector", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("protocol.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
