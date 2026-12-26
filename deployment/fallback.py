"""Deploy and independently test a bounded, calibrated abstention fallback."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch

from physgrasp import data
from physgrasp.evaluate import write_csv
from physgrasp.learn import Policy, Predictor
from physgrasp.sim import GRAVITY, ObjectSpec
from validation.replicate import load_frozen
from validation.seed_panel import open_readonly

CONTACT, REFERENCE = "contact", "reference"
SHAPES = ("box", "cylinder")


@dataclass(frozen=True)
class BoundedFallback:
    multiplier: float
    floor_n: float
    cap_n: float

    def pick(self, spec, forces):
        if self.floor_n not in forces or self.cap_n not in forces or not self.cap_n < forces[-1]:
            raise ValueError("Fallback bounds must be on the ladder and below the maximum.")
        if not 0 < self.floor_n <= self.cap_n or self.multiplier < 0:
            raise ValueError("Invalid fallback rule.")
        if not np.isfinite([spec.mass, spec.friction]).all() or min(spec.mass, spec.friction) <= 0:
            raise ValueError("Mass and friction estimates must be finite and positive.")
        required = self.multiplier * spec.mass * GRAVITY / (2 * spec.friction)
        i = np.searchsorted(forces, np.clip(required, self.floor_n, self.cap_n))
        return float(forces[i])


def select_force(policy, estimated, forces, fallback):
    """Preserve qualifying commands and replace only the abstention action."""
    force, abstained = policy.pick(estimated, forces)
    return (fallback.pick(estimated, forces) if abstained else force), abstained


def json_load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def policy_set(source, seed_panel=None):
    original, policies, paths = load_frozen(source)
    if seed_panel is not None:
        panel = seed_panel / "training.json"
        paths.append(panel)
        for record in json_load(panel):
            checkpoint = seed_panel / record["checkpoint"]
            paths.append(checkpoint)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = Predictor(record["method"] == "physics")
            model.load_state_dict(state["weights"])
            fields = {key: record[key] for key in ("method", "fraction", "seed", "parameter",
                                                     "validation_success", "validation_mean_force_n",
                                                     "target_met")}
            policies.append(Policy(**fields, model=model.eval()))
    if len({p.name for p in policies}) != len(policies):
        raise ValueError("Duplicate policy names across training runs.")
    return original, policies, paths


def candidate_rules(forces):
    for cap_index, cap in enumerate(forces[:-1]):
        yield BoundedFallback(0., float(cap), float(cap))
        if cap_index < 2:
            continue
        for floor in forces[1:cap_index]:
            for multiplier in (0.75, 1., 1.25, 1.5, 2., 2.5):
                yield BoundedFallback(multiplier, float(floor), float(cap))


def fit_fallback(cases, labels, forces, tolerance):
    """Tune on prior abstentions only, with each calibration object counted once."""
    if not cases:
        raise ValueError("Calibration contains no abstaining cases.")

    def score(commands, stage):
        return float(np.mean([labels[stage, name, f] for (name, _), f in
                              zip(cases, commands, strict=True)]))

    ceiling = (float(forces[-1]),) * len(cases)
    old_reference = score(ceiling, REFERENCE)
    old_contact = score(ceiling, CONTACT)
    table = []
    for rule in candidate_rules(forces):
        commands = [rule.pick(spec, forces) for _, spec in cases]
        nominal = score(commands, REFERENCE)
        soft = score(commands, CONTACT)
        table.append(dict(rule=asdict(rule), nominal_success=nominal, soft_success=soft,
                          nominal_constraint=nominal >= old_reference - tolerance,
                          mean_force_n=float(np.mean(commands))))

    def ranking(row):
        nominal = row["nominal_success"]
        soft = row["soft_success"]
        eligible = row["nominal_constraint"]
        return ((0, -soft, -nominal) if eligible else (1, -nominal, -soft)) + (
            row["mean_force_n"], row["rule"]["cap_n"], row["rule"]["multiplier"])

    winner = min(table, key=ranking)
    return dict(**winner, candidate_scores=table, old_nominal_success=old_reference,
                old_soft_success=old_contact, calibration_cases=[n for n, _ in cases],
                nominal_tolerance=tolerance, force_ladder_n=forces.tolist())


def calibrate(replication, policies, forces, protocol):
    observations = json_load(replication / "observations.json")
    cases = []
    for row in observations:
        if row["condition"] != CONTACT:
            continue
        estimated = ObjectSpec(**row["estimate"])
        if any(p.pick(estimated, forces)[1] for p in policies):
            cases.append((row["scenario"], estimated))
    with open_readonly(replication / "trials.sqlite") as db:
        labels = {(stage, case, force): json.loads(result)["success"]
                  for stage, case, force, result in db.execute(
                      "SELECT stage, scenario, force_n, result FROM trials WHERE stage IN (?, ?)",
                      (REFERENCE, CONTACT))}
    return fit_fallback(cases, labels, forces, protocol["nominal_tolerance"])


def report(rows, protocol):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["condition"]][row["scenario"]].append(row)
    rng = np.random.default_rng([protocol["seed"], 3])
    reports = []
    for condition, by_case in grouped.items():
        all_rows = [r for values in by_case.values() for r in values]
        affected = [r for r in all_rows if r["fallback"]]

        def block(rows_by_case):
            old = np.array([np.mean([r["legacy_success"] for r in values]) for values in rows_by_case])
            new = np.array([np.mean([r["bounded_success"] for r in values]) for values in rows_by_case])
            n = len(old)
            if not n:
                return None
            draws = rng.integers(0, n, size=(protocol["bootstrap_samples"], n))
            return dict(cases=n, legacy_success=float(old.mean()), bounded_success=float(new.mean()),
                        delta=float((new-old).mean()),
                        paired_ci=np.percentile((new-old)[draws].mean(axis=1), [2.5, 97.5]).tolist())

        fallback_by_case = [[r for r in values if r["fallback"]] for values in by_case.values()]
        reports.append(dict(
            condition=condition, decisions=len(all_rows), fallback_decisions=len(affected),
            all_cases=block(list(by_case.values())), fallback_cases=block([v for v in fallback_by_case if v]),
            rescues=sum(r["bounded_success"] > r["legacy_success"] for r in affected),
            regressions=sum(r["bounded_success"] < r["legacy_success"] for r in affected),
            deliberate_max=sum(not r["fallback"] and r["legacy_force_n"] == protocol["max_force_n"]
                               for r in all_rows),
            mean_fallback_force_n=float(np.mean([r["bounded_force_n"] for r in affected]))
            if affected else None))
    return reports


def evaluate(args):
    torch.set_num_threads(1)
    source, policies, checkpoint_paths = policy_set(args.source_run, args.seed_panel)
    forces = np.asarray(source["config"]["forces_n"])
    protocol = json_load(args.config) | {"max_force_n": float(forces[-1])}
    previous = json_load(args.replication / "run_config.json")["config"]
    if previous["source_run"] != source:
        raise ValueError("The calibration archive belongs to another source run.")
    if protocol["seed"] in (previous["protocol"]["seed"], source["config"]["seed"]):
        raise ValueError("The test cohort must have a new random seed.")
    calibration_files = [args.replication / name for name in ("run_config.json", "observations.json",
                                                               "trials.sqlite")]
    provenance = dict(protocol=protocol, source_weights_sha256=data.file_digest(checkpoint_paths),
                      calibration_sha256=data.file_digest(calibration_files),
                      deployment_sha256=data.file_digest([Path(__file__)]))
    calibration = calibrate(args.replication, policies, forces, protocol)
    rule = BoundedFallback(**calibration["rule"])
    rows, observations = [], []
    rng = np.random.default_rng([protocol["seed"], 1])
    noise = np.random.default_rng([protocol["seed"], 2])
    with data.experiment(provenance, args.out) as (db, out):
        data.write_json(out / "calibration.json", calibration)
        print(f"Frozen fallback {rule}. Starting independent simulation.", flush=True)
        for shape in SHAPES:
            for index in range(protocol["objects_per_shape"]):
                case = f"{shape}-{index:03d}"
                estimated = data.sample_object(rng, shape)
                noisy = replace(estimated, mass=float(estimated.mass * np.exp(
                    noise.normal(0, protocol["mass_log_noise"]))),
                    friction=float(estimated.friction * np.exp(
                        noise.normal(0, protocol["friction_log_noise"]))))
                physical = {REFERENCE: estimated,
                            CONTACT: replace(estimated, contact_time=protocol["contact_time"]),
                            "softer": replace(estimated, contact_time=protocol["stress_contact_time"])}
                conditions = [(stage, stage, estimated) for stage in physical]
                conditions.append(("contact_noisy", CONTACT, noisy))
                for condition, stage, inputs in conditions:
                    observations.append(dict(scenario=case, condition=condition, stage=stage,
                                             physical=asdict(physical[stage]), estimated=asdict(inputs)))
                    actions = [(p, *p.pick(inputs, forces)) for p in policies]
                    for policy, old, abstained in actions:
                        new = rule.pick(inputs, forces) if abstained else old
                        old_result = data.trial(db, stage, case, physical[stage], old)
                        new_result = old_result if new == old else data.trial(db, stage, case, physical[stage], new)
                        rows.append(dict(condition=condition, stage=stage, scenario=case, policy=policy.name,
                                         fallback=int(abstained), legacy_force_n=old, bounded_force_n=new,
                                         legacy_success=old_result["success"], bounded_success=new_result["success"]))
                print(f"Complete {case}", flush=True)
        write_csv(out / "decisions.csv", rows)
        data.write_json(out / "observations.json", observations)
        count, = db.execute("SELECT COUNT(*) FROM trials").fetchone()
        data.write_json(out / "metrics.json", dict(policies=len(policies), trials=count, rule=asdict(rule),
                                                  conditions=report(rows, protocol)))


def deploy(args):
    source, policies, _ = policy_set(args.source_run, args.seed_panel)
    ladder = np.asarray(source["config"]["forces_n"])
    calibrated = json_load(args.calibration)
    if calibrated["force_ladder_n"] != ladder.tolist():
        raise ValueError("The deployed ladder differs from the calibration ladder.")
    rule = BoundedFallback(**calibrated["rule"])
    policy = next((p for p in policies if p.name == args.policy), None)
    if policy is None:
        raise ValueError(f"Unknown policy {args.policy}.")
    spec = ObjectSpec(**json_load(args.object))
    force, fallback = select_force(policy, spec, ladder, rule)
    print(json.dumps(dict(policy=policy.name, force_n=force, bounded_fallback=fallback)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("evaluate", "select"):
        action = sub.add_parser(name)
        action.add_argument("--source-run", type=Path, required=True)
        action.add_argument("--seed-panel", type=Path)
        if name == "evaluate":
            action.add_argument("--replication", type=Path, required=True)
            action.add_argument("--config", type=Path, default=Path(__file__).with_name("protocol.json"))
            action.add_argument("--out", type=Path, required=True)
        else:
            action.add_argument("--calibration", type=Path, required=True)
            action.add_argument("--policy", required=True)
            action.add_argument("--object", type=Path, required=True)
    args = parser.parse_args()
    (evaluate if args.command == "evaluate" else deploy)(args)


if __name__ == "__main__":
    main()
