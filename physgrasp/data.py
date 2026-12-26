"""Deterministic scenarios and resumable MuJoCo trial storage."""

from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sqlite3

import numpy as np

from .sim import ObjectSpec, UPSTREAM, run_trial

CLEAN = "iid"
CONDITIONS = (CLEAN, "noisy", "geometry", "shift")
VERSIONS = ("mujoco", "numpy", "torch", "matplotlib", "imageio", "glfw", "PyOpenGL")


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    forces = cfg["forces_n"]
    if forces != sorted(set(forces)) or not forces or not 0 < forces[0] <= forces[-1] <= 40:
        raise ValueError("forces_n must be a strictly increasing ladder in (0, 40].")
    if min(cfg[k] for k in ("train_objects", "validation_objects", "test_objects",
                           "epochs", "bootstrap_samples")) < 1:
        raise ValueError("Sample counts and epochs must be positive.")
    if (not cfg["training_seeds"] or not cfg["training_fractions"] or
            sorted(set(cfg["training_fractions"])) != cfg["training_fractions"] or
            not 0 < min(cfg["training_fractions"]) <= max(cfg["training_fractions"]) == 1 or
            not 0 < cfg["target_success"] <= 1):
        raise ValueError("Expected seeds, sorted positive fractions ending in 1 and a valid target.")
    return cfg


def file_digest(paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def experiment(cfg, path):
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    modules = Path(__file__).parent
    provenance = dict(config=cfg, panda_commit=UPSTREAM, python=platform.python_version(),
                      platform=platform.platform(), source_sha256=file_digest(modules.glob("*.py")),
                      versions={p: metadata.version(p) for p in VERSIONS})
    path = out / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != provenance:
            raise RuntimeError(f"Run provenance differs in {path}. Use a fresh output directory.")
    else:
        write_json(path, provenance)
    db = sqlite3.connect(out / "trials.sqlite")
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS trials (
                   stage TEXT, scenario TEXT, force_n REAL, spec TEXT, result TEXT,
                   PRIMARY KEY (stage, scenario, force_n))""")
        yield db, out
    finally:
        db.close()


def sample_object(rng, shape=None):
    shape = shape or str(rng.choice(["box", "cylinder"]))
    width, depth, height = rng.uniform([0.027, 0.028, 0.044], [0.066, 0.066, 0.077])
    if shape == "cylinder":
        depth = width
    mass = np.exp(rng.uniform(np.log(0.10), np.log(0.92)))
    friction = np.exp(rng.uniform(np.log(0.16), np.log(0.95)))
    dx, dy = rng.uniform(-0.0035, 0.0035, 2)
    return ObjectSpec(shape, float(width), float(depth), float(height), float(mass),
                      float(friction), float(dx), float(dy))


def scenarios(cfg, split):
    index = {"train": 1, "validation": 2, "test": 3}[split]
    rng = np.random.default_rng([cfg["seed"], index])
    for i in range(cfg[f"{split}_objects"]):
        yield f"{split}-{i:04d}", sample_object(rng)


def test_cases(cfg):
    for i, (scenario, nominal) in enumerate(scenarios(cfg, "test")):
        rng = np.random.default_rng([cfg["seed"], 4, i])
        mass = nominal.mass * np.exp(rng.normal(0, cfg["mass_log_noise"]))
        friction = nominal.friction * np.exp(rng.normal(0, cfg["friction_log_noise"]))
        noisy = replace(nominal, mass=float(mass), friction=float(friction))
        geometry = sample_object(rng, "ellipsoid")
        shifted = replace(nominal, gravity_scale=1.25, contact_time=0.022)
        yield scenario, CLEAN, nominal, nominal
        yield scenario, "noisy", nominal, noisy
        yield scenario, "geometry", geometry, geometry
        yield scenario, "shift", shifted, nominal


def trial(db, stage, scenario, spec, force):
    serialized = json.dumps(asdict(spec), sort_keys=True)
    row = db.execute("SELECT spec, result FROM trials WHERE stage=? AND scenario=? AND force_n=?",
                     (stage, scenario, force)).fetchone()
    if row is not None:
        if row[0] != serialized:
            raise RuntimeError(f"Stored object differs for {stage}/{scenario}.")
        return json.loads(row[1])
    result = run_trial(spec, force)
    with db:
        db.execute("INSERT OR IGNORE INTO trials VALUES (?, ?, ?, ?, ?)",
                   (stage, scenario, force, serialized, json.dumps(result, allow_nan=False)))
    return result


def sweep(cfg, db, split):
    data = {}
    for i, (name, spec) in enumerate(scenarios(cfg, split), 1):
        data[name] = (spec, [trial(db, "dataset", name, spec, f) for f in cfg["forces_n"]])
        if i % 5 == 0 or i == cfg[f"{split}_objects"]:
            print(f"{split} force sweeps {i}/{cfg[f'{split}_objects']}", flush=True)
    return data


def dataset(cfg, db, out):
    data = {split: sweep(cfg, db, split) for split in ("train", "validation")}
    manifest = dict(forces_n=cfg["forces_n"], seed=cfg["seed"], panda_commit=UPSTREAM,
                    sqlite_file="trials.sqlite", stage="dataset", splits={})
    for split, groups in data.items():
        parts = [r["success"] for _, rows in groups.values() for r in rows]
        manifest["splits"][split] = dict(scenarios=len(groups), trials=len(parts),
                                         success=sum(parts), failure=len(parts)-sum(parts))
    write_json(out / "dataset_manifest.json", manifest)
    return data
