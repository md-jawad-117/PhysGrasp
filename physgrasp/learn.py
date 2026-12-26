"""Matched CPU predictors and validation-only policy selection."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .sim import GRAVITY

THRESHOLDS = np.r_[np.linspace(0.05, 0.99, 95), 1.0]
SAFETY_FACTORS = np.geomspace(0.5, 5.0, 46)


def inputs(spec, forces):
    forces = np.asarray(forces, dtype=np.float64)
    features = np.repeat([[np.log(spec.mass), np.log(spec.friction), spec.width, spec.depth,
                           spec.height, float(spec.shape != "box")]], len(forces), axis=0)
    return np.column_stack((features, np.log(forces)))


def fit_rows(groups, names, forces):
    x = np.concatenate([inputs(groups[n][0], forces) for n in names])
    y = np.asarray([r["success"] for n in names for r in groups[n][1]], dtype=np.float32)
    return x, y


class Predictor(nn.Module):
    def __init__(self, physics):
        super().__init__()
        self.physics = physics
        self.register_buffer("mean", torch.zeros(7))
        self.register_buffer("scale", torch.ones(7))
        self.network = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x):
        logits = self.network((x - self.mean) / self.scale).squeeze(-1)
        if self.physics:
            log_ratio = np.log(2 / GRAVITY) + x[:, 1] + x[:, 6] - x[:, 0]
            logits = logits + 3 * log_ratio
        return logits

    @torch.inference_mode()
    def probabilities(self, x):
        return self(torch.as_tensor(x, dtype=torch.float32)).sigmoid().numpy()


def train(x, y, physics, seed, epochs, checkpoint):
    torch.manual_seed(seed)
    model = Predictor(physics)
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["weights"])
        return model.eval(), saved["loss"]
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.from_numpy(y)
    model.mean.copy_(xt.mean(0))
    scale = xt.std(0, unbiased=False)
    model.scale.copy_(torch.where(scale > 1e-6, scale, 1.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=0.001)
    objective = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = objective(model(xt), yt)
        loss.backward()
        optimizer.step()
    loss = float(objective(model(xt), yt).detach())
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(dict(weights=model.state_dict(), loss=loss), tmp)
    tmp.replace(checkpoint)
    return model.eval(), loss


def first_or_max(mask):
    return np.where(mask.any(axis=-1), mask.argmax(axis=-1), mask.shape[-1] - 1)


@dataclass
class Policy:
    method: str
    fraction: float | None
    seed: int | None
    parameter: float
    validation_success: float
    validation_mean_force_n: float
    target_met: bool
    model: Predictor | None = None

    @property
    def name(self):
        if self.model is None:
            return self.method
        return f"{self.method}_{self.fraction:g}_{self.seed}"

    def pick(self, spec, forces):
        if self.method == "fixed":
            return self.parameter, False
        if self.method == "analytical":
            mask = forces >= self.parameter * spec.mass * GRAVITY / (2 * spec.friction)
        else:
            mask = self.model.probabilities(inputs(spec, forces)) >= self.parameter
        idx = int(first_or_max(mask))
        return float(forces[idx]), not bool(mask.any())

    def metadata(self):
        return {k: v for k, v in vars(self).items() if k != "model"} | {"name": self.name}


def choose(method, parameters, indices, validation_labels, forces, target, **kwargs):
    observed = validation_labels[np.arange(validation_labels.shape[0]), indices].mean(axis=1)
    applied = forces[indices].mean(axis=1)
    # Minimize force among eligible candidates. When none qualifies, maximize success first.
    winner = min(range(len(parameters)), key=lambda i: (
        (0, applied[i], -observed[i], float(parameters[i])) if observed[i] >= target
        else (1, -observed[i], applied[i], float(parameters[i]))))
    return Policy(method=method, parameter=float(parameters[winner]),
                  validation_success=float(observed[winner]),
                  validation_mean_force_n=float(applied[winner]),
                  target_met=bool(observed[winner] >= target), **kwargs)


def fit_policies(cfg, data, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    forces = np.asarray(cfg["forces_n"], dtype=float)
    target = cfg["target_success"]
    validation = data["validation"]
    val_x, val_y = fit_rows(validation, validation, forces)
    labels = val_y.reshape(-1, len(forces))
    required = np.array([spec.mass * GRAVITY / (2 * spec.friction)
                         for spec, _ in validation.values()])
    analytical = first_or_max(forces >= SAFETY_FACTORS[:, None, None] * required[None, :, None])
    fixed = np.broadcast_to(np.arange(len(forces))[:, None], (len(forces), len(labels)))
    base = dict(fraction=None, seed=None)
    policies = [choose("fixed", forces, fixed, labels, forces, target, **base),
                choose("analytical", SAFETY_FACTORS, analytical, labels, forces, target, **base)]
    training_records = []
    checkpoint_dir = Path(out) / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    groups = data["train"]
    for fraction, seed in product(cfg["training_fractions"], cfg["training_seeds"]):
        rng = np.random.default_rng(seed)
        names = list(rng.permutation(list(groups))[:max(1, int(len(groups) * fraction + 0.5))])
        x, y = fit_rows(groups, names, forces)
        for method in ("data", "physics"):
            checkpoint = checkpoint_dir / f"{method}_{fraction:g}_{seed}.pt"
            model, loss = train(x, y, method == "physics", seed, cfg["epochs"], checkpoint)
            p = model.probabilities(val_x).reshape(labels.shape)
            indices = first_or_max(p[None, :, :] >= THRESHOLDS[:, None, None])
            policy = choose(method, THRESHOLDS, indices, labels, forces, target,
                            fraction=fraction, seed=seed, model=model)
            policies.append(policy)
            training_records.append(policy.metadata() | dict(train_scenarios=names, train_trials=len(y),
                                                            train_bce=loss, checkpoint=str(checkpoint.relative_to(out))))
    return policies, training_records
