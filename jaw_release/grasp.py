"""Run one noise-aware grasp with the fixed jaw release and one guarded retry."""

import argparse
import json
from pathlib import Path

from deployment.fallback import json_load
from physgrasp.sim import ObjectSpec
from selection.noise_aware import NoiseAwareSelector
from strong_noise.selector import StrongSelector
from .evaluate import load_model
from .retry import retry, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("object", "estimate", "current", "retry-selector"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mass-log-sd", type=float, default=.45)
    parser.add_argument("--friction-log-sd", type=float, default=.48)
    args = parser.parse_args()
    physical = ObjectSpec(**json_load(args.object))
    estimate = ObjectSpec(**json_load(args.estimate))
    current = load_model(args.current, NoiseAwareSelector)
    second = load_model(args.retry_selector, StrongSelector)
    noise = args.mass_log_sd, args.friction_log_sd
    command, _ = current.pick(estimate, *noise)
    initial, failed = snapshot(physical, command)
    outcome = dict(first_force_n=command, first=initial, success=initial["success"])
    if failed is not None:
        alternate, _ = second.pick(estimate, *noise, failed_force=command)
        recovery = retry(failed, alternate, fixed=True)
        outcome |= dict(retry_force_n=alternate, retry=recovery, success=recovery["success"])
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
