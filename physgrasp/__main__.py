"""Command-line experiment stages."""

import argparse
from pathlib import Path

from .data import dataset, experiment, load_config, write_json
from .evaluate import execute
from .learn import fit_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "run", "plot", "demo"))
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    if args.stage in ("plot", "demo"):
        from .media import demonstration, plot_results
        if args.stage == "plot":
            plot_results(out)
        else:
            demonstration(out)
        return
    with experiment(cfg, out) as (db, out):
        data = dataset(cfg, db, out)
        if args.stage == "run":
            manifest = {split: {r["success"] for _, rows in groups.values() for r in rows}
                        for split, groups in data.items()}
            if any(labels != {0, 1} for labels in manifest.values()):
                raise RuntimeError(f"Both labels must be observed in training and validation: {manifest}")
            policies, training = fit_policies(cfg, data, out)
            write_json(out / "training.json", training)
            print(f"Validated {len(policies)} policies. Running held-out MuJoCo trials.", flush=True)
            execute(cfg, db, policies, out)


if __name__ == "__main__":
    main()
