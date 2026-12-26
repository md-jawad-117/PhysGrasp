"""Plot measured outcomes and render a real MuJoCo demonstration."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CONDITIONS, write_json
from .sim import ObjectSpec, run_trial

COLORS = {"fixed": "#727985", "analytical": "#b46e1e", "data": "#2366a4", "physics": "#087f6d"}
LABELS = {"fixed": "Fixed force", "analytical": "Analytical",
          "data": "Data-only", "physics": "Physics-informed"}
CONDITION_LABELS = {"iid": "Matched distribution", "noisy": "Noisy estimates",
                    "geometry": "Unseen ellipsoids", "shift": "Gravity and contact shift"}


def plot_results(out):
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#f9fafb",
                         "axes.facecolor": "#f9fafb"})
    data = metrics["closed_loop"]
    full = max(r["fraction"] for r in data if r["fraction"] is not None)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True, sharey=True)
    for condition, ax in zip(CONDITIONS, axs.flat, strict=True):
        rows = [r for r in data if r["condition"] == condition and r["fraction"] in (None, full)]
        for row in rows:
            x, y = row["force_n"], row["success"]
            xlo, xhi = row["force_ci"]
            ylo, yhi = row["success_ci"]
            ax.errorbar(x, y, xerr=[[max(0, x-xlo)], [max(0, xhi-x)]],
                        yerr=[[max(0, y-ylo)], [max(0, yhi-y)]], fmt="o", capsize=3,
                        color=COLORS[row["method"]], label=LABELS[row["method"]])
        ax.axhline(metrics["target"], color="#a7adb6", linestyle="--", linewidth=1)
        ax.set(title=CONDITION_LABELS[condition], ylim=(-0.04, 1.06), xlim=(0, 41))
        ax.grid(axis="y", alpha=0.18)
    axs[0, 0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.supxlabel("Mean commanded force per finger (N)")
    fig.supylabel("Lift-and-hold success rate")
    fig.suptitle("Held-out Panda grasps | full training set", fontsize=15, fontweight="bold")
    fig.savefig(out / "heldout.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for condition, ax in zip(("iid", "noisy"), axs, strict=True):
        for method in ("data", "physics"):
            rows = [r for r in metrics["predictive"] if r["method"] == method and r["condition"] == condition]
            fractions = sorted({r["fraction"] for r in rows})
            values = [[r["brier"] for r in rows if r["fraction"] == fraction] for fraction in fractions]
            ax.plot(fractions, [np.mean(v) for v in values], marker="o",
                    label=LABELS[method], color=COLORS[method])
            for fraction, scores in zip(fractions, values, strict=True):
                ax.scatter([fraction] * len(scores), scores, color=COLORS[method], alpha=0.4)
        ax.set(title=CONDITION_LABELS[condition], xlabel="Fraction of training scenarios", xlim=(0, 1.05))
        ax.grid(alpha=0.18)
    axs[0].set_ylabel("Held-out Brier score (lower is better)")
    axs[0].legend(frameon=False)
    fig.suptitle("Grasp-success prediction across data budgets", fontsize=15, fontweight="bold")
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


def demonstration(out):
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont

    out.mkdir(parents=True, exist_ok=True)
    spec = ObjectSpec("box", 0.04, 0.038, 0.055, 0.35, 0.42)
    results = {}
    streams = []
    for force in (4, 12):
        frames = []
        renderer = None
        camera = mj.MjvCamera()
        camera.lookat[:] = [0.37, 0, 0.23]
        camera.distance = 1.04
        camera.azimuth = 137
        camera.elevation = -23

        def capture(model, data, phase):
            nonlocal renderer
            if renderer is None:
                renderer = mj.Renderer(model, height=360, width=480)
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render().copy())
            frames.append((image, phase))

        try:
            results[str(force)] = run_trial(spec, force, capture=capture)
        finally:
            if renderer is not None:
                renderer.close()
        streams.append(frames)

    images = []
    font = ImageFont.load_default(size=18)
    for low, high in zip(*streams, strict=True):
        canvas = Image.new("RGB", (960, 423), "#111827")
        draw = ImageDraw.Draw(canvas)
        for x, (image, phase), force in zip((0, 480), (low, high), (4, 12), strict=True):
            canvas.paste(image, (x, 40))
            draw.text((x+12, 10), f"Panda pinch   |   {force} N / finger", font=font, fill="white")
            hold = results[str(force)]["success"]
            label = f"Hold: {'PASS' if hold else 'FAIL'}" if phase == "hold" else phase.title()
            draw.text((x+12, 400), label, font=font, fill="#e2e8f0")
        images.append(canvas)
    images[0].save(out / "panda_demo.gif", save_all=True, append_images=images[1:], duration=32, loop=0)
    write_json(out / "demo_metrics.json", results)
