"""Fit on I-80 only. Hold US-101 and I-24 MOTION out for transfer tests."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import DEFAULT, ROOT, load_config
from src.data.dataset import windows
from src.data.highway import ngsim
from src.data.highway_sample import RAW, SPLITS, i24_sample, verify
from src.data.preprocessing import Normalizer
from src.inference.network import NeuralForecast, device_for
from src.training.evaluate import evaluate
from src.training.train import fit

WEIGHTS = ("lstm.pt", "interaction_lstm.pt")


def make_group(scenes, cfg, seen, metadata, split):
    """Check recording identity before generating overlapping windows."""

    def checked():
        for scene in scenes:
            name = scene.scene.iat[0]
            if name in seen:
                raise ValueError(f"Recording appears twice: {name}")
            seen.add(name)
            metadata["recordings"][name] = {
                "split": split,
                "points": len(scene),
                "segments": int(scene.id.nunique()),
            }
            yield scene

    group = windows(checked(), cfg, with_neighbors=True)
    metadata["windows"][split] = len(group.history)
    print(split, len(group.history), "windows", flush=True)
    return group


def train_highway(cfg, raw, output, metadata, seen):
    groups = {}
    for split in ("train", "validation"):
        scenes = (ngsim(raw / "ngsim" / f"{name}.csv", cfg.hz) for name in SPLITS[split])
        groups[split] = make_group(scenes, cfg, seen, metadata, split)
    norm = Normalizer.fit(groups["train"].history)
    for name in WEIGHTS:
        log, best = fit(cfg, groups, norm, output / name, interaction=name == WEIGHTS[1])
        log.to_csv(output / f"{Path(name).stem}.csv", index=False)
        metadata["epochs"][name] = best


def experiment_config(cfg, stride=5, epochs=None, device=None):
    if cfg.hz != 5:
        raise ValueError("The fixed highway sample uses 5 Hz")
    training = cfg.training.copy()
    if epochs is not None:
        training["epochs"] = epochs
    if device:
        training["device"] = device
    return replace(cfg, training=training, data={"max_cars": 100000, "stride": stride})


def run_info(cfg):
    return {
        "config": asdict(cfg),
        "torch": str(torch.__version__),
        "device": str(device_for(cfg.training["device"])),
        "epochs": {},
        "recordings": {},
        "windows": {},
    }


def held_out_groups(cfg, raw, metadata, seen, include_i24):
    scenes = (ngsim(raw / "ngsim" / f"{name}.csv", cfg.hz) for name in SPLITS["US-101"])
    yield "US-101", make_group(scenes, cfg, seen, metadata, "US-101")
    if include_i24:
        yield "I-24", make_group([i24_sample(raw, cfg.hz)], cfg, seen, metadata, "I-24")


def examples(group, seed, path):
    """Fixed random windows selected without ranking models. No absolute coordinates or IDs."""
    rng = np.random.default_rng(seed)
    take = rng.choice(len(group.history), min(20, len(group.history)), replace=False)
    np.savez_compressed(
        path,
        history=group.history[take],
        target=group.target[take],
        context=group.context[take],
    )


def transfer_figure(table, path):
    """Use a shared, zero-based ADE scale to compare roads and training sources."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    roads = table.test.unique()
    fig = Figure(
        figsize=(10.2, 1.65 + 0.53 * len(table) / len(roads)),
        facecolor="#101925",
        layout="constrained",
    )
    colors = {"physics": "#a6bace", "I-80": "#48d7ae", "synthetic": "#ffae57"}
    axes = fig.subplots(1, len(roads), sharey=True, squeeze=False)[0]
    for ax, road in zip(axes, roads):
        data = table[table.test == road]
        bars = ax.barh(
            np.arange(len(data)),
            data.ADE_m,
            height=0.54,
            color=data.training.map(colors),
            zorder=3,
        )
        ax.bar_label(bars, fmt="%.2f", color="#e2ecfc", padding=5, fontsize=11)
        ax.set_yticks(np.arange(len(data)), data.model)
        ax.set_xlim(0, table.ADE_m.max() * 1.23)
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.set_facecolor("#101925")
        ax.set_title(
            "I-24 MOTION" if road == "I-24" else "NGSIM · US-101",
            color="#e2ecfc",
            fontweight="bold",
            loc="left",
            pad=10,
        )
        ax.tick_params(colors="#b4c6de", length=0, pad=6)
        ax.grid(axis="x", color="#28374c")
        ax.spines[:].set_visible(False)
    handles = [
        Patch(color=colors[key], label=name)
        for key, name in (
            ("physics", "Kinematics"),
            ("I-80", "Trained on I-80"),
            ("synthetic", "Trained on simulation"),
        )
        if key in table.training.values
    ]
    axes[0].legend(
        handles=handles,
        frameon=False,
        labelcolor="#dae8f8",
        ncol=len(handles),
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.11),
    )
    fig.suptitle(
        "Average displacement error (m)   /   5 s forecast",
        color="#f0f6ff",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(path, dpi=150)


def benchmark(cfg, groups, weights, output, metadata, *, synthetic=True):
    """Both pairs of models see exactly the same examples and use their own train scalers."""
    sources = {"I-80": weights}
    if synthetic:
        sources["synthetic"] = ROOT / "demo"
    device = metadata["device"]
    networks = {}
    metadata["weights"] = {}
    for source, folder in sources.items():
        paths = [folder / name for name in WEIGHTS]
        networks[source] = [NeuralForecast(p, cfg, device) for p in paths]
        metadata["weights"][source] = {
            p.name: sha256(p.read_bytes()).hexdigest() for p in paths
        }
    tables, curves, recordings = [], [], []
    for site, test in groups:
        examples(test, cfg.seed, output / f"{site}.npz")
        for source, (net, interaction) in networks.items():
            folder = output / "details" / site / source
            results = evaluate(
                net,
                test,
                cfg,
                folder,
                interaction,
                title=f"{site} · networks trained on {source}",
            )
            by_scene = pd.read_csv(folder / "by_scene.csv")
            horizon = pd.read_csv(folder / "horizon.csv").melt(
                id_vars="seconds", var_name="model", value_name="error_m"
            )
            for frame, collector in (
                (results, tables),
                (horizon, curves),
                (by_scene, recordings),
            ):
                frame.insert(0, "test", site)
                frame.insert(1, "training", source)
                analytic = frame.model.isin(["CV", "CA"])
                frame.loc[analytic, "training"] = "physics"
                # Count the train-free baselines once per test road.
                collector.append(frame if source == "I-80" else frame[~analytic])
    for name, parts in (("metrics", tables), ("horizon", curves), ("by_scene", recordings)):
        pd.concat(parts, ignore_index=True).to_csv(
            output / f"{name}.csv", index=False, float_format="%.8f"
        )
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    table = pd.concat(tables, ignore_index=True)
    transfer_figure(table, output / "transfer.png")
    return table


def run(cfg, raw, output, *, replay=None, include_i24=True, synthetic=True):
    metadata = run_info(cfg)
    metadata["sha256"] = verify(raw, include_i24=include_i24)
    output.mkdir(parents=True, exist_ok=True)
    seen = set()
    if replay is None:
        train_highway(cfg, raw, output, metadata, seen)
    else:
        saved = json.loads((replay / "run.json").read_text(encoding="utf-8"))
        if any(
            saved["config"][key] != metadata["config"][key]
            for key in ("seed", "hz", "history_s", "forecast_s", "data")
        ):
            raise ValueError("Sampling, stride or seed differs from the saved run")
        if any(
            saved["sha256"].get(name) != digest for name, digest in metadata["sha256"].items()
        ):
            raise ValueError("Raw files differ from the saved experiment")
        if synthetic and "synthetic" in saved["weights"]:
            for name in WEIGHTS:
                if (
                    sha256((ROOT / "demo" / name).read_bytes()).hexdigest()
                    != saved["weights"]["synthetic"][name]
                ):
                    raise ValueError(f"Synthetic checkpoint changed: {name}")
        for name in WEIGHTS:
            if (
                sha256((replay / name).read_bytes()).hexdigest()
                != saved["weights"]["I-80"][name]
            ):
                raise ValueError(f"Checkpoint changed: {name}")
        seen.update(SPLITS["train"] + SPLITS["validation"])
        metadata["replay"] = True
        metadata["epochs"] = saved["epochs"]
        metadata["training_config"] = saved["config"]
        for name in sorted(seen):
            metadata["recordings"][name] = saved["recordings"][name]
        for split in ("train", "validation"):
            metadata["windows"][split] = saved["windows"][split]
    groups = held_out_groups(cfg, raw, metadata, seen, include_i24)
    return benchmark(cfg, groups, replay or output, output, metadata, synthetic=synthetic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/highway")
    parser.add_argument("--replay", type=Path, help="Reuse a training directory with run.json")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--ngsim-only", action="store_true")
    parser.add_argument(
        "--no-synthetic", action="store_true", help="Skip bundled synthetic checkpoints"
    )
    args = parser.parse_args()
    if args.replay and args.output.resolve() == args.replay.resolve():
        parser.error("Choose a separate output directory for replay")
    if args.replay and args.epochs:
        parser.error("--epochs only applies when fitting")
    cfg = experiment_config(load_config(args.config), args.stride, args.epochs, args.device)
    table = run(
        cfg,
        args.raw,
        args.output,
        replay=args.replay,
        include_i24=not args.ngsim_only,
        synthetic=not args.no_synthetic,
    )
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
