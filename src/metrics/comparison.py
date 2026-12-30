"""Metrics for repeated paired forecasts, keeping correlated windows together."""

import numpy as np
import pandas as pd


def summarize(errors, hz):
    """Pool scalar distances, not predicted positions. Last axis is prediction time."""
    d = np.asarray(errors, dtype=np.float64)
    if d.ndim < 2 or not d.size or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Expected finite nonnegative window distances")
    ade = d.mean(axis=-1)
    result = {
        "ADE_m": ade.mean(),
        "FDE_m": d[..., -1].mean(),
        "RMSE_m": np.sqrt(np.mean(d**2)),
        "median_ADE_m": np.median(ade),
        "p95_ADE_m": np.quantile(ade, 0.95),
        "p95_FDE_m": np.quantile(d[..., -1], 0.95),
    }
    for sec in (1, 3, 5):
        if sec * hz <= d.shape[-1]:
            result[f"error_{sec}s_m"] = d[..., sec * hz - 1].mean()
    return result


def paired_intervals(rows, draws, seed):
    """Paired, crossed bootstrap of training seeds and recordings within scenario.

    Each row represents one complete recording for one training seed, with
    precomputed paired differences. Resampling windows would understate uncertainty.
    """
    required = ["kind", "scene", "seed", "delta_ADE_m", "delta_FDE_m", "windows"]
    if rows.empty or rows[required].isna().any().any() or rows.windows.nunique() != 1:
        raise ValueError("Expected complete, equally sized synthetic recordings")
    if (
        rows.duplicated(["scene", "seed"]).any()
        or rows.groupby("scene").kind.nunique().max() > 1
    ):
        raise ValueError("Duplicated or ambiguous recording")
    rng = np.random.default_rng(seed)
    seeds = sorted(rows.seed.unique())
    n = len(seeds)
    if n < 2 or draws < 1:
        raise ValueError("Repeated training seeds and positive draw count required")
    # Use the same sampled network across all kinds in each bootstrap replicate.
    seed_ix = rng.integers(n, size=(draws, n, 1))
    results, samples, matrices = [], [], []

    def describe(kind, matrix, sample):
        # matrix has dimensions [training seed, recording, metric]
        for j, metric in enumerate(("ADE", "FDE")):
            lower, upper = np.quantile(sample[:, j], [0.025, 0.975])
            delta = matrix[..., j]
            results.append(
                {
                    "kind": kind,
                    "metric": metric,
                    "delta_m": delta.mean(),
                    "low_m": lower,
                    "high_m": upper,
                    "improved_recordings": int((delta.mean(axis=0) < 0).sum()),
                    "recordings": delta.shape[1],
                    "improved_seeds": int((delta.mean(axis=1) < 0).sum()),
                    "training_seeds": n,
                }
            )

    for kind, group in rows.groupby("kind", sort=True):
        columns = ["delta_ADE_m", "delta_FDE_m"]
        blocks = [
            group.pivot(index="seed", columns="scene", values=c).reindex(seeds) for c in columns
        ]
        matrix = np.stack(blocks, axis=-1)
        m = matrix.shape[1]
        if m < 2 or not np.isfinite(matrix).all():
            raise ValueError("Missing seed/recording pair or too few recordings")
        # A sampled recording contains all windows, shared across both networks and seeds.
        scene_ix = rng.integers(m, size=(draws, 1, m))
        sample = matrix[seed_ix, scene_ix].mean(axis=(1, 2))
        describe(kind, matrix, sample)
        matrices.append(matrix)
        samples.append(sample)
    describe(
        "all",
        np.concatenate(matrices, axis=1),
        np.average(samples, axis=0, weights=[m.shape[1] for m in matrices]),
    )
    return pd.DataFrame(results)


def compare_recordings(test, errors, seeds, kinds):
    """One row per recording and paired seed. Deltas are interaction minus ego."""
    ego, interaction = errors["LSTM"], errors["Interaction LSTM"]
    if ego.shape != interaction.shape or ego.shape[:2] != (len(seeds), len(test.history)):
        raise ValueError("Paired predictions must use the same seeds and windows")
    rows = []
    for scene in np.unique(test.scenes):
        ix = np.flatnonzero(test.scenes == scene)
        for i, seed in enumerate(seeds):
            a, b = ego[i, ix], interaction[i, ix]
            rows.append(
                {
                    "kind": kinds[scene],
                    "scene": scene,
                    "seed": seed,
                    "windows": len(ix),
                    "ego_ADE_m": a.mean(),
                    "interaction_ADE_m": b.mean(),
                    "delta_ADE_m": b.mean() - a.mean(),
                    "ego_FDE_m": a[:, -1].mean(),
                    "interaction_FDE_m": b[:, -1].mean(),
                    "delta_FDE_m": b[:, -1].mean() - a[:, -1].mean(),
                }
            )
    return pd.DataFrame(rows)


def write_tables(test, errors, timings, cfg, run, out):
    """Errors are [seed, window, forecast step], with one slice for CV and CA."""
    opts = run["options"]
    seeds = opts["training_seeds"]
    kinds = {f"synthetic-{kind}-{s}": kind for kind, s in run["scenes"]["test"]}
    labels = np.asarray([kinds[s] for s in test.scenes])
    groups = {
        "all": slice(None),
        **{k: np.flatnonzero(labels == k) for k in sorted(set(labels))},
    }
    summary, runs, scenarios, failures, sensitivity = [], [], [], [], []
    curves = {"seconds": np.arange(1, cfg.future + 1) / cfg.hz}
    for model, d in errors.items():
        seed_ids = seeds if model in ("LSTM", "Interaction LSTM") else [None]
        if d.shape != (len(seed_ids), len(test.history), cfg.future):
            raise ValueError("Incorrect error array shape")
        summary.append(
            {
                "model": model,
                **summarize(d, cfg.hz),
                "median_ms": np.median(timings[model]),
                "p95_ms": np.percentile(timings[model], 95),
            }
        )
        curves[model] = d.mean(axis=(0, 1))
        for i, seed in enumerate(seed_ids):
            tag = {"model": model, "seed": seed}
            runs.append({**tag, **summarize(d[i], cfg.hz)})
            ade = d[i].mean(axis=1)
            for j in np.argsort(-ade, kind="stable")[:10]:
                failures.append(
                    {
                        **tag,
                        "scene": test.scenes[j],
                        "vehicle_id": test.vehicle_ids[j],
                        "frame": test.frames[j],
                        "ADE_m": ade[j],
                        "FDE_m": d[i, j, -1],
                    }
                )
        for kind, ix in groups.items():
            if kind != "all":
                scenarios.append({"kind": kind, "model": model, **summarize(d[:, ix], cfg.hz)})
    paired = compare_recordings(test, errors, seeds, kinds)
    for kind in sorted(set(labels)):
        other = paired.loc[paired.kind != kind]
        sensitivity.append(
            {
                "excluded_kind": kind,
                "delta_ADE_m": other.delta_ADE_m.mean(),
                "delta_FDE_m": other.delta_FDE_m.mean(),
            }
        )
    intervals = paired_intervals(paired, opts["bootstrap_draws"], opts["bootstrap_seed"])
    tables = {
        "metrics": pd.DataFrame(summary),
        "by_seed": pd.DataFrame(runs),
        "by_scenario": pd.DataFrame(scenarios),
        "worst_windows": pd.DataFrame(failures),
        "horizon": pd.DataFrame(curves),
        "paired": paired,
        "intervals": intervals,
        "leave_one_out": pd.DataFrame(sensitivity),
    }
    for name, table in tables.items():
        if "seed" in table:
            table["seed"] = table.seed.astype("Int64")
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
    return tables
