"""I-24 MOTION v1.x, four documented westbound lanes. Read records lazily."""

import json

import numpy as np
import pandas as pd

from src.data.highway import FT, recording


def page_records(paths):
    """Hugging Face dataset viewer pages, one complete trajectory per row."""
    for path in paths:
        page = json.loads(path.read_bytes())
        for item in page["rows"]:
            if item["truncated_cells"]:
                raise ValueError(f"Incomplete I-24 trajectory in {path}")
            yield item["row"]


def json_records(path):
    """Stream a large official JSON array with the optional ijson dependency."""
    import ijson

    with path.open("rb") as stream:
        yield from ijson.items(stream, "item", use_float=True)


def i24(records, start, duration=60, hz=5):
    """Sample a time interval [start, start + duration) without looking ahead.

    Timestamps are quantized to microseconds before comparison because epoch seconds
    are floating point. Each tick uses the latest observation at most one 25 Hz
    sample old. Missing ticks remain gaps. The two travel directions never mix.
    """
    if hz not in (1, 5, 25) or duration <= 0 or duration * hz != int(duration * hz):
        raise ValueError("Check I-24 sample rate and duration")
    ticks = round(start * 1_000_000) + np.arange(int(duration * hz)) * (1_000_000 // hz)
    pieces = []
    for row in records:
        if row["direction"] != -1:
            continue
        if row["last_timestamp"] < start or row["first_timestamp"] >= start + duration:
            continue
        t, x, y = (
            np.asarray(row[key], dtype=float)
            for key in ("timestamp", "x_position", "y_position")
        )
        if not len(t) or t.ndim != 1 or t.shape != x.shape or t.shape != y.shape:
            raise ValueError("Inconsistent I-24 arrays")
        if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError("Invalid I-24 timestamps")
        micros = np.rint(t * 1_000_000).astype(np.int64)
        idx = np.searchsorted(micros, ticks, side="right") - 1
        valid = (idx >= 0) & (ticks - micros[idx] < 40_000)
        valid &= (y[idx] >= 12) & (y[idx] < 60)
        if not valid.any():
            continue
        take = idx[valid]
        key = row["_id"]
        length = float(row["length"])
        # WB x decreases. A rear-centre point moves forward by half the length.
        pieces.append(
            pd.DataFrame(
                {
                    "source_id": str(key["$oid"] if isinstance(key, dict) else key),
                    "frame": np.flatnonzero(valid),
                    "x": (-x[take] + length / 2) * FT,
                    "y": (54 - y[take]) * FT,
                    "width": float(row["width"]) * FT,
                    "length": length * FT,
                    "vehicle_type": "truck" if row["coarse_vehicle_class"] in (4, 5) else "car",
                    "lane": 5 - np.floor(y[take] / 12).astype(int),
                }
            )
        )
    if not pieces:
        raise ValueError("No westbound mainline observations for this interval")
    return recording(
        pd.concat(pieces, ignore_index=True), f"i24_wb_{start}", "I-24 MOTION", 4, hz
    )
