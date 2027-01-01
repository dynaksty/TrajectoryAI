"""Common road axes for measured tracks. Distances in metres, time in seconds."""

import numpy as np
import pandas as pd

from src.simulation.generator import COLUMNS

FT = 0.3048
LANE_WIDTH = 12 * FT


def recording(points, scene, source, lanes, hz):
    """Split interrupted tracks and infer motion using only current and earlier positions.

    Input is already on a shared time grid. source_id is local to this recording.
    A new internal ID after each gap prevents a window from spanning the gap.
    """
    data = points.sort_values(["source_id", "frame"]).reset_index(drop=True).copy()
    if data.empty:
        raise ValueError(f"No usable points in {scene}")
    if data.duplicated(["source_id", "frame"]).any():
        raise ValueError("Conflicting positions for one vehicle at the same time")
    if not np.isfinite(data[["x", "y", "width", "length", "lane", "frame"]]).all().all():
        raise ValueError("Non-finite measurement")
    if (
        not data.lane.isin(range(1, lanes + 1)).all()
        or (data[["width", "length"]] <= 0).any().any()
    ):
        raise ValueError("Invalid lane or dimensions")
    gap = data.source_id.ne(data.source_id.shift()) | data.frame.diff().ne(1)
    data["id"] = gap.cumsum()
    data["time"] = data.frame / hz
    data["scene"], data["scenario"] = scene, source
    data["offset"] = data.y - (data.lane - 1) * LANE_WIDTH
    data["left"] = (data.lane < lanes).astype(int)
    data["right"] = (data.lane > 1).astype(int)
    # Backward one-second secants reduce amplification of frame-level camera noise.
    # Both differences cover one second, so no additional scale factor is required.
    tracks = data.groupby("id", sort=False)
    data[["vx", "vy"]] = tracks[["x", "y"]].diff(hz)
    data[["ax", "ay"]] = tracks[["vx", "vy"]].diff(hz)
    data["heading"] = np.arctan2(data.vy, data.vx)
    ready = data.dropna(subset=["ax", "ay"])
    if ready.empty:
        raise ValueError("No track after causal derivative warm-up")
    return ready[COLUMNS].reset_index(drop=True)


MAIN_LANES = {"i-80": 6, "us-101": 5}
NGSIM_FIELDS = (
    "location,global_time,frame_id,vehicle_id,local_x,local_y,v_length,v_width,v_class,lane_id"
)


def ngsim(path, hz=5):
    """One CSV from the USDOT freeway table, at native 10 Hz or on the target grid."""
    if hz not in (1, 2, 5, 10):
        raise ValueError("NGSIM requires a rate dividing 10 Hz")
    data = pd.read_csv(path)
    data.columns = data.columns.str.lower()
    data = data[NGSIM_FIELDS.split(",")].drop_duplicates()
    epochs = (data.global_time - 100 * data.frame_id).unique()
    if len(epochs) != 1 or data.location.nunique() != 1 or data.isna().any().any():
        raise ValueError("Expected one complete NGSIM recording per file")
    site = data.location.iloc[0].lower()
    if site not in MAIN_LANES:
        raise ValueError("Only I-80 and US-101 mainline are supported")
    lanes = MAIN_LANES[site]
    step = 10 // hz
    keep = (
        data.lane_id.between(1, lanes) & data.v_class.isin([2, 3]) & (data.frame_id % step == 0)
    )
    d = data.loc[keep]
    points = pd.DataFrame(
        {
            "source_id": d.vehicle_id,
            "frame": d.frame_id // step,
            "x": (d.local_y - d.v_length / 2) * FT,  # front centre -> vehicle centre
            "y": ((lanes - 0.5) * 12 - d.local_x) * FT,
            "width": d.v_width * FT,
            "length": d.v_length * FT,
            "vehicle_type": np.where(d.v_class == 3, "truck", "car"),
            "lane": lanes + 1 - d.lane_id,
        }
    )
    return recording(points, f"{site}_{int(epochs[0])}", "NGSIM", lanes, hz)
