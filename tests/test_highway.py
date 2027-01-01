import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.dataset import windows
from src.data.features import index_frames, neighbor_history, recording_context
from src.data.highway import FT, ngsim
from src.data.highway_sample import MANIFEST, SPLITS, digest, urls, verify
from src.data.i24 import i24, json_records, page_records
from src.training.highway import experiment_config, make_group, run_info


def road(n=120):
    frame = np.arange(n)
    return pd.DataFrame(
        {
            "location": "i-80",
            "global_time": 100000 + frame * 100,
            "frame_id": frame,
            "vehicle_id": 10,
            "local_x": 6,
            "local_y": 10 + 3 * frame,
            "v_length": 20,
            "v_width": 7,
            "v_class": 2,
            "lane_id": 1,
        }
    )


def csv(tmp_path, df):
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)
    return path


def trajectory():
    timestamps = np.arange(350) / 25
    return {
        "_id": {"$oid": "A"},
        "timestamp": timestamps.tolist(),
        "x_position": (500 - 40 * timestamps).tolist(),
        "y_position": [18] * len(timestamps),
        "first_timestamp": 0,
        "last_timestamp": timestamps[-1].item(),
        "direction": -1,
        "width": 8,
        "length": 16,
        "coarse_vehicle_class": 4,
    }


def test_ngsim_si_center_lane_duplicate_and_ramps(tmp_path):
    base = road()
    mixed = pd.concat(
        [
            base,
            base,
            base.assign(vehicle_id=20, lane_id=7),
            base.assign(vehicle_id=30, v_class=1),
        ]
    )
    scene = ngsim(csv(tmp_path, mixed))
    assert scene.scene.unique().tolist() == ["i-80_100000"]
    assert len(scene) == 50
    assert (scene.lane == 6).all() and (scene.left == 0).all() and (scene.right == 1).all()
    np.testing.assert_allclose(scene.x, scene.time * 30 * FT)
    np.testing.assert_allclose(scene.vx, 30 * FT)
    np.testing.assert_allclose(scene.offset, 0, atol=1e-10)
    np.testing.assert_allclose(scene.ax, 0, atol=1e-10)
    np.testing.assert_allclose(scene.length, 20 * FT)


def test_reject_mixed_recordings_conflicts_and_gaps(tmp_path):
    data = road(160)
    with pytest.raises(ValueError, match="one complete"):
        ngsim(csv(tmp_path, pd.concat([data, data.assign(global_time=data.global_time + 500)])))
    with pytest.raises(ValueError, match="Conflicting"):
        ngsim(csv(tmp_path, pd.concat([data, data.iloc[:1].assign(local_y=200)])))
    split = ngsim(csv(tmp_path, data.drop(index=80)))
    assert split.id.nunique() == 2
    with pytest.raises(ValueError, match="No complete"):
        windows([split], load_config())


def test_westbound_and_causal_sampling(tmp_path):
    row = trajectory()
    d = i24([row, dict(row, direction=1), dict(row, y_position=[60] * 350)], 0, 14)
    assert d.id.nunique() == 1
    assert (d.lane == 4).all() and (d.vehicle_type == "truck").all()
    np.testing.assert_allclose(d.x, (-500 + d.time * 40 + 8) * FT)
    np.testing.assert_allclose(d.vx, 40 * FT)
    np.testing.assert_allclose(d.offset, 0, atol=1e-10)
    # The next observation is 20 ms *after* the tick. It cannot be used.
    shifted = dict(row, timestamp=(np.asarray(row["timestamp"]) + 0.02).tolist())
    lagged = i24([shifted], 0, 14)
    np.testing.assert_allclose(lagged.x, (-500 + (lagged.time - 0.04) * 40 + 8) * FT)
    with pytest.raises(ValueError, match="arrays"):
        i24([dict(row, x_position=[2])], 0)
    with pytest.raises(ValueError, match="timestamps"):
        i24([dict(row, timestamp=[2] * 350)], 0)
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"rows": [{"row": row, "truncated_cells": ["timestamp"]}]}))
    with pytest.raises(ValueError, match="Incomplete"):
        list(page_records([path]))


def test_official_i24_json_stream(tmp_path):
    pytest.importorskip("ijson")
    path = tmp_path / "sample.json"
    path.write_text(json.dumps([trajectory()]))
    pd.testing.assert_frame_equal(i24(json_records(path), 0), i24([trajectory()], 0))


def test_changed_future_has_no_effect_on_context_or_inputs(tmp_path):
    cfg = experiment_config(load_config())
    data = pd.concat([road(), road().assign(vehicle_id=11, local_y=road().local_y + 70)])
    original = ngsim(csv(tmp_path, data))
    a = windows([original], cfg, with_neighbors=True)
    data.loc[data.frame_id >= 50, "local_y"] += 100
    b = windows([ngsim(csv(tmp_path, data))], cfg, with_neighbors=True)
    np.testing.assert_array_equal(a.history[0], b.history[0])
    np.testing.assert_array_equal(a.context[0], b.context[0])
    assert not np.array_equal(a.target[0], b.target[0])
    assert a.context[0, -1, 0, 0] == pytest.approx(70 * FT)
    with pytest.raises(ValueError, match="appears twice"):
        make_group([original], cfg, {original.scene.iat[0]}, run_info(cfg), "test")


def test_dense_neighbor_search_matches_single_car(tmp_path):
    base = road(108)
    cars = [
        base.assign(
            vehicle_id=i + 1,
            lane_id=i % 6 + 1,
            local_x=(i % 6) * 12 + 6,
            local_y=base.local_y + 16 * i,
        )
        for i in range(133)
    ]
    scene = ngsim(csv(tmp_path, pd.concat(cars)))
    context = recording_context(scene)
    snapshot = index_frames(scene)
    for car in (1, 3, 47, 129, 133):
        track = scene[scene.id == car]
        np.testing.assert_array_equal(context[track.index], neighbor_history(track, snapshot))
    cfg = experiment_config(load_config())
    dense = windows([scene], cfg, with_neighbors=True)
    few = windows([scene], replace(cfg, data={"max_cars": 1, "stride": 5}), with_neighbors=True)
    np.testing.assert_array_equal(few.context, dense.context[: len(few.history)])


def test_pinned_inputs_and_offline_cache(tmp_path):
    files = dict(urls())
    assert set(files) == set(json.loads(MANIFEST.read_text()))
    names = sum(SPLITS.values(), [])
    assert len(set(names)) == len(names) == 6
    assert set(files) == {f"ngsim/{name}.csv" for name in names} | {
        f"i24/{i}.json" for i in range(0, 2500, 100)
    }
    name = next(iter(files))
    with pytest.raises(FileNotFoundError):
        verify(tmp_path)
    (tmp_path / name).parent.mkdir()
    (tmp_path / name).write_bytes(b"partial")
    with pytest.raises(ValueError, match="Unexpected data"):
        verify(tmp_path)
    with pytest.raises(ValueError, match="Incomplete"):
        digest("i24/0.json", b'{"rows":[]}')


def test_label_audit_counts_temporary_transition(tmp_path):
    from src.training.highway_maneuvers import label_audit

    scene = ngsim(csv(tmp_path, road(100)))
    cfg = experiment_config(load_config())
    assert label_audit([scene], cfg)["windows"] == 1
    scene.loc[scene.frame == 30, "lane"] = 5
    audit = label_audit([scene], cfg)
    assert audit["crossed"] == audit["ended_in_original_lane"] == 1
    scene.loc[scene.frame > 30, "lane"] = 5
    assert label_audit([scene], cfg)["ended_in_original_lane"] == 0
