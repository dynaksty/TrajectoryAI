"""One random forest per axis. The replay checkpoint contains only numerical arrays."""

import json
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import ROOT
from src.data.maneuvers import AXES, COLUMNS, prediction_row

LOCAL_MODEL = ROOT / "checkpoints/maneuvers.npz"
DEMO_MODEL = ROOT / "demo/maneuvers.npz"


def log_scores(p):
    return np.log(np.clip(p, 1e-6, 1.0))


@dataclass
class Forest:
    """Portable inference representation. Each node stores global child indices."""

    roots: np.ndarray
    children: np.ndarray
    features: np.ndarray
    thresholds: np.ndarray
    votes: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray

    @classmethod
    def from_sklearn(cls, rf, calibrator):
        trees = [est.tree_ for est in rf.estimators_]
        roots = np.cumsum([0] + [tree.node_count for tree in trees[:-1]], dtype=np.int32)
        children, features, thresholds, votes = [], [], [], []
        for root, tree in zip(roots, trees):
            for_child = np.column_stack((tree.children_left, tree.children_right))
            leaf = tree.children_left < 0
            # At a leaf both branches stay put until all trees have finished.
            for_child[leaf] = np.flatnonzero(leaf)[:, None]
            children.append(for_child + root)
            features.append(np.maximum(tree.feature, 0))
            thresholds.append(tree.threshold)
            counts = tree.value[:, 0, :]
            votes.append(counts / counts.sum(axis=1, keepdims=True))
        return cls(
            roots,
            np.vstack(children).astype(np.int32),
            np.concatenate(features).astype(np.int32),
            np.concatenate(thresholds),
            np.vstack(votes),
            calibrator.coef_,
            calibrator.intercept_,
        )

    def raw(self, x):
        nodes = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        rows = np.arange(len(x))[:, None]
        # Child indices increase strictly within a tree until a leaf is reached.
        for _ in range(len(self.children)):
            right = x[rows, self.features[nodes]] > self.thresholds[nodes]
            nxt = self.children[nodes, right.astype(np.int8)]
            if np.array_equal(nxt, nodes):
                return self.votes[nodes].mean(axis=1)
            nodes = nxt
        raise ValueError("Invalid tree topology")

    def probabilities(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(COLUMNS) or not np.isfinite(x).all():
            raise ValueError("Expected finite classifier observations")
        raw = np.concatenate(
            [self.raw(chunk) for chunk in np.array_split(x, 1 + len(x) // 2048)]
        )
        return softmax(log_scores(raw) @ self.coef.T + self.intercept, axis=1)


def fit_forests(train, validation, cfg):
    """Class-balanced trees see train only. Calibration uses held-out validation labels."""
    settings = cfg.maneuvers
    params = {
        name: settings[name]
        for name in (
            "n_estimators",
            "max_depth",
            "max_features",
            "min_samples_leaf",
            "class_weight",
        )
    }
    models = {}
    if set(train.scenes) & set(validation.scenes):
        raise ValueError("Train and validation must use different scenes")
    for axis, name in enumerate(AXES):
        y, y_val = train.y[:, axis], validation.y[:, axis]
        if set(y) != {0, 1, 2} or set(y_val) != {0, 1, 2}:
            raise ValueError(
                f"{name} requires all three classes in train and validation. "
                "Increase split_repeats or reduce data.stride."
            )
        forest = RandomForestClassifier(
            random_state=cfg.seed + axis, n_jobs=settings["jobs"], **params
        )
        forest.fit(train.x, y)
        raw = forest.predict_proba(validation.x)
        calibration = LogisticRegression(
            C=settings["calibration_c"],
            max_iter=settings["calibration_max_iter"],
            tol=settings["calibration_tol"],
        )
        calibration.fit(log_scores(raw), y_val)
        model = Forest.from_sklearn(forest, calibration)
        # Verify export against scikit-learn including class order and calibration.
        np.testing.assert_allclose(
            model.probabilities(validation.x),
            calibration.predict_proba(log_scores(raw)),
            atol=1e-8,
        )
        models[name] = model
    return models


def signature(cfg):
    return {
        "schema": 1,
        "columns": list(COLUMNS),
        "classes": {k: list(v) for k, v in AXES.items()},
        "hz": cfg.hz,
        "past": cfg.past,
        "horizons": cfg.horizons,
        "speed_delta_mps": cfg.maneuvers["speed_delta_mps"],
    }


def save_models(path, models, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{axis}_{k}": v for axis, model in models.items() for k, v in vars(model).items()
    }
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, metadata=json.dumps(signature(cfg)), **arrays)
    tmp.replace(path)


def load_models(path, cfg):
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(archive["metadata"].item()) != signature(cfg):
            raise ValueError("Incompatible classifier features, timing or labels. Retrain.")
        return {
            axis: Forest(**{key: archive[f"{axis}_{key}"] for key in Forest.__annotations__})
            for axis in AXES
        }


def predict_maneuvers(models, history, surroundings, steps, cfg):
    row = prediction_row(history, surroundings, steps, cfg)
    return {
        axis: dict(zip(labels, models[axis].probabilities(row)[0].tolist()))
        for axis, labels in AXES.items()
    }
