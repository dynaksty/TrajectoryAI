import numpy as np


def distances(pred, truth):
    p, y = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    if p.shape != y.shape or p.ndim not in (2, 3) or p.shape[-1] != 2 or not p.size:
        raise ValueError("Expected identical nonempty [T,2] or [N,T,2] arrays")
    return np.linalg.norm(p - y, axis=-1)


def scores(pred, truth, hz):
    d = distances(pred, truth)
    result = {
        "ADE_m": float(d.mean()),
        "FDE_m": float(d[..., -1].mean()),
        "RMSE_m": float(np.sqrt(np.mean(d**2))),
    }
    for sec in (1, 3, 5):
        if sec * hz <= d.shape[-1]:
            result[f"error_{sec}s_m"] = float(d[..., sec * hz - 1].mean())
    return result
