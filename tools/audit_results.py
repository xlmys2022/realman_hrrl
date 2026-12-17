"""交叉核对采样计数、模型、评估难度和回放；不执行额外训练。"""

from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.stats import binomtest
from plot import read, col, MODES
from controllers.residual import DIMS
from env import Curriculum


def audit():
    root = Path("results")
    baseline = read(root / "baseline_both.csv")
    assert len(baseline) == 300
    course = Curriculum("both", False)
    rng = np.random.default_rng(90001)
    for row in baseline:
        p, R = course.sample(rng)
        np.testing.assert_allclose(
            [float(row["dx_mm"]), float(row["dy_mm"])], (p[:2] - [0.45, 0]) * 1000
        )
        np.testing.assert_allclose([float(row[k]) for k in ("nx", "ny", "nz")], R[:, 2])
    for mode in MODES:
        rows = read(root / f"{mode}_both.csv")
        assert len(rows) == len(baseline)
        for key in ["case", "dx_mm", "dy_mm", "nx", "ny", "nz"]:
            np.testing.assert_array_equal(col(rows, key), col(baseline, key))
        y = col(rows, "success")
        dist = np.hypot(70 - col(rows, "depth_mm"), col(rows, "lateral_mm"))
        np.testing.assert_array_equal(y, dist < 5)
        print(mode, Counter(r["reason"] for r in rows))
        if mode == "baseline":
            continue
        path = Path("runs") / mode / "both/seed_0001"
        assert len(read(path / "warmup.csv")) == 50
        ck = torch.load(path / "checkpoints/final.pt", map_location="cpu", weights_only=True)
        assert ck["config"]["mode"] == mode and ck["config"]["seed"] == 1
        assert ck["step"] == 200000 and ck["policy"]["log_std"].numel() == DIMS[mode]
        assert ck["policy"]["actor.4.weight"].count_nonzero() > 0
        assert len(list((path / "checkpoints").glob("step_*.pt"))) == 11
        tr = read(path / "train.csv")
        assert np.isfinite(np.array([list(row.values()) for row in tr], float)).all()
        closed = read(path / "episodes.csv")
        partial = sum(a is not None for e in ck["sampler"]["envs"] for a in e["actions"])
        assert sum(col(closed, "steps")) + partial == ck["step"] == int(tr[-1]["step"])
        ev = read(path / "evaluation.csv")
        np.testing.assert_array_equal(col(ev, "step"), np.arange(0, 200001, 20000))
        with np.load(root / f"{mode}_both.npz") as act:
            for r in rows:
                if int(r["decisions"]):
                    a = act[r["case"]]
                    assert a.shape == (int(r["decisions"]), DIMS[mode])
                    assert np.isfinite(a).all() and np.max(abs(a)) <= 1
        base = col(baseline, "success")
        plus, minus = int(sum(y > base)), int(sum(y < base))
        print(
            "completed episodes",
            len(closed),
            "partial steps",
            partial,
            "updates",
            len(tr),
            "gained/lost",
            plus,
            minus,
            "exact paired p",
            binomtest(plus, plus + minus).pvalue if plus + minus else 1,
        )
    for path in (root / "videos").glob("*_*.csv"):
        mode, case = path.stem.split("_")
        expected = read(root / f"{mode}_both.csv")[int(case)]
        trace = read(path)
        assert len(trace) == int(expected["ticks"]) and trace[-1]["reason"] == expected["reason"]
        np.testing.assert_allclose(
            float(trace[-1]["depth_mm"]), float(expected["depth_mm"]), atol=1e-8
        )
        print(path.name, len(trace), trace[-1]["reason"])
    print("All checks passed.")


if __name__ == "__main__":
    audit()
