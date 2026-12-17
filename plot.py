"""所有图从 CSV 重建。训练/验证与最终独立测试严格分开。"""

import argparse
from collections import Counter
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from evaluate import write_rows
from settings import PERIOD, TRAIN

MODES = ["baseline", "rpl", "rfl", "hrrl"]
COLORS = ["#586b7b", "#2563ad", "#c26214", "#00766a"]
INK = "#143045"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbc8cd",
        "axes.labelcolor": INK,
        "text.color": INK,
        "ytick.color": INK,
        "xtick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.grid": True,
        "grid.color": "#e5ebee",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "font.size": 10,
    }
)


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def col(rows, name):
    return np.array([float(r[name]) for r in rows])


def save(fig, title, subtitle, path):
    fig.suptitle(title, x=0.065, ha="left", fontsize=18, weight="bold", y=0.978)
    fig.text(0.065, 0.916, subtitle, fontsize=10, color="#52677a", va="top")
    fig.tight_layout(rect=[0.025, 0.02, 0.985, 0.88], h_pad=2, w_pad=2)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def training(runs, out, scenario, seed):
    training, axes = plt.subplots(2, 2, figsize=(12, 8))
    ppo, loss = plt.subplots(2, 3, figsize=(13, 8))
    course, grid = plt.subplots(2, 3, figsize=(13, 7))
    for i, mode in enumerate(MODES[1:]):
        path = runs / mode / scenario / f"seed_{seed:04d}"
        ev = read(path / "evaluation.csv")
        tr = read(path / "train.csv")
        cur = read(path / "curriculum.csv")
        color = COLORS[i + 1]
        x = col(tr, "step") / 1000
        axes[0, 0].plot(
            col(ev, "step") / 1000, col(ev, "success"), "o-", ms=4, label=mode.upper(), color=color
        )
        # 按最近 10 次更新内的完整回合数加权，原始数据保存在 train.csv。
        count = col(tr, "episodes")
        rate = col(tr, "success")
        rolling = lambda y: np.convolve(y, np.ones(10), "full")[: len(y)]
        axes[0, 1].plot(x, rolling(rate * count) / np.maximum(1, rolling(count)), color=color)
        for j, (key, unit, scale) in enumerate(
            [("sigma_p", "Position SD (mm)", 1000), ("sigma_r", "Tilt SD (rad)", 1)]
        ):
            axes[1, j].plot(x, col(tr, key) * scale, color=color)
            ax = grid[j, i]
            for env in sorted(set(col(cur, "env"))):
                select = col(cur, "env") == env
                ax.step(
                    col(cur, "step")[select] / 1000,
                    col(cur, key)[select] * scale,
                    where="post",
                    alpha=0.27,
                    lw=0.9,
                    color=color,
                )
            ax.plot(x, col(tr, key) * scale, color=color, lw=2.6)
            ax.set_title(mode.upper() + "   /   " + unit, loc="left")
            ax.set_ylim(bottom=0)
        for ax, key, title in zip(
            loss.flat,
            ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "std"],
            [
                "Policy loss",
                "Value MSE",
                "Gaussian entropy",
                "Approximate KL",
                "Clip fraction",
                "Mean Gaussian SD",
            ],
        ):
            ax.plot(x, col(tr, key), lw=1.35, color=color, label=mode.upper())
            ax.set_title(title, loc="left")
    axes[0, 0].legend(ncol=3, loc="lower left", fontsize=9)
    loss[0, 0].legend(fontsize=8)
    for ax in axes[0]:
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(bottom=0)
    for ax, title in zip(
        axes.flat,
        [
            "Fixed validation success",
            "Training success  /  10 updates",
            "Mean position SD (mm)",
            "Mean tilt SD (rad)",
        ],
    ):
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
    for panel in [axes, loss, grid]:
        for ax in panel[-1]:
            ax.set_xlabel("Effective decisions (thousands)")
    save(
        training,
        "Insertion learning curves   /   " + scenario.upper(),
        "One training seed. Fixed validation cases are separate from the adaptive training distribution.",
        out / "learning.png",
    )
    save(
        ppo,
        "Recurrent PPO diagnostics",
        "Raw minibatch averages per update. Entropy is measured before tanh.",
        out / "ppo.png",
    )
    save(
        course,
        "Independent adaptive curricula",
        "Thin lines show individual environments. Heavy lines show their mean.",
        out / "curriculum.png",
    )


def compare(out, scenario):
    series = [read(out / f"{m}_{scenario}.csv") for m in MODES]
    n = len(series[0])
    base = col(series[0], "success")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    summary = []
    for i, (mode, rows) in enumerate(zip(MODES, series)):
        for key in ["case", "dx_mm", "dy_mm", "nx", "ny", "nz"]:
            np.testing.assert_array_equal(col(rows, key), col(series[0], key))
        y = col(rows, "success")
        sr = y.mean()
        z = 1.96
        center = (sr + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(sr * (1 - sr) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        lo, hi = center - half, center + half
        counts = Counter(r["reason"] for r in rows)
        summary.append(
            dict(
                mode=mode,
                episodes=n,
                success=int(y.sum()),
                rate=sr,
                lo=lo,
                hi=hi,
                search_timeout=counts["search_timeout"],
                insert_timeout=counts["insert_timeout"],
                other_failure=n - y.sum() - counts["search_timeout"] - counts["insert_timeout"],
                gained=int(sum(y > base)),
                lost=int(sum(y < base)),
                peak_force_p95=np.percentile(col(rows, "peak_force_N"), 95),
                success_time_s=np.mean(col(rows, "ticks")[y == 1]) * PERIOD if y.any() else None,
            )
        )
        axs[0].bar(i, sr, width=0.63, color=COLORS[i])
        axs[0].errorbar(i, sr, yerr=[[sr - lo], [hi - sr]], color=INK, capsize=5)
        axs[0].text(i, hi + 0.005, f"{sr:.1%}", ha="center", weight="bold")
    axs[0].set_ylim(0, max(s["hi"] for s in summary) * 1.2)
    axs[0].set_xticks(range(4), [m.upper() for m in MODES])
    axs[0].yaxis.set_major_formatter(PercentFormatter(1))
    axs[0].set_title("Success rate   /   95% Wilson interval", loc="left")
    bottom = np.zeros(4)
    for key, label, color in [
        ("success", "Success", "#008575"),
        ("search_timeout", "Search timeout", "#7389a4"),
        ("insert_timeout", "Insertion timeout", "#e7a45b"),
        ("other_failure", "Other", "#bf5163"),
    ]:
        values = np.array([s[key] for s in summary])
        axs[1].barh(range(4), values, left=bottom, height=0.6, label=label, color=color)
        for i, v in enumerate(values):
            if v / n > 0.045:
                axs[1].text(
                    bottom[i] + 0.5 * v,
                    i,
                    str(int(v)),
                    va="center",
                    ha="center",
                    color=INK if key == "insert_timeout" else "white",
                    weight="bold",
                )
        bottom += values
    axs[1].set_yticks(range(4), [m.upper() for m in MODES])
    axs[1].invert_yaxis()
    axs[1].set_title("Episode outcomes   /   counts", loc="left")
    axs[1].legend(ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    write_rows(out / "summary.csv", summary)
    save(
        fig,
        "Held-out evaluation   /   " + scenario.upper(),
        f"{n} matched hole poses per method. Intervals describe case sampling, not variation across training seeds.",
        out / "comparison.png",
    )


def trace(path):
    rows = read(path)
    t = col(rows, "t")
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    for ax, (key, title, labels, offset, scale) in zip(
        axes.flat,
        [
            ("wrench", "Contact force (N)", "XYZ", 0, 1),
            ("wrench", "Contact moment at TCP (N m)", "XYZ", 3, 1),
            ("effort", "Measured joint torque (N m)", "123456", 0, 1),
            ("delta_tau", "Applied torque residual (N m)", "123456", 0, 1),
            ("delta_q", "Virtual joint displacement (mrad)", "123456", 0, 1000),
            ("depth_mm", "Depth along hole axis (mm)", "Z", 0, 1),
        ],
    ):
        for i, label in enumerate(labels):
            y = col(rows, key if key == "depth_mm" else key + str(offset + i))
            ax.plot(t, scale * y, label=label, lw=1.25)
        for stage in ["search", "insert"]:
            active = t[np.array([r["stage"] == stage for r in rows])]
            if len(active):
                ax.axvspan(active[0] - PERIOD, active[-1], color="#b5e7de", alpha=0.3)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, t[-1])
        ax.legend(ncol=len(labels), fontsize=8, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    save(
        fig,
        "Control trace   /   " + path.stem.replace("_", " ").upper(),
        "Signals sampled at 40 Hz. Shading marks search and insertion. Depth is a diagnostic only.",
        path.with_name(path.stem + "_trace.png"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--seed", type=int, default=TRAIN["seed"])
    p.add_argument("--scenario", default=TRAIN["scenario"])
    p.add_argument("--trace-only", action="store_true")
    args = p.parse_args()
    if not args.trace_only:
        training(args.runs, args.results, args.scenario, args.seed)
        compare(args.results, args.scenario)
    for path in (args.results / "videos").glob("*.csv"):
        trace(path)
