"""HRRL 续训实验。原日志保持原样，按有效策略步拼接作图和统计。"""

from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
from evaluate import write_rows
from plot import read, col, plt, save, PercentFormatter
from settings import CONFIG
from tools.validation_stages import OLD, NEW, OUT, stages


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def training():
    first = checkpoint(OLD / "checkpoints/final.pt")
    restored = checkpoint(NEW / "checkpoints/step_00200000.pt")
    last = checkpoint(NEW / "checkpoints/final.pt")
    for key in ("step", "best", "policy", "optim", "cuda_rng", "rng"):
        torch.testing.assert_close(first[key], restored[key], rtol=0, atol=0)
    assert first["config"] == restored["config"] == last["config"]
    assert first["sampler"]["envs"] == restored["sampler"]["envs"]
    for key in ("h", "c"):
        assert torch.equal(first["sampler"][key], restored["sampler"][key])
    assert last["settings"] == restored["settings"] == CONFIG
    train = read(OLD / "train.csv") + read(NEW / "train.csv")
    course = read(OLD / "curriculum.csv") + read(NEW / "curriculum.csv")
    episodes = read(OLD / "episodes.csv") + read(NEW / "episodes.csv")
    assert np.isfinite(np.array([list(t.values()) for t in train], float)).all()
    assert np.all(np.diff(col(train, "step")) > 0)
    assert len(course) == len(train) * first["config"]["envs"]
    for ck in (first, last):
        pending = sum(a is not None for e in ck["sampler"]["envs"] for a in e["actions"])
        closed = [r for r in episodes if int(r["step"]) <= ck["step"]]
        assert sum(col(closed, "steps")) + pending == ck["step"]
        print(
            "step",
            ck["step"],
            "closed",
            len(closed),
            "partial",
            pending,
            "outcomes",
            Counter(r["reason"] for r in closed),
        )
    assert first["step"] == 200000 and last["step"] == 500000 == int(train[-1]["step"])
    print("restored checkpoint identical; updates", len(train))
    write_rows(OUT / "train_merged.csv", train)
    write_rows(OUT / "curriculum_merged.csv", course)
    write_rows(OUT / "episodes_merged.csv", episodes)
    windows = []
    levels = []
    for start, end in [(0, 200000), (200000, 500000)] + [
        (i, i + 100000) for i in range(0, 500000, 100000)
    ]:
        rows = [r for r in episodes if start < int(r["step"]) <= end]
        tr = [r for r in train if start < int(r["step"]) <= end]
        windows.append(
            dict(
                start=start,
                end=end,
                episodes=len(rows),
                success=col(rows, "success").mean(),
                last_200=col(rows, "success")[-200:].mean(),
                mean_pos_mm=col(rows, "sigma_p").mean() * 1000,
                mean_rot_rad=col(rows, "sigma_r").mean(),
                end_pos_mm=float(tr[-1]["sigma_p"]) * 1000,
                end_rot_rad=float(tr[-1]["sigma_r"]),
                peak_pos_mm=col(rows, "sigma_p").max() * 1000,
                peak_rot_rad=col(rows, "sigma_r").max(),
                search_timeouts=sum(r["reason"] == "search_timeout" for r in rows),
                insert_timeouts=sum(r["reason"] == "insert_timeout" for r in rows),
                overloads=sum(r["reason"] == "overload" for r in rows),
                std=float(tr[-1]["std"]),
                kl=col(tr, "approx_kl").mean(),
            )
        )
        # 以实际难度分层，避免把训练分布变化误认为策略改进。
        pairs = np.round(np.column_stack([col(rows, "sigma_p") * 1000, col(rows, "sigma_r")]), 6)
        for p, a in np.unique(pairs, axis=0):
            select = (pairs[:, 0] == p) & (pairs[:, 1] == a)
            hits = col(rows, "success")[select]
            levels.append(
                dict(
                    start=start,
                    end=end,
                    pos_mm=p,
                    rot_rad=a,
                    episodes=len(hits),
                    success=int(hits.sum()),
                    rate=hits.mean(),
                )
            )
    write_rows(OUT / "windows.csv", windows)
    write_rows(OUT / "difficulty.csv", levels)
    return train, course


def paired():
    old = read("results/hrrl_both.csv")
    new = read(OUT / "hrrl_both.csv")
    assert len(new) == len(old) == 300
    for key in ["case", "dx_mm", "dy_mm", "nx", "ny", "nz"]:
        np.testing.assert_array_equal(col(old, key), col(new, key))
    for rows in [old, new]:
        distance = np.hypot(col(rows, "depth_mm") - 70, col(rows, "lateral_mm"))
        np.testing.assert_array_equal(distance < 5, col(rows, "success"))
    metric = []
    groups = []
    bins = []
    for label, rows in [("200k", old), ("500k", new)]:
        metric.append(
            dict(
                model=label, **stages(rows), p95_force=np.percentile(col(rows, "peak_force_N"), 95)
            )
        )
        # 每个样本只归入一组。倾角为孔轴相对竖直的夹角。
        for high_y in (False, True):
            for high_tilt in (False, True):
                subset = [
                    r
                    for r in rows
                    if (abs(float(r["dy_mm"])) >= 10) == high_y
                    and (np.arccos(float(r["nz"])) >= 0.1) == high_tilt
                ]
                groups.append(
                    dict(
                        model=label,
                        y_ge_10=int(high_y),
                        tilt_ge_01=int(high_tilt),
                        **stages(subset),
                    )
                )
        traces = read(OUT / f"trace_{label}.csv")
        assert len(traces) == len(rows)
        for a, b in zip(rows, traces):
            assert (a["case"], a["reason"]) == (b["case"], b["reason"])
        positions = [float(r["min_radius_mm"]) for r in traces if r["reason"] == "search_timeout"]
        for lo, hi in [(0, 1), (1, 5), (5, 12.9), (12.9, np.inf)]:
            bins.append(
                dict(model=label, min_mm=lo, max_mm=hi, count=sum(lo <= z < hi for z in positions))
            )
    write_rows(OUT / "test_stages.csv", metric)
    write_rows(OUT / "groups.csv", groups)
    write_rows(OUT / "search_misses.csv", bins)
    write_rows(
        OUT / "paired.csv",
        [
            dict(
                case=a["case"],
                before=a["reason"],
                after=b["reason"],
                depth_before=a["depth_mm"],
                depth_after=b["depth_mm"],
                dx_mm=a["dx_mm"],
                dy_mm=a["dy_mm"],
                tilt_rad=np.arccos(float(a["nz"])),
            )
            for a, b in zip(old, new)
        ],
    )
    for field in ["insert_s", "success"]:
        x, y = col(old, field) > 0, col(new, field) > 0
        plus, minus = int(sum(y & ~x)), int(sum(x & ~y))
        print(
            field,
            "both",
            sum(x & y),
            "gain",
            plus,
            "loss",
            minus,
            "neither",
            sum(~x & ~y),
            "exact paired p",
            binomtest(plus, plus + minus).pvalue if plus + minus else 1,
        )
    common = (col(old, "insert_s") > 0) & (col(new, "insert_s") > 0)
    print(
        "common insertion cases",
        common.sum(),
        "success before/after",
        *(int(col(rows, "success")[common].sum()) for rows in [old, new]),
    )
    return metric


def curves(train, course, metric):
    validation = read(OUT / "validation_stages.csv")
    assert np.array_equal(col(validation, "step"), np.arange(0, 500001, 20000))
    x = col(train, "step") / 10000
    xv = col(validation, "step") / 10000
    plt.rcParams.update(
        {"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False}
    )
    navy, teal, amber, gray = "#254a73", "#007b70", "#c8632c", "#657588"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))

    def line(ax, x, y, color, label):
        ax.plot(x, y, color=color, lw=2, label=label, marker="o" if len(x) < 30 else None, ms=4)

    n = col(train, "episodes")
    smooth = lambda a: np.convolve(a, np.ones(10), "full")[: len(a)]
    line(
        axes[0, 0], x, smooth(col(train, "success") * n) / smooth(n), teal, "训练 · 最近 10 次更新"
    )
    line(axes[0, 0], xv, col(validation, "overall"), navy, "固定验证 · 50 例")
    line(axes[0, 1], xv, col(validation, "search_pass"), amber, "搜孔 → 转正")
    line(axes[0, 1], xv, col(validation, "insert_pass"), navy, "进入插入 → 成功")
    for ax, title in zip(axes[0], ["最终成功率", "各阶段条件通过率 · 固定验证"]):
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.legend(loc="upper center", ncol=2, fontsize=9)
    for ax, key, k, goal, title in zip(
        axes[1],
        ["sigma_p", "sigma_r"],
        [1000, 1],
        [15, 0.1],
        ["位置标准差（mm）", "姿态标准差（rad）"],
    ):
        for i in range(12):
            select = col(course, "env") == i
            ax.step(x, col(course, key)[select] * k, where="post", color=teal, alpha=0.21, lw=0.9)
        line(ax, x, col(train, key) * k, navy, "12 环境均值")
        ax.axhline(goal, color=amber, ls="--", lw=1.4)
        ax.set_ylim(0, goal * 1.2)
        ax.set_title(title, loc="left")
        ax.text(49, goal * 1.03, "固定评估", ha="right", color=amber, fontsize=9)
    for ax in axes.flat:
        ax.axvline(20, ls=":", color=gray, lw=1.6)
        ax.set_xlim(0, 50)
        ax.set_xlabel("有效策略步（万）")
    save(
        fig,
        "HRRL 续训  /  Both 混合不确定性",
        "竖虚线标出 20 万步续训起点。下排细线为各环境的课程难度，深色线为均值。",
        OUT / "learning.png",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    for ax, keys, labels, title in [
        (
            axes[0],
            ["touch", "search", "insert", "success"],
            ["进入接触", "进入搜孔", "进入插入", "成功"],
            "到达各阶段的案例数",
        ),
        (
            axes[1],
            ["search_pass", "insert_pass", "overall"],
            ["搜孔通过率", "插入通过率", "最终成功率"],
            "条件通过率与最终成功率",
        ),
    ]:
        pos = np.arange(len(keys))
        for i, (row, color) in enumerate(zip(metric, [navy, teal])):
            values = [row[key] for key in keys]
            bars = ax.bar(
                pos + (i - 0.5) * 0.35, values, 0.33, color=color, label=["20 万步", "50 万步"][i]
            )
            ax.bar_label(
                bars,
                [f"{v:.1%}" if ax == axes[1] else str(v) for v in values],
                padding=4,
                fontsize=9,
            )
        ax.set_title(title, loc="left")
        ax.set_xticks(pos, labels)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.24, 0.55))
        ax.legend(loc="upper right", ncol=2, fontsize=9)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, 0))
    save(
        fig,
        "固定难度测试  /  相同 300 个孔位",
        "搜孔通过率与插入通过率以实际进入对应阶段的次数为分母。最终成功率以全部 300 例为分母。",
        OUT / "stages.png",
    )


if __name__ == "__main__":
    train, course = training()
    metric = paired()
    curves(train, course, metric)
