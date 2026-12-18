"""绘制课程报告图表，交互回放或导出双视角视频。"""

import argparse
import copy
import time
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from controller import DIMS, PERIOD, ROOT
from env import EVAL, Insertion, evaluation_poses
from evaluate import load_policy

COLORS = {"baseline": "#627687", "rpl": "#2366b1", "rfl": "#c4631b", "hrrl": "#00816e"}


def plot(results, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e4eaed",
            "axes.titleweight": "bold",
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 160,
        }
    )
    curves = {m: results / f"{m}_train.csv" for m in DIMS if (results / f"{m}_train.csv").exists()}
    if curves:
        learning, ax = plt.subplots(figsize=(9, 4))
        course, grid = plt.subplots(
            2, len(curves), figsize=(4.5 * len(curves), 6), sharex=True, sharey="row", squeeze=False
        )
        ppo, losses = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for i, (mode, path) in enumerate(curves.items()):
            tr = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
            x, color = tr["step"] / 1000, COLORS[mode]
            marker = "o" if len(x) == 1 else None
            # 最近十次更新按完整回合数加权。
            count = tr["episodes"]
            wins = np.convolve(tr["success"] * count, np.ones(10))[: len(x)]
            total = np.convolve(count, np.ones(10))[: len(x)]
            ax.plot(x, wins / np.maximum(1, total), color=color, marker=marker, label=mode.upper())
            for j, (key, title, scale) in enumerate(
                [("sigma_p", "Position SD (mm)", 1000), ("sigma_r", "Tilt SD (rad)", 1)]
            ):
                panel = grid[j, i]
                for name in tr.dtype.names:
                    if name.startswith(key + "_"):
                        panel.step(x, tr[name] * scale, where="post", color=color, alpha=0.22, lw=0.9)
                panel.plot(x, tr[key] * scale, color=color, marker=marker, lw=2.2)
                panel.set_title(f"{mode.upper()}   /   {title}", loc="left")
                panel.set_ylim(bottom=0)
            for panel, (key, title) in zip(
                losses.flat,
                [
                    ("policy_loss", "Policy loss"),
                    ("value_loss", "Value MSE"),
                    ("entropy", "Gaussian entropy"),
                    ("approx_kl", "Approximate KL"),
                    ("clip_fraction", "Clip fraction"),
                    ("std", "Mean Gaussian SD"),
                ],
            ):
                panel.plot(x, tr[key], color=color, marker=marker, lw=1.2, label=mode.upper())
                panel.set_title(title, loc="left")

        ax.set_title("Training success over the last 10 updates", loc="left")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=len(curves))
        losses[0, 0].legend()
        course.suptitle("Adaptive curriculum by environment and mean", weight="bold")
        for fig, name in [(learning, "learning"), (course, "curriculum"), (ppo, "ppo")]:
            fig.supxlabel("Effective policy steps (thousands)")
            fig.savefig(out / f"{name}.png")
            plt.close(fig)

    summary = results / "summary.csv"
    if summary.exists():
        data = np.genfromtxt(summary, names=True, delimiter=",", dtype=None, encoding="utf8")
        labels = [m.upper() for m in data["mode"]]
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
        rates = data["rate"]
        errors = np.maximum(0, [rates - data["lo"], data["hi"] - rates])
        a.bar(labels, rates, color=[COLORS[m] for m in data["mode"]], yerr=errors, capsize=5)
        for i, row in enumerate(data):
            a.text(i, row["hi"] + 0.012, f'{row["rate"]:.1%}', ha="center", weight="bold")
        a.set_ylim(0, max(data["hi"]) * 1.15 + 0.03)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.set_title("Success rate with 95% Wilson interval", loc="left")
        left = np.zeros(len(data))
        for key, label, color in [
            ("success", "Success", "#00816e"),
            ("search_timeout", "Search timeout", "#657f9e"),
            ("insert_timeout", "Insertion timeout", "#d98733"),
            ("other_failure", "Other", "#b14b5f"),
        ]:
            bars = b.barh(labels, data[key], left=left, color=color, label=label, height=0.6)
            b.bar_label(
                bars,
                labels=[str(int(n)) if n >= data["episodes"][0] * 0.05 else "" for n in data[key]],
                label_type="center",
                color="white",
            )
            left += data[key]
        b.invert_yaxis()
        b.set_title(f'Outcomes for {data["episodes"][0]} matched poses', loc="left")
        b.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))
        fig.savefig(out / "comparison.png")
        plt.close(fig)
    elif not curves:
        raise FileNotFoundError(f"{results} 中没有训练曲线或评估汇总")


@torch.no_grad()
def simulate(env, net):
    if net is not None:
        h, c = net.zeros(1)
    while not env.reason:
        action = None
        if net is not None and env.active:
            action = net.predict([env], [0], h, c)[0]
        stage = env.fsm.name
        env.tick(action)
        yield env.reason or stage


def video(env, net, case, output):
    import imageio_ffmpeg as ff
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import get_data_path

    # 剖视图仅调整渲染副本的可见性，物理模型保持不变。
    model = copy.copy(env.r.m)
    model.camera("overview").fovy[0] = 29
    model.geom_size[model.geom_type == mj.mjtGeom.mjGEOM_PLANE, :2] = 10
    sectors = np.flatnonzero(model.geom_bodyid == model.body("hole").id)
    angles = 2 * np.pi * np.arange(len(sectors)) / len(sectors)
    front = sectors[np.cos(angles + 1.17) > -0.06]
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 21)
    small = font.font_variant(size=15)
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = ff.write_frames(str(output), (1280, 720), fps=0.5 / PERIOD, codec="libx264", quality=8)
    traces = [[], []]
    with mj.Renderer(model, 336, 592) as renderer, closing(stream):
        stream.send(None)
        for stage in simulate(env, net):
            im = Image.new("RGB", (1280, 720), "#f4f7f9")
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 0, 1280, 72), fill="#102638")
            draw.text(
                (36, 22),
                f"RML63II    /    {env.r.mode.upper()}    /    CASE {case:04d}",
                font=font,
                fill="white",
            )
            draw.text(
                (1244, 22),
                f"{stage.upper()}     {env.r.data.time:.3f} s     0.5x",
                anchor="ra",
                font=font,
                fill="white",
            )
            for x, camera in [(36, "overview"), (652, "detail")]:
                model.geom_rgba[front, 3] = 0.0 if camera == "detail" else 1.0
                renderer.update_scene(env.r.data, camera=camera, scene_option=opt)
                # 夹具支座仅在渲染场景中显示。
                scene = renderer.scene
                for side in (-1, 1):
                    center = env.hole + env.rotation @ [0.061 * side, 0, -0.15]
                    mj.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mj.mjtGeom.mjGEOM_BOX,
                        np.array([0.018, 0.038, 0.08]),
                        center,
                        env.rotation.ravel(),
                        np.array([0.23, 0.31, 0.39, 1], dtype=np.float32),
                    )
                    scene.ngeom += 1
                im.paste(Image.fromarray(renderer.render()), (x, 94))
            depth = -1000 * (env.p - env.hole) @ env.rotation[:, 2]
            for x, points, title, value, lo, hi, color in [
                (36, traces[0], "Tool force Z (N)", env.r.force[2], -30, 10, "#b55212"),
                (652, traces[1], "Insertion depth (mm)", depth, -40, 80, "#00766a"),
            ]:
                draw.text((x, 460), title, font=font, fill="#102638")
                draw.text((x + 592, 460), f"{value:.2f}", anchor="ra", font=font, fill=color)

                def y(v):
                    return 655 - int(140 * np.clip((v - lo) / (hi - lo), 0, 1))

                for tick in (lo, 0, hi):
                    draw.text((x + 34, y(tick)), str(tick), font=small, fill="#52677a", anchor="rm")
                    draw.line((x + 42, y(tick), x + 592, y(tick)), fill="#b7c8d3")
                for second in range(7):
                    draw.text(
                        (x + 42 + second * 82, 680), f"{second} s", font=small, fill="#52677a", anchor="mm"
                    )
                points.append((x + 42 + int(82 * env.r.data.time), y(value)))
                if len(points) > 1:
                    draw.line(points, fill=color, width=3)
            stream.send(np.asarray(im))
        for _ in range(18):
            stream.send(np.asarray(im))


def replay(args):
    torch.set_num_threads(1)
    net = load_policy(args.mode, args.models)
    env = Insertion(args.mode)
    env.reset(evaluation_poses(args.case + 1)[-1])
    if args.output:
        video(env, net, args.case, args.output)
    else:
        from mujoco import viewer

        with viewer.launch_passive(env.r.m, env.r.data) as window:
            window.cam.lookat[:] = [0.32, 0, 0.32]
            window.cam.distance = 1.35
            window.cam.azimuth = 125
            start = time.monotonic()
            for _ in simulate(env, net):
                if not window.is_running():
                    return
                window.sync()
                time.sleep(max(0, start + env.r.data.time - time.monotonic()))
    print(args.mode, args.case, env.reason, f"{env.r.data.time:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="从 CSV 生成统计图")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--mode", choices=DIMS, default="hrrl")
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--output", type=Path, help="视频文件，或配合 --plot 指定图片目录")
    args = parser.parse_args()
    if args.plot:
        plot(args.results, args.output or ROOT / "output/plots")
    elif 0 <= args.case < EVAL["episodes"]:
        replay(args)
    else:
        parser.error(f'案例编号应在 0 到 {EVAL["episodes"]-1} 之间')
