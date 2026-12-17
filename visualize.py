"""同一回合的交互回放、CSV 和带控制曲线的 MuJoCo 双视角视频。"""

import argparse
import time
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path
from env import Insertion, TABLE
from settings import EVAL, PERIOD, TRAIN
from evaluate import load_policy, write_rows, summarize

INK = "#102638"
MUTED = "#456176"
TEAL = "#047871"
ORANGE = "#bd5708"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def sample(e, stage):
    r = e.r
    row = dict(
        t=e.r.data.time,
        stage=stage,
        reason=e.reason or "running",
        depth_mm=summarize(e, 0)["depth_mm"],
    )
    # 以下是真值诊断和传感器日志，全部在调用策略之后记录。
    for label, values in [
        ("tcp", e.p),
        ("wrench", r.force),
        ("effort", r.measured),
        ("base", r.base),
        ("delta_tau", r.dtau),
        ("delta_q", r.dq),
        ("stiffness", r.actual_k),
        ("adaptive", r.ff),
    ]:
        row.update({label + str(i): float(v) for i, v in enumerate(values)})
    return row


class Replay:
    def __init__(self, e):
        # 为了剖视仅修改渲染副本的颜色和显示组，动力学、接触和策略均保持原样。
        import copy

        self.m = copy.copy(e.r.m)
        self.m.geom_size[self.m.geom_type == mj.mjtGeom.mjGEOM_PLANE, :2] = 10
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.renderer = mj.Renderer(self.m, 336, 592)
        self.sectors = np.flatnonzero(self.m.geom_bodyid == self.m.body("hole").id)
        self.regular = font(17)
        self.title = font(26, True)
        self.small = font(15)
        self.bold = font(17, True)

    def camera(self, e, detail):
        n = len(self.sectors)
        angles = 2 * np.pi * np.arange(n) / n
        self.m.geom_rgba[self.sectors, 3] = 1.0
        if detail:
            self.m.geom_rgba[self.sectors[np.cos(angles - (-1.17)) > -0.06], 3] = 0.0
        v = self.renderer
        v.update_scene(e.r.data, camera="detail" if detail else "overview", scene_option=self.opt)
        # 仅供展示的夹具支座，孔下方留空；整体与孔同步旋转。
        for side in (-1, 1):
            center = e.hole + e.rotation @ np.array([0.061 * side, 0, -0.15])
            mj.mjv_initGeom(
                v.scene.geoms[v.scene.ngeom],
                mj.mjtGeom.mjGEOM_BOX,
                np.array([0.018, 0.038, 0.08]),
                center,
                e.rotation.ravel(),
                np.array([0.23, 0.31, 0.39, 1], dtype=np.float32),
            )
            v.scene.ngeom += 1
        return Image.fromarray(v.render())

    def frame(self, e, rows, case):
        row = rows[-1]
        im = Image.new("RGB", (1280, 720), "#f4f7f9")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 1280, 72), fill=INK)
        d.text(
            (36, 18),
            f"RML63II     /     {e.mode.upper()}     /     {e.course.sigma[0]*1000:.0f} mm   {e.course.sigma[1]:.2f} rad",
            font=self.title,
            fill="white",
        )
        d.text(
            (1240, 24),
            f'CASE {case:03d}     |     {row["t"]:.3f} s     |     0.5x',
            font=self.bold,
            anchor="ra",
            fill="white",
        )
        for x, detail, text in [
            (36, False, "01    Arm and fixture"),
            (652, True, "02    Cutaway view"),
        ]:
            im.paste(self.camera(e, detail), (x, 90))
            d.rectangle((x, 90, x + 210, 124), fill=INK)
            d.text((x + 10, 97), text, font=self.regular, fill="white")
        steps = ["approach", "touch", "search", "align", "insert"]
        for i, label in enumerate(steps):
            x = 36 + 244 * i
            selected = row["stage"] == label
            color = TEAL if selected else "#dce5eb"
            if e.reason and selected:
                label = e.reason
                color = TEAL if label == "success" else ORANGE
            d.rectangle((x, 442, x + 230, 484), fill=color)
            d.text(
                (x + 115, 463),
                label.replace("_", " ").upper(),
                font=self.bold,
                fill="white" if selected else MUTED,
                anchor="mm",
            )
        for x, key, title, lo, hi, color in [
            (36, "wrench2", "Tool force Z  /  N", -24, 8, ORANGE),
            (652, "depth_mm", "Depth along hole axis  /  mm", -40, 70, TEAL),
        ]:
            d.text((x, 503), title, font=self.bold, fill=INK)
            d.text((x + 588, 500), f"{row[key]:.2f}", font=self.title, anchor="ra", fill=color)

            def y(v):
                return int(650 - 105 * np.clip((v - lo) / (hi - lo), 0, 1))

            for value in [lo, 0, hi]:
                d.line((x + 42, y(value), x + 592, y(value)), fill="#b7c8d3")
                d.text((x + 36, y(value)), str(value), font=self.small, fill=MUTED, anchor="rm")
            pts = [(int(x + 42 + 550 * r["t"] / 6.5), y(r[key])) for r in rows]
            if len(pts) > 1:
                d.line(pts, fill=color, width=3)
            xx, yy = pts[-1]
            d.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=color)
            d.text((x + 42, 664), "0 s", font=self.small, fill=MUTED)
            d.text((x + 592, 664), "6.5 s", font=self.small, anchor="ra", fill=MUTED)
        return im

    def close(self):
        self.renderer.close()


@torch.no_grad()
def replay(checkpoint, scenario, seed, case, output, live=False, actions=None):
    torch.set_num_threads(1)
    net, mode, default = (
        load_policy(checkpoint) if checkpoint else (None, "baseline", TRAIN["scenario"])
    )
    e = Insertion(mode, scenario or default, seed)
    for _ in range(case + 1):
        pose = e.course.sample(e.rng)
    e.reset(pose)
    if net:
        hidden = net.zeros(1)
    recorded = None
    if actions:
        with np.load(actions, allow_pickle=False) as archive:
            recorded = archive.get(str(case), np.empty((0, 0)))
    rows = []
    if live:
        from mujoco import viewer

        window = viewer.launch_passive(e.r.m, e.r.data)
        window.cam.lookat[:] = [0.32, 0, 0.32]
        window.cam.distance = 1.35
        window.cam.azimuth = 125
    if output:
        import imageio_ffmpeg as ff

        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        render = Replay(e)
        video = ff.write_frames(
            str(out),
            (1280, 720),
            fps=0.5 / PERIOD,
            codec="libx264",
            quality=8,
            output_params=["-movflags", "+faststart"],
        )
        video.send(None)
    try:
        while not e.reason:
            start = time.monotonic()
            action = None
            if e.active and recorded is not None:
                action = recorded[e.count]
            elif e.active and net:
                x = torch.from_numpy(e.observation())[None, None]
                mean, _, hidden = net(x, hidden)
                action = mean[0, 0].tanh().numpy()
            stage = e.fsm.name
            e.tick(action)
            rows.append(sample(e, stage))
            if output:
                im = render.frame(e, rows, case)
                video.send(np.ascontiguousarray(im))
                if len(rows) == 45 or (stage == "insert" and e.stage_ticks["insert"] == 14):
                    im.save(out.with_suffix(".png"))
                if e.reason:
                    for _ in range(18):
                        video.send(np.ascontiguousarray(im))
            if live:
                if not window.is_running():
                    break
                window.sync()
                time.sleep(max(0, PERIOD - (time.monotonic() - start)))
    finally:
        if output:
            video.close()
            render.close()
            write_rows(out.with_suffix(".csv"), rows)
        if live:
            window.close()
    if recorded is not None:
        assert e.count == len(recorded), "回放与原评估不符，请核对场景和 seed"
    print(mode, summarize(e, case))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--scenario", choices=TABLE)
    p.add_argument("--seed", type=int, default=EVAL["seed"])
    p.add_argument("--case", type=int, default=0)
    p.add_argument("--output", help="输出 MP4、关键帧和逐周期 CSV")
    p.add_argument("--actions", help="可选，使用评估导出的 npz 直接回放该次动作")
    args = p.parse_args()
    replay(
        args.checkpoint,
        args.scenario,
        args.seed,
        args.case,
        args.output,
        live=not args.output,
        actions=args.actions,
    )
