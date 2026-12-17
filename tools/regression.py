"""从已训练的模型重新推理，严格核对归档的 CSV 和每一个实际动作。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
import torch
from controllers.residual import DIMS
from evaluate import evaluate, load_policy, write_rows
from settings import EVAL


def check_evaluation(folder):
    torch.set_num_threads(1)
    for mode in DIMS:
        policy = None
        if mode != "baseline":
            path = Path("runs") / mode / "both/seed_0001/checkpoints"
            for file in sorted(path.glob("*.pt")):
                net, name, scenario = load_policy(file)
                assert name == mode and scenario == "both"
                if file.name == "final.pt":
                    policy = net
            assert policy is not None
            print(mode, "checkpoints loaded", len(list(path.glob("*.pt"))))
        actions = {}
        rows = evaluate(policy, mode, "both", EVAL["episodes"], record=actions)
        reference = Path("results") / f"{mode}_both.csv"
        new = folder / reference.name
        write_rows(new, rows)
        assert new.read_bytes() == reference.read_bytes(), f"{mode} CSV changed"
        if actions:
            with np.load(reference.with_suffix(".npz")) as expected:
                assert set(actions) == set(expected.files)
                for case, values in actions.items():
                    np.testing.assert_array_equal(values, expected[case])
        print(
            mode,
            "identical CSV rows",
            len(rows),
            "identical actions",
            sum(map(len, actions.values())),
        )


def check_resume(folder):
    # 续训仅写入临时目录。与重构前已有的相同 CPU 续训片段对照。
    checkpoint = "runs/hrrl/both/seed_0001/checkpoints/step_00020000.pt"
    out = folder / "resume"
    subprocess.run(
        [
            sys.executable,
            "train.py",
            "--resume",
            checkpoint,
            "--steps",
            "20128",
            "--device",
            "cpu",
            "--out",
            str(out),
        ],
        check=True,
    )
    relative = "checkpoints/final.pt"
    resumed = torch.load(out / relative, weights_only=True, map_location="cpu")
    assert resumed["step"] == 20128
    original = Path("runs/resume_test") / relative
    if original.exists():
        old = torch.load(original, weights_only=True, map_location="cpu")
        # 采样器还含字符串、布尔值和空动作，使用 Python 比较嵌套记录。
        assert resumed["sampler"]["envs"] == old["sampler"]["envs"]
        for key in ("h", "c"):
            assert torch.equal(resumed["sampler"][key], old["sampler"][key])
        for key in ["policy", "optim", "rng"]:
            torch.testing.assert_close(resumed[key], old[key], rtol=0, atol=0)
        print("CPU resume matches archived policy, optimizer, sampler and RNG exactly.")
    print("HRRL CPU resume 20000 -> 20128 OK")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check_evaluation(Path(tmp))
        check_resume(Path(tmp))
