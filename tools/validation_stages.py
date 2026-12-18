"""用固定的 50 个孔位复核每个验证时刻，记录各阶段通过率。"""

import argparse
from pathlib import Path
import numpy as np
import torch
from evaluate import evaluate, load_policy, write_rows
from plot import read, col
from settings import TRAIN

OLD = Path("runs/hrrl/both/seed_0001")
NEW = OLD.with_name("seed_0001_500k")
OUT = Path("results/hrrl_500k")


def stages(rows):
    # 统计实际发生的状态转换。进入对齐只表示状态机认定搜孔完成。
    reasons = [r["reason"] for r in rows]
    n = len(rows)
    touch = n - reasons.count("approach_timeout")
    search = int(sum(col(rows, "search_s") > 0))
    insert = int(sum(col(rows, "insert_s") > 0))
    align = insert + reasons.count("alignment_timeout")
    done = int(sum(col(rows, "success")))
    assert set(reasons) <= {
        "approach_timeout",
        "no_contact",
        "search_timeout",
        "alignment_timeout",
        "insert_timeout",
        "success",
    }
    assert search - align == reasons.count("search_timeout")
    assert insert - done == reasons.count("insert_timeout")
    return dict(
        episodes=n,
        touch=touch,
        search=search,
        align=align,
        insert=insert,
        success=done,
        approach_pass=touch / n,
        touch_pass=search / touch,
        search_pass=align / search,
        align_pass=insert / align if align else 0,
        insert_pass=done / insert if insert else 0,
        overall=done / n,
    )


def checkpoints(stop):
    torch.set_num_threads(1)
    series = []
    folder = OUT / "validation"
    for root in (OLD, NEW):
        for item in read(root / "evaluation.csv"):
            step = int(item["step"])
            if step > stop or (root == NEW and step == 200000):
                continue
            path = folder / f"{step:06d}.csv"
            if not path.is_file():
                net, mode, scenario = load_policy(root / f"checkpoints/step_{step:08d}.pt")
                rows = evaluate(
                    net.to("cuda"),
                    mode,
                    scenario,
                    TRAIN["eval_episodes"],
                    seed=TRAIN["validation_seed"],
                    n=TRAIN["envs"],
                )
                assert len(rows) == int(item["episodes"])
                write_rows(path, rows)
            rows = read(path)
            result = stages(rows)
            for k in ["case", "dx_mm", "dy_mm", "nx", "ny", "nz"]:
                if step > 0:
                    np.testing.assert_array_equal(col(rows, k), col(base, k))
            if step == 0:
                base = rows
            print(
                step,
                result["search"],
                result["align"],
                result["insert"],
                result["success"],
                flush=True,
            )
            assert result["overall"] == float(item["success"]), ("固定验证重放与训练记录不符", step)
            series.append(dict(step=step, **result))
    write_rows(OUT / "validation_stages.csv", series)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stop", type=int, default=500000)
    checkpoints(p.parse_args().stop)
