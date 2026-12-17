"""全项目从同一份 YAML 读取默认值。配置的路径与启动目录无关。"""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
DT = CONFIG["scene"]["timestep"]
TASK = CONFIG["task"]
SUBSTEPS = TASK["steps_per_tick"]
PERIOD = DT * SUBSTEPS
PPO = CONFIG["ppo"]
TRAIN = CONFIG["training"]
EVAL = CONFIG["evaluation"]
