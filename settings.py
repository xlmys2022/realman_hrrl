"""全项目从同一份 YAML 读取默认值。配置的路径与启动目录无关。"""

import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
# 每次运行单独选择配置。相对路径从项目根目录解析，未设置时保持原实验参数。
CONFIG_PATH = ROOT / os.environ.get("HRRL_CONFIG", "config.yaml")
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
DT = CONFIG["scene"]["timestep"]
TASK = CONFIG["task"]
SUBSTEPS = TASK["steps_per_tick"]
PERIOD = DT * SUBSTEPS
PPO = CONFIG["ppo"]
TRAIN = CONFIG["training"]
EVAL = CONFIG["evaluation"]
