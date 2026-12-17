"""四种模式只在两个注入位置上有差别。输入为 tanh 后的动作。"""

import numpy as np
from settings import CONFIG

DIMS = {"baseline": 0, "rpl": 6, "rfl": 6, "hrrl": 12}
TORQUE_SCALE = np.array(CONFIG["residual"]["torque"])
ANGLE_SCALE = np.array(CONFIG["residual"]["angle"])


def inject(cmd, mode, action=None):
    # 每次切换都先清空，避免从搜孔把上一个动作带入转正阶段。
    cmd.dtau.fill(0)
    cmd.dq.fill(0)
    if action is None or mode == "baseline":
        return
    if len(action) != DIMS[mode]:
        raise ValueError(f"{mode} 需要 {DIMS[mode]} 维动作")
    if mode in ("rpl", "hrrl"):
        cmd.dtau[:] = TORQUE_SCALE * action[:6]  # 加在阻抗输出端
    if mode in ("rfl", "hrrl"):
        cmd.dq[:] = ANGLE_SCALE * action[-6:]  # 仅修改控制器内部的关节角
