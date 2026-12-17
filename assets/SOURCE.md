# RML63II-6FB 资产

七个 STL、原始 URDF 和 LICENSE 来自 [RealManRobot/rm_models](https://github.com/RealManRobot/rm_models/tree/776c1a7dd668ba67bfb03636015c59c8ef6e1b43/RML63/urdf/RML63II/RML63II-6FB)，版权归 realman-robotics，Apache 2.0。经本机 realman_rl_simtoreal 仓库的 assets/robots/rml63 获取。复制时上游清单 10 项均通过 SHA-256 核验。

reference 下的原始文件及原项目转换出的 URDF、位置伺服 MJCF 仅作参数存档，保留原文和原路径。运行时加载本目录的 robot.xml 和 insertion.xml。质量和惯量取自 CAD，关节运动学使用控制器 MDH，d1 = 172 mm，d6 = 132.2 mm。

在项目根运行 python -m tools.build_scene 可从本地参考 MJCF 重建 robot.xml 和 hole.xml。变更包括直驱 motor、1 ms 积分、等效转子惯量、轴及连接件、力/力矩传感器、64 块凸扇区、轴碰撞近似和显示颜色。模型中不包含真实夹爪和相机。资产校验命令为 (cd assets && sha256sum -c SHA256SUMS)。
