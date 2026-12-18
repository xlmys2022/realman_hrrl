# RealMan 机械臂轴孔插入

本项目在 MuJoCo 中模拟 RML63II-6FB 机械臂的无视觉轴孔插入，随附 `v1_1p5_45_60` 实验的三个最终模型、训练曲线数据和四种方法的评估结果。可直接评估或回放，无需先训练。

| 方法 | 控制方式 |
| --- | --- |
| Baseline | 自适应阻抗控制与状态机，无需训练 |
| RPL | 在关节力矩输出端加入残差 |
| RFL | 在控制器内部的关节角反馈中加入残差 |
| HRRL | 同时使用力矩和关节角残差 |

机械臂网格与惯性参数源自 [RealManRobot/rm_models 的 RML63II-6FB 模型](https://github.com/RealManRobot/rm_models/tree/776c1a7dd668ba67bfb03636015c59c8ef6e1b43/RML63/urdf/RML63II/RML63II-6FB)。项目将模型转换为 MJCF，使用力矩驱动，并加入工具、腕部力传感器和轴孔场景。原始资产的版权归 realman-robotics 所有，许可见 [assets/LICENSE](assets/LICENSE)。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `assets/` | 仿真场景、机械臂网格和许可证 |
| `models/` | RPL、RFL、HRRL 各训练 100 万有效策略步后的权重 |
| `results/` | `*_train.csv` 训练曲线、各方法逐回合结果和 `summary.csv` 汇总 |
| `controller.py`、`controller.cpp` | 40 Hz 状态机与残差控制、1 kHz 阻抗内环 |
| `env.py`、`policy.py` | 仿真环境、课程学习、LSTM Actor-Critic 和 PPO |
| `train.py`、`evaluate.py`、`visualize.py` | 训练、评估、绘图与回放入口 |
| `config.yaml`、`requirements.txt` | 实验参数和 Python 依赖 |

## 依赖安装

使用 Linux x86_64、Python 3.11 和支持 C++17 的 g++。在项目根目录执行以下命令。系统依赖以 Ubuntu 为例。

```bash
sudo apt install g++ libgl1 libglfw3 libegl1 libegl-mesa0
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

每个进程首次创建仿真环境时，程序使用当前 Python 环境中 MuJoCo 自带的头文件和动态库，在临时目录编译 C++ 内环。CPU 可运行全部流程，使用 CUDA 训练需安装匹配的 NVIDIA 驱动。交互回放需要图形桌面，离屏视频导出需要 EGL。

## 训练

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python train.py --mode rpl
python train.py --mode rfl
python train.py --mode hrrl
```

每种方法使用 12 个并行环境，从零训练 100 万有效策略步。课程从位置标准差 7 mm、姿态标准差 0.05 rad 开始。每个环境每 20 回合独立调整一次，成功率低于 45% 时降低难度，高于 60% 时提高难度，步长为 1 mm 和 0.01 rad。每 2 万步验证 50 回合，验证集种子为 70001。

默认优先使用 CUDA，无可用 GPU 时使用 CPU。新模型和训练曲线分别写入 `output/models/` 和 `output/results/`。短程试运行可单独指定目录。

```bash
python train.py --mode hrrl --device cpu --steps 2048 --out output/short
```

## 评估

训练验证、最终评估和回放共用同一难度。孔中心 X、Y 的单轴标准差为 9 mm，横滚和俯仰的单轴标准差为 0.07 rad。最终评估使用种子 90001 和 8 个并行环境，四种方法共享 1800 个孔位姿。轴尖与孔底中心的三维距离小于 5 mm 即成功。

```bash
# 用随附模型评估，结果写入 output/results/
python evaluate.py

# 仅运行少量案例
python evaluate.py --episodes 16 --out output/short/results

# 三种方法都重新训练后，评估新模型
python evaluate.py --models output/models --out output/retrained
```

训练和评估默认保留 `models/`、`results/` 中的正式实验文件。重复运行会更新同一输出目录中的同名文件，可用 `--out` 分开保存。

## 可视化

```bash
# 从随附数据生成训练成功率、课程难度、PPO 指标和评估对比图
python visualize.py --plot

# 从新结果绘图
python visualize.py --plot --results output/results --output output/new_plots

# 交互回放，方法可选 baseline、rpl、rfl、hrrl
python visualize.py --mode hrrl --case 0

# 无桌面环境下导出双视角 MP4
MUJOCO_GL=egl python visualize.py --mode hrrl --case 0 --output output/demo.mp4
```

图表默认写入 `output/plots/`。回放编号为 0 至 1799，可加 `--models output/models` 使用新模型。回放按编号重建孔位姿并单独推理，浮点舍入可能使接触轨迹与批量评估略有差异。
