# realman_hrrl

在 MuJoCo 中用 RealMan RML63II-6FB 研究机器人轴孔插入。复现 [Ranjbar 等，IROS 2021](https://arxiv.org/abs/2106.04306) 第 III、IV、V-A 和 V-C 节的无视觉实验。模型、控制、学习与评估均在本地完成。无需 SDK、相机、ROS 或其他机器人项目。

[实验报告与数值](REPORT.md) · [最终评估](results/summary.csv) · [训练曲线](results/learning.png) · [课程](results/curriculum.png) · [控制轨迹](results/videos/hrrl_1_trace.png) · [演示视频](results/videos/hrrl_1.mp4)

本次使用一个训练种子，每个学习方法各完成 20 万个有效策略步。在相同的 300 个 Both 测试孔位上，Baseline、RPL、RFL、HRRL 分别成功 23、32、22、30 次。主要失败发生在搜孔阶段。[成功率与失败原因](results/comparison.png) 可与 [训练诊断](results/ppo.png) 对照阅读。

**HRRL 续训实验**　[20 万步到 50 万步的对照报告](results/hrrl_500k/REPORT.md) · [训练和课程曲线](results/hrrl_500k/learning.png) · [阶段通过率](results/hrrl_500k/stages.png) · [50 万步模型](runs/hrrl/both/seed_0001_500k/checkpoints/final.pt)

原参数续训后，HRRL 在相同 300 个 Both 案例上从 30 次成功提高到 42 次。另用同一模型在推理时将两类残差同时放大 1.5 倍，获得 55 次成功，接触力峰值的第 95 百分位也有所增加。该选项独立于正式配置。运行 `python -m tools.check_tuning --case 234` 可查看对应的归档动作回放。

![HRRL 插入回放](results/videos/hrrl_1.png)

## 快速开始

在 Linux x86-64 上使用 Python 3.11、g++（支持 C++17）和 MuJoCo 3.16.0。首次导入时自动将约百行的 1 kHz 控制代码编译为本地共享库。编译器使用当前 Python 安装的 MuJoCo 头文件和动态库。批量物理仿真不需要图形界面。视频需要 EGL 和可用 OpenGL 驱动。交互窗口需要桌面会话。

已有本项目环境时，从激活命令开始。全新机器从项目根目录执行以下命令。

```bash
conda env create -f environment.yml
conda activate realman_hrrl
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip check
python -m pytest -qs tests
python -m tools.check_resolution
```

本次运行记录了 [安装包版本](requirements.lock) 和 [CUDA 矩阵计算](results/cuda.txt)。requirements.txt 为直接依赖。需要精确锁定 Linux CUDA 运行环境时，可用新建的 Python 3.11 环境执行 `python -m pip install -r requirements.lock`。imageio-ffmpeg 0.3.0 使用旧版 pkg_resources，因此固定 setuptools 80.9.0。清除 PYTHONPATH 可以避免主机 ROS 插件混入环境。

### 播放已有模型

```bash
MODEL=runs/hrrl/both/seed_0001/checkpoints/final.pt
python visualize.py --scenario none
python visualize.py --checkpoint "$MODEL" --case 1
PYOPENGL_PLATFORM=egl MUJOCO_GL=egl python visualize.py --checkpoint "$MODEL" --case 1 \
    --actions results/hrrl_both.npz --output results/videos/replay.mp4
```

不指定模型运行 Baseline。提供模型时自动读取控制模式和不确定性场景。case 从 0 开始。视频每个 40 Hz 控制周期输出一帧，按 20 fps 播放，末尾停留 0.9 s。剖面隐藏前半孔壁，支架仅作展示，碰撞始终使用完整孔壁。CSV 的 wrench0～5 对应工具系 Fx、Fy、Fz、Mx、My、Mz。effort0～5 表示 J1～J6 执行器力矩。delta_tau 和 delta_q 为策略经过缩放的残差，base 是施加力矩限制前的阻抗输出。真实插入深度仅在诊断中使用。

批量网络推理与单样本推理的最后几位浮点数可能不同，经过接触后轨迹会有差异。要精确回看正式评估，传入该模型对应的 npz 文件，使用相同 seed 和 case。省略 --actions 会在线调用策略。

### 参数入口

[config.yaml](config.yaml) 是原始 1 倍残差的默认参数表，所有入口都通过 [settings.py](settings.py) 按项目根目录读取。命令行提供的同名参数只对本次运行生效。没有显式指定训练设备时使用 CPU。正式实验使用 CUDA 和 12 个环境，两轮测速与选择依据见 [报告](REPORT.md)。

| 配置段 | 调整内容 | 读取位置 |
|---|---|---|
| scene | 积分步长、等效惯量、工具、孔、摩擦与约束求解 | tools/build_scene.py |
| task | 控制周期比、名义目标、初态、状态机阈值和轨迹、观测尺度与成功距离 | env.py、controllers/state_machine.py |
| impedance | 各阶段刚度与阻尼、自适应增益、滤波及限幅 | controllers/impedance.py 将参数传给 controller.cpp |
| residual | J1 到 J6 两种残差的物理幅值 | controllers/residual.py |
| curriculum | 课程窗口、上下阈值、三种场景的训练和评估难度 | env.py |
| policy、ppo | 隐层、分布、初始化、GAE、损失项、优化器、序列和预热 | policy.py、ppo.py、train.py |
| training、evaluation、benchmark | 训练、验证、测试和测速的默认值 | 各命令入口 |

修改 scene 后需要运行 `python -m tools.build_scene` 再启动程序。原始 CAD、关节限位和额定力矩保留在资产中。其余参数在下一次启动时生效。默认 YAML 对应本文所有数字。可用 `sha256sum -c results/regression/settings.sha256` 核对。新训练会在运行目录保存完整 YAML、实际命令参数 config.json，并在检查点中保存配置。重构前的模型仅带 config.json 对应的训练参数，回放时使用项目默认 YAML。

### 搜孔 V4 冻结推理

[config_1p5_search_v4.yaml](config_1p5_search_v4.yaml) 在 V3 上只增加 `task.search.entry_max_force`。连续 3 个周期内，每次反馈下沉都要超过 0.8 mm，且基座系竖直腕力绝对值都要小于 2 N。任一次不满足就重新计数。原有累计下沉阈值、阻挡和孔缘判据保持不变。未设置新参数的配置沿用旧逻辑。

[对比结果](results/search_v4/summary.csv) 均使用冻结的 V1 权重。前 600 例沿用历史孔位，另取同一评估流的第 600 至 899 号孔位复核。仅在持续下沉单独触发转正时统计误触发，判定依据是离线回放时轴尖中心尚未越过孔口平面，详见[切换记录](results/search_v4/transitions.csv)。控制器不读取真实孔位。用以下命令复核前 300 例，加载旧权重时出现配置差异提示是预期行为。

```bash
HRRL_CONFIG=config_1p5_search_v4.yaml python evaluate.py \
    --checkpoint runs/hrrl/both/seed_0001_1000k_x1p5/checkpoints/final.pt \
    --scenario both --episodes 300 --seed 90001 --out results/search_v4/recheck.csv
```

### 搜孔 V3 冻结推理

[config_1p5_search_v3.yaml](config_1p5_search_v3.yaml) 在原版 1.5 倍配置上只保留 V2 的持续下沉判据。横向力矩反馈位移限幅为 ±23 mm，1.04 s 后回扫并开始 10 mm 正弦横摆。两套旧权重均可直接评估，出现训练配置与当前配置不同的提示是预期行为。

[冻结对比](results/search_v3/summary.csv) 中 policy 表示训练权重来源，controller 表示推理时的控制器。v1 为原版 1.5 倍模型，v2 为搜孔 V2 模型。结果文件名的前缀表示权重来源，both 和 holdout 分别对应评估流 90001 的前、后 300 例。以下示例使用原版权重复核前 300 例。

```bash
HRRL_CONFIG=config_1p5_search_v3.yaml python evaluate.py \
    --checkpoint runs/hrrl/both/seed_0001_1000k_x1p5/checkpoints/final.pt \
    --scenario both --episodes 300 --seed 90001 --out results/search_v3/recheck.csv
```

### 搜孔改进版 HRRL（1.5 倍残差）

[config_1p5_search_v2.yaml](config_1p5_search_v2.yaml) 仅改动 `task.search`。前进 0.90 s 后叠加 12 mm 横向正弦摆动，回扫时相位连续。腕力矩引起的横向累计偏移限于 ±8 mm，以便扫过中心线。原阻挡和孔缘判据保留。若相对首次接触的下沉超过 1.5 mm，且连续 3 个周期每次下沉超过 0.8 mm，也转入对准。这里只用控制器已有的反馈位移。旧配置仍使用原来的搜索和转正逻辑。

从项目根目录、已激活的 realman_hrrl 环境运行。新实验使用独立目录，评估直接读取训练保存的配置快照。

```bash
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=runs/hrrl/both/seed_0001_1000k_x1p5_search_v2
HRRL_CONFIG=config_1p5_search_v2.yaml python -u train.py \
    --mode hrrl --scenario both --seed 1 --steps 1000000 \
    --envs 12 --device cuda --out "$RUN"

HRRL_CONFIG="$RUN/config.yaml" python evaluate.py \
    --checkpoint "$RUN/checkpoints/final.pt" --scenario both \
    --episodes 300 --seed 90001 --out results/search_v2/hrrl_both.csv
```

### 从零训练 1.5 倍残差的 HRRL

[config_1p5.yaml](config_1p5.yaml) 只将六个关节的力矩残差和角度反馈残差范围各放大至原值的 1.5 倍。训练和验证均按此范围执行。命令中的 HRRL_CONFIG 只对本次进程生效，原实验可继续使用默认配置。以下命令在 realman_hrrl 环境、项目根目录下运行。

```bash
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HRRL_CONFIG=config_1p5.yaml python -u train.py \
    --mode hrrl --scenario both --seed 1 --steps 1000000 \
    --envs 12 --device cuda --out runs/hrrl/both/seed_0001_1000k_x1p5
```

评估或回放新模型时指定同一配置，避免重复放大残差。续训也可将 HRRL_CONFIG 指向本次运行保存的 config.yaml 快照。

```bash
HRRL_CONFIG=config_1p5.yaml python evaluate.py \
    --checkpoint runs/hrrl/both/seed_0001_1000k_x1p5/checkpoints/final.pt \
    --episodes 300 --seed 90001 --out results/hrrl_1000k_x1p5/hrrl_both.csv
```

### 从头训练

```bash
# 有 CUDA 时比较两种设备。无 GPU 时指定 --devices cpu。
python benchmark.py --devices cpu cuda --parallel 4 8 12 --steps 2048

# 保存到独立目录，不覆盖随项目提供的正式结果。
for mode in hrrl rpl rfl; do
    python train.py --mode "$mode" --scenario both --steps 200000 --seed 1 \
        --envs 12 --device cuda --out "repro/$mode/both/seed_0001"
done
tensorboard --logdir repro
```

使用 CPU 时将 --device cuda 改为 --device cpu。可选 position、orientation、both，none 仅用来诊断控制器。每次训练固定一个场景，模型的动作维数由模式确定。测速与训练使用相同的 Adam 构造函数，测速按每组 3 批执行，比较时去掉首批。

```bash
# 断点续训。--steps 为累计目标，模式、种子、并行度与验证间隔从检查点恢复。
python train.py --resume runs/hrrl/both/seed_0001/checkpoints/step_00100000.pt \
    --steps 200000 --device cuda --out repro/resumed
```

每 20,000 步保存完整检查点。final.pt 为最后一步，best.pt 为这段训练中验证成功率严格创新高的检查点（含起点）。正式测试使用 final.pt。续训使用新目录且只记录续训段的日志，若未超越原最佳值，最佳文件仍在原目录。模型、优化器、随机状态、课程窗口、LSTM 隐状态和未结束回合的动作历史均写入文件。恢复时从相同初态重放当前回合，避免直接序列化 MuJoCo 内存。切换设备或数学库时不能保证逐位一致。

### 独立评估与重新绘图

```bash
python evaluate.py --scenario both --episodes 300 --out repro/results/baseline_both.csv
for mode in hrrl rpl rfl; do
    python evaluate.py --checkpoint "repro/$mode/both/seed_0001/checkpoints/final.pt" \
        --episodes 300 --out "repro/results/${mode}_both.csv"
done
python plot.py --runs repro --results repro/results
# 使用已有结果
python plot.py
python -m tools.audit_results
python -m tools.check_insertions
# 以下两项针对随项目提供的原始归档。先核对文件，再从模型重新推理并做短续训。
sha256sum --quiet -c results/regression/original.sha256
python -m tools.regression
```

训练随机种子为 1。训练内部将一条随机序列派生到各并行环境，每个环境单独调整难度。70001 和 90001 分别标识固定验证集和最终评估集的扰动序列，所有方法逐例配对。两套测试使用相同的论文难度，均不更新课程。评估时执行高斯均值的 tanh 变换，禁止随机探索。默认每次评估同时运行 8 个环境，训练内验证使用训练配置指定的并行数。

## 如何读代码

| 路径 | 主要职责 |
|---|---|
| assets/ | 6FB 原始资料、网格、robot.xml、hole.xml、insertion.xml 和 [来源](assets/SOURCE.md) |
| tools/build_scene.py | 从本地参考 MJCF 生成力矩驱动模型与凸分解圆孔 |
| config.yaml、settings.py | 集中参数表和读取入口 |
| controllers/impedance.py | FK、初始化 IK、阻抗和自适应参数、控制指令、测量缓存、动态库接口 |
| controllers/controller.cpp | 1 kHz 的逆动力学、腕力补偿、自适应阻抗更新与力矩执行 |
| controllers/state_machine.py | 40 Hz 的五个任务状态及恢复行为 |
| controllers/residual.py | Baseline、RPL、RFL、HRRL 的注入位置和幅值 |
| env.py | MuJoCo 回合、传感器观测、位姿采样、独立课程、终止和奖励 |
| policy.py、ppo.py | 共享 LSTM、序列采样、GAE、PPO 和续训状态 |
| train.py、evaluate.py | 训练、验证、检查点和独立配对测试 |
| benchmark.py、visualize.py、plot.py | 吞吐量、实时回放、MP4、控制曲线和结果统计 |
| tests/、tools/check_resolution.py | 运动学与动力学、力觉、间隙、控制、信息隔离、PPO 和分辨率验证 |
| runs/、results/ | 按方法保存模型和日志，集中存放独立评估、图表及视频 |

推荐从 `env.py` 的 `Insertion.tick` 入手，依次看 `inject`、`FSM.setpoint`、`advance`、`FSM.update`，再看 `ppo.py` 的 `Sampler.collect` 和 `update`。每次 tick 代表一个状态机周期。学习环境在非干预阶段自动推进，不把这些时刻填成零动作训练样本。

## 方法

### 模型与接触

机械臂为 6 个转动关节，直接电机传动比为 1。力矩上限来自模型 effort，依次为 60、60、30、30、10、10 N·m。各节质量与惯量来自 CAD。轴与连接件固定于法兰，整体负载暂设 0.12 kg，质心在法兰局部 +Z 35 mm 处。轴长 70 mm，直径 25 mm。TCP 位于轴尖中心，与法兰相距 105 mm。孔深按 70 mm 建模，直径 25.8 mm，径向间隙 0.4 mm。孔口名义位置为基座坐标 (0.45, 0, 0.22) m。

使用 64 个凸梯形棱柱拼成通孔，避免凹孔被碰撞凸包封闭。轴截面以 128 边形近似，外接圆直径保持 25 mm。两种近似的最大径向偏差分别约 0.016 和 0.004 mm。摩擦系数 0.26、solref = (0.002, 1)、solimp = (0.98, 0.999, 0.00005)。用 `python -m tools.build_scene` 重建模型。重建后重新启动 Python 进程以清空模型缓存。

### 控制通路

[主论文 III-B、IV](https://arxiv.org/pdf/2106.04306#page=3) 把已有控制器视为黑盒。本项目依据其参考文献 [Johannsmeier 等，II 节](https://arxiv.org/pdf/1805.08576#page=3) 实现自适应刚度和自适应前馈。所有模式共享同一套参数。控制误差采用实际减期望，位置以米计，姿态采用旋转矩阵对数的三维向量。

$$
e=[p-p_d,\;\log(RR_d^T)^\vee],\quad
\dot e=J\dot q-v_d,\quad \epsilon=e+0.012\dot e
$$

以 1 ms 欧拉离散化，参考文献适应律中的 1/T 与积分步长抵消。下式逐轴计算，乘法为逐分量乘法。

$$
\Delta F_{ff}=\alpha(\epsilon-\gamma_\alpha F_{ff}),\qquad
\Delta K=\beta(\epsilon e-\gamma_\beta K)
$$

$$
\tau_b=C(q,\dot q)\dot q+g(q)+J(q)^T
(W_d+W_{osc}-F_{ff}-Ke-D\dot e)
$$

速度使用反馈关节速度，无需对残差求差分。平动和转动适应率分别为 α = (0.14, 0.002)、β = (2800, 1.5)。对刚度上界、变化率和前馈量限幅。力控轴关闭弹簧和自适应前馈，保留轴向力指令和速度阻尼。未开启额外的 MuJoCo gravcomp。前三轴每毫秒力矩最大变化 2 N·m，后三轴 0.65 N·m。速度、位置和滤波力超过保护范围时结束回合。

腕部 force/torque 为工具子刚体与法兰之间的读数。按安装方向转换符号，扣除重力和重力矩，将力矩参考点平移到轴尖（减去力臂与力的叉积），再以系数 0.18 一阶滤波。未额外去除动态惯性，振动时读数包含工具的惯性响应。力矩变化率限制使用 jointactuatorfrc 反馈的上周期执行器实际力矩，它不等价于接触外力矩。

| 模式 | 策略输出 | 限幅前力矩 |
|---|---|---|
| Baseline | 无 | f(q, dq) |
| RPL | 六维 Δτ | f(q, dq) + Δτ |
| RFL | 六维 Δq | f(q + Δq, dq) |
| HRRL | 前六维 Δτ、后六维 Δq | f(q + Δq, dq) + Δτ |

这里省略了共同的任务指令与控制器内部状态。虚拟关节角在独立的机器人数据对象中参与 FK、雅可比和动力学补偿，并供状态机判断。物理关节和策略收到的本体读数保持原值。每个残差保持 25 个控制周期。绝对缩放见 config.yaml 的 residual.torque 和 residual.angle。

### 状态与信息权限

1. approach 在孔左侧 32 mm 处以 0.14 rad 倾角移向预插入位。
2. touch 以 34 mm/s 下移，基座系向上力连续两次超过 1 N 后记下首次稳定接触参考点。
3. search 以 5 N 向下施压并横扫，利用腕部偏心力矩修正侧向偏移，未触及孔缘则回扫。根据侧向反力和下沉切换。此时开放残差。
4. align 保持下压力，在接触约束下朝名义竖直方向转正。关闭残差。
5. insert 以 6 N 下压，叠加工具系两组平移和旋转正弦扰动。下降超过 12 mm 后减小振幅。此时开放残差。
6. recovery 停止残差，正常结束时先卸载回撤 0.2 s，再由仿真重置。超力或关节保护时直接复位。回撤不计成新的学习决策。

Actor 与 Critic 接收相同的 12 维输入，分别为相对首次接触的 FK 位移、xyz 欧拉角和 TCP 六维腕力。为避免 roll 在 ±π 跳变，将其相对竖直工具姿态展开。四组量分别除以 0.04 m、0.2 rad、8 N 和 0.12 N·m。无孔位姿、真实深度、课程难度、接触对、FSM 标签、历史动作或特权 Critic。孔是真实场景中的固定 mocap 刚体，训练时只在 reset 设置。真实目标只用于奖励、终止与离线评估。

### 奖励和课程

奖励为 TCP 到孔下端中心的三维距离严格小于 5 mm 时取 1，首次满足即终止，否则为 0。失败和任务超时同样取 0。无进度、距离、时间、力或动作塑形。

| 场景 | 初始标准差 (mm, rad) | 固定测试标准差 | 增减量 |
|---|---|---|---|
| position | (7, 0) | (16, 0) | (1, 0) |
| orientation | (0, 0.05) | (0, 0.15) | (0, 0.01) |
| both | (7, 0.05) | (15, 0.10) | (1, 0.01) |

表中均为单轴高斯标准差。XY、Roll、Pitch 独立采样，孔绕上端中心旋转。每个训练环境每完成 20 回合独立调整一次。成功率低于 60% 降低难度，高于 70% 提高难度，含端点的中间区域保持不变。标准差下限为零。混合场景同向调整两个分量。无视觉、示范轨迹或抓取。

### 循环 PPO

共享单层 64 单元 LSTM。Actor 和 Critic 分别有两个 64 单元 tanh 隐层。正交初始化增益 √2，Actor 输出层置零。前 50 回合强制零残差，只用价值损失更新 Critic 与共享编码器。训练策略为高斯分布，初始标准差 0.15，采样后经 tanh 映射到物理幅值。保存原始样本计算 PPO 比值，固定变换的 Jacobian 相消。熵项在变换前计算。

Adam 学习率 0.0003，ε = 1e-5。γ = 0.99，GAE λ = 0.95，clip = 0.2，价值权重 0.5，熵权重 0.0002，梯度范数上限 0.5。一次更新在所有环境合计采集最多 2,048 个有效决策，临近评估边界缩短。连续序列最长 32 步，每批 16 条序列，更新 4 轮。仅打乱序列次序，屏蔽填充位置。非干预阶段冻结循环记忆，回合结束后清零。任务截止视为终止，采样批边界使用后继价值自举。

## V1 双残差 1.5 倍的三策略对比

激活 realman_hrrl 后，在项目根目录执行 `bash tools/train_compare.sh`。HRRL、RFL、RPL 各自从零训练 100 万有效策略步，使用 Both、种子 1、12 个环境和 CUDA。每 20 回合成功至少 13 次升级，至多 8 次降级。配置保存在 `config_1p5_45_60.yaml`。训练过程的固定验证仍使用 15 mm 和 0.10 rad。

各方法模型保存在 `runs/v1_1p5_45_60/<方法>/both/seed_0001/checkpoints/`。脚本自动跳过有 final.pt 的方法。训练全部结束后，以 HRRL 最终检查点中 12 个环境的位置和姿态标准差分别求均值，固定生成 1800 个相同案例比较 Baseline 和三个 final.pt。结果、测试配置和曲线保存在 `results/v1_1p5_45_60/`。单独重做评估可执行以下命令。

```bash
HRRL_CONFIG=config_1p5_45_60.yaml python -u -m tools.compare_curriculum \
    --runs runs/v1_1p5_45_60 --out results/v1_1p5_45_60 --episodes 1800
```
