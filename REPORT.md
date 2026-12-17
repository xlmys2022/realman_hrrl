# RealMan 轴孔插入复现实验报告

本项目在 MuJoCo 中复现了 [Ranjbar 等的无视觉接触操作方法](https://arxiv.org/pdf/2106.04306#page=6)。控制、训练、评估和回放均已运行。正式实验采用 RealMan RML63II-6FB、Both 混合不确定性、一个训练种子和每种学习方法 200,000 个有效策略步。[运行说明](README.md) 包含依赖、代码入口、公式和全部命令。

**主要结果**　相同的 300 个未知孔位上，RPL 成功 32 次，HRRL 成功 30 次，Baseline 成功 23 次，RFL 成功 22 次。本次没有复现论文中 HRRL 在混合不确定性下表现最好的排序。训练成功率上升的同时课程难度下降，固定难度验证没有持续改善。最大的瓶颈是搜孔。

![固定难度成功率和失败原因](results/comparison.png)

## 1　评估设计与结果

采用[原论文表 I](https://arxiv.org/pdf/2106.04306#page=6)的 Both 评估难度。X、Y 各自为标准差 15 mm 的独立零均值高斯分布。绕孔上端中心的 Roll、Pitch 各自标准差 0.10 rad。四个扰动独立且不截断。每个案例只重排一次孔位，四种方法使用相同的位姿序列。最终评估从随机流 90001 生成 300 个案例，以 8 个环境并行运行。训练过程的 50 个固定验证案例来自另一条随机流 70001。

各方法均使用同一版本的受力模型、基础控制器、保护限制、阶段时限和成功判定。训练策略采用最后一步的 final.pt，评估时使用确定性动作 tanh(μ)。TCP 与真实孔下端中心的欧氏距离严格小于 5 mm 时奖励为 1 并立即结束，其他情况为 0。无额外塑形。这个判据允许轴尖在深度约 65 mm 时满足任务。

| 方法与逐例数据 | 成功 | 成功率 | 95% Wilson 区间 | 相对 Baseline | 搜孔超时 | 插入超时 | 接近超时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](results/baseline_both.csv) | 23/300 | 7.67% | 5.16%–11.24% | — | 212 | 62 | 3 |
| [RPL](results/rpl_both.csv) | 32/300 | 10.67% | 7.66%–14.67% | +3.00 个百分点 | 211 | 54 | 3 |
| [RFL](results/rfl_both.csv) | 22/300 | 7.33% | 4.89%–10.85% | −0.33 个百分点 | 214 | 61 | 3 |
| [HRRL](results/hrrl_both.csv) | 30/300 | 10.00% | 7.09%–13.92% | +2.33 个百分点 | 207 | 60 | 3 |

区间只描述固定模型下测试案例的抽样波动。单一训练种子无法估计不同训练之间的变异。[汇总表](results/summary.csv) 和 [配对审计](results/audit.txt) 保留原始精度。

- RPL 保留了 Baseline 的 23 次成功，另外救回 9 例。RFL 多成功 2 例，同时丢掉 3 例。HRRL 新增 10 例，丢掉 3 例。RPL 与 HRRL 相差 2 例，当前数据不足以判定两者在重新训练后仍有相同排序。
- 四种方法各有 69.0%–71.3% 的测试回合以搜孔超时结束。初始 XY 偏移半径至少为 30 mm 的 42 例均失败。该观察与有限的扫描范围及训练分布较窄相符，单次实验无法分离各因素的因果贡献。
- 各回合滤波合力峰值的第 95 百分位依次为 28.04、26.90、26.42、32.05 N。成功回合平均耗时依次为 2.79、2.81、2.81、2.78 s，统计截至成功时刻。正式评估均无超力终止。Baseline 和 HRRL 单回合最高力矩越幅请求比例分别为 1.416% 和 1.155%，实际输出仍受限幅保护。此指标按关节和毫秒统计，未计只触发变化率限制的请求。

## 2　里程碑 A　模型、反馈与基础控制器

### 实现和边界

参考模型仅在获取资产时读取。7 个 STL、原始及转换后的 URDF、参考 MJCF 和许可文件均已放入 [assets](assets/SOURCE.md)，运行和重建无外部机器人仓库依赖。运行模型为 [robot.xml](assets/robot.xml) 与 [insertion.xml](assets/insertion.xml)。采用 CAD 质量和惯量，取消位置伺服，改为传动比 1 的关节力矩驱动。额定限幅依次为 ±60、60、30、30、10、10 N·m。原参考模型 2 ms 积分调整到 1 ms。为处理腕部微小惯量，加入 0.012、0.012、0.008、0.004、0.003、0.002 kg·m² 的等效电机惯量。工具负载暂取 0.12 kg，质心距法兰 35 mm，TCP 距法兰 105 mm。这些补充参数没有经过真机辨识。

[原论文第 III、IV 节](https://arxiv.org/pdf/2106.04306#page=3)给出已有阻抗控制器的接口和任务行为。内部控制律依据 [Johannsmeier 等第 II 节](https://arxiv.org/pdf/1805.08576#page=3)的误差驱动刚度与前馈自适应律重建。以位置、旋转对数和速度误差形成笛卡尔力，经雅可比转置映射到关节，再加上逆动力学偏置。保留各轴刚度上下界、阻尼、前馈限幅和力矩变化率限制。轴向力控时移除该轴弹簧和前馈适应。具体公式见 [README](README.md#控制通路)。

1 kHz 内环读取关节角、速度和上周期实际执行器力矩。腕部六维传感器去掉工具重力及其力矩，将力矩参考点平移到 TCP，低通系数取 0.18。补偿采用原始编码器正解，仍保留工具的动态惯性响应。每 25 个周期更新一次状态机和策略。接近、找接触、搜孔、力控转正、插入依序执行，另有卸载与复位。只在搜孔和插入时更新 LSTM 和施加残差。正常回撤 0.2 s，触发关节或超力保护时直接复位。

Actor 和 Critic 共享 12 维观测，含相对首次稳定接触的 TCP 位移、展开的 xyz 欧拉角和工具系六维力矩读数。状态机只用名义目标、运动学测量和腕力。反馈残差只影响控制器内部的关节角、正解、速度映射、动力学补偿和状态机判断。真实孔位姿仅用于摆放工件、判定成功、离线诊断和可视化。没有向网络传入目标偏移、深度、接触对、课程、状态标签或特权价值输入。

### 正式学习前的验证与调参

| 检验 | 实测结果 |
|---|---|
| 32 组关节配置下独立 MDH 与正解、数值雅可比、质心重力校验 | 最大位置误差 4.46×10⁻¹⁶ m，雅可比方向导数误差 7.64×10⁻⁷，重力矩误差 4.05×10⁻¹⁵ N·m |
| 质量矩阵、动力学平衡、逐轴施加正负力矩、重力保持和饱和限幅 | 全部通过 |
| 多姿态下 TCP 六个已知静态外载及零载 | 最大绝对误差 6.66×10⁻¹⁴，力与力矩分量分别以 N 和 N·m 计 |
| 自由空间阶跃、平面法向 5 N | 稳态位置误差 0.014 mm，姿态误差 0.000148 rad，法向均值 5.000064 N |
| 无孔偏差、各关节初始扰动标准差 0.002 rad | Baseline 100/100 成功 |
| 观测隔离、零残差一致性和课程边界 | 改变隐藏孔位且保持观测一致时首步控制不变，四模式零残差轨迹逐点一致 |

[基础物理记录](results/physics.txt) 和 [完整测试记录](results/validation.txt) 提供数值。名义测试验证控制顺序和闭环行为，不能代替混合不确定性测试。

**接触建模。** 轴长 70 mm、直径 25 mm，孔径 25.8 mm，径向间隙 0.4 mm，孔深假定为 70 mm。开发中圆柱与薄扇区接触曾产生法线跳变，名义最大穿透约 0.437 mm。改用 128 边凸轴和 64 个凸扇区，保留直径与名义间隙，摩擦系数取 0.26。以 64/96 扇区及 1/0.5 ms 积分交叉检查，控制更新仍为 1 kHz。[四组测试](results/resolution.txt) 均成功，名义最大穿透在 0.0334–0.0375 mm，峰值滤波力在 18.53–37.86 N。接触峰值对离散方式敏感。

全部 107 次成功均按归档动作逐毫秒回放。各方法最坏接触穿透分别为 [0.0605](results/baseline_contacts.csv)、[0.0667](results/rpl_contacts.csv)、[0.0590](results/rfl_contacts.csv)、[0.0657](results/hrrl_contacts.csv) mm。部分成功的最终横向误差略大于 0.4 mm，最大约 0.424 mm。软接触与多边形近似允许小量穿透，结果不代表理想刚体的零干涉装配。

**传统控制调参。** 采用左侧 32 mm、倾角 0.14 rad 起步，连续两次超过 1 N 确认接触。搜孔和转正各施加 5 N，插入时施加 6 N 及工具系正弦力和力矩。为降低漏搜，加入基于腕部横向力矩的修正和回扫。开发阶段侧向增益取 0.015、0.025、0.045 m/(N·m) 每周期时，两组开发样本分别约为 45/100、41/100、37/100 和 7/80、8/80、7/80。较大增益出现超力，取中间值。开发时也调整过阈值和插入刚度，这些是选参记录，未按单变量消融设计，未保留完整逐次开发轨迹。最终四种方法共享冻结的控制参数。

**残差幅值。** [config.yaml](config.yaml) 给出逐轴最大幅值。以初始高斯标准差 0.15 作为归一化探针，各轴正负方向单独施加 25 ms，RPL 和 RFL 最大 TCP 位移约为 0.032 和 0.253 mm，最大关节速度小于 0.076 rad/s。按这一响应选择保守幅值，作用量与间隙同量级或更小。HRRL 对应通道沿用同一范围。单步探针不能保证接触过程稳定，正式 HRRL 训练记录中有 1 次超力终止。

## 3　里程碑 B　学习、吞吐量和课程

### 方法对应关系

| 方法 | 论文与实现 | 动作 |
|---|---|---|
| Baseline | 直接执行带状态机的自适应阻抗控制器 f | 无 |
| RPL | 式 (1)，输出端叠加 Δτ | 6 维，N·m |
| RFL | 式 (3)，将反馈角替换为 q + Δq，速度和实测力矩保留 | 6 维，rad |
| HRRL | 式 (5)，先改反馈，再在控制输出叠加 Δτ | 12 维，顺序为 Δτ、Δq |

与[论文的关节空间方案](https://arxiv.org/pdf/2106.04306#page=4)一致，RPL 影响输出，RFL 影响既有闭环看到的状态，HRRL 可以同时利用两者。原机为七轴 Franka，RealMan 只有六轴，动作从 7/7/14 维转为 6/6/12 维，运动学、冗余度、关节能力与接触响应也随之改变。未开展任务空间残差、纯 RL、去课程消融、视觉、真机或迁移实验。Position 和 Orientation 提供代码和测试覆盖。本轮只对 Both 正式训练和评估。

共享 64 单元 LSTM，Actor 和 Critic 各用两个 64 单元 tanh 隐层。输出均值层零初始化，前 50 个完整回合执行零残差，只用价值损失更新。每次 PPO 最多采 2,048 个有效动作，连续 32 步截断，每批 16 条序列，4 轮更新。γ 为 0.99，GAE λ 为 0.95，PPO 裁剪为 0.2，Adam 学习率 0.0003。使用有界 tanh 映射防止无限大力矩和反馈偏差。按有效动作计算折扣，屏蔽填充，非干预时冻结记忆。除论文明确指定部分外，窗口长度、探索幅值、动作缩放、阻抗增益、滤波与 PPO 优化参数属于本项目选择。观察到三次训练的更新指标均有限，最终平均高斯标准差仍为 0.144–0.148，未见探索尺度坍缩。没有做超参数搜索，无法主张这些值最优。

### 训练前测速和重构后复核

独立 Conda 环境 realman_hrrl 使用 Python 3.11.17、MuJoCo 3.16.0、PyTorch 2.14.1+cu130。主机为 i7-12700H 与 NVIDIA GeForce RTX 3060 Laptop GPU。[CUDA 验证](results/cuda.txt) 在可见主机驱动的环境完成，512×512 全一矩阵相乘得到预期元素值 512。物理计算始终在 CPU，设备选项控制策略推理和学习。

两种设备均用 HRRL、Both、种子 1。每组测 3 批，每批 2,048 个有效动作，去除首批，表中为后两批步率的算术平均。计时含接触仿真、非学习状态、复位、推理、CPU 与设备间传输、GAE 和 PPO 更新，CUDA 在计时边界同步。网络初建、独立验证、模型写盘不计。单位为有效策略步/秒。

| 并行环境 | 训练前 CPU | 训练前 CUDA | 重构后 CPU | 重构后 CUDA |
|---:|---:|---:|---:|---:|
| 4 | 613.25 | 630.35 | 618.40 | 618.50 |
| 8 | 871.00 | 775.35 | 821.60 | 816.85 |
| 12 | 1,047.65 | **1,056.20** | **1,069.05** | 955.05 |

[训练前记录](results/benchmark.csv)中 12 环境 CUDA 最快，故三次正式训练均使用该方案。其领先同并行度 CPU 约 0.82%，小于批间波动。复核发现首轮测速的 CPU 与 CUDA 都使用 Adam 默认 ε = 1e−8，正式训练为 1e−5。已统一测速与训练的优化器构造函数，[补测](results/benchmark_matched.csv)中 12 环境 CPU 领先。两次测量都支持 12 环境，设备排名不稳定，无法将差异归因于 ε。若按最近一次测速重新运行，可用 12 环境 CPU。为保留正式训练条件，复现实验命令仍列出 CUDA。

### 训练记录与停止决定

| 模型 | 闭合回合 | 末尾未闭合回合的有效步 | 前 200 回合成功率 | 后 200 回合成功率 | 固定验证初始 → 最终 | 训练和验证计时 |
|---|---:|---:|---:|---:|---:|---:|
| [RPL](runs/rpl/both/seed_0001/checkpoints/final.pt) | 3,088 | 403 | 45.0% | 66.0% | 8/50 → 9/50 | [278.5 s](results/train_rpl.log) |
| [RFL](runs/rfl/both/seed_0001/checkpoints/final.pt) | 3,047 | 456 | 45.5% | 62.5% | 8/50 → 7/50 | [283.5 s](results/train_rfl.log) |
| [HRRL](runs/hrrl/both/seed_0001/checkpoints/final.pt) | 3,064 | 293 | 45.5% | 69.0% | 8/50 → 8/50 | [275.0 s](results/train_hrrl.log) |

各模型 100 次更新，累计 200,000 有效步，三者共 600,000 步。预热、验证、独立测试和回归短续训均单独计算。表中计时从预热结束到最后一次验证结束，合计约 14 分钟。每 20,000 步验证并存档，包含 0 步、最终和验证最佳检查点。测试采用固定的最后一步模型，避免根据测试集挑选权重。

![训练、验证与平均课程](results/learning.png)

每个环境独立累计 20 个完整回合，成功率低于 60% 降低难度，高于 70% 提高难度。Both 的初始标准差为 7 mm 与 0.05 rad，分别按 1 mm 和 0.01 rad 同向调整。末次更新时三种方法的环境平均值均约为 5.17 mm 与 0.0317 rad，明显低于固定评估的 15 mm 与 0.10 rad。训练中接触到的有效成功样本更多，但训练分布同时变容易。固定验证曲线在 12%–20% 间波动，没有持续上升。按缩减实验规模的目标，本轮止于每种方法 20 万步。未降低固定评估难度或修改奖励。

![每个并行环境的课程与平均值](results/curriculum.png)

[PPO 诊断图](results/ppo.png) 包含策略损失、价值损失、熵、近似 KL、裁剪比例和策略标准差。原始更新、回合、课程、验证和 TensorBoard 数据位于各方法的 runs 目录。

## 4　控制过程与反例

视频按半速播放，左侧为整机，右侧为孔的剖视图。剖面只影响显示。每个视频同目录都有 40 Hz 信号 CSV、关键帧和轨迹图。可同时观察状态切换、力觉、扭矩、适应项与残差。

- [名义 Baseline](results/videos/nominal.mp4) 展示无偏差时的完整五阶段控制。
- 案例 1 的 XY 偏差为 (+17.04, −9.50) mm。[Baseline](results/videos/baseline_1.mp4) 和 [RFL](results/videos/rfl_1.mp4) 插入超时。[RPL](results/videos/rpl_1.mp4) 与 [HRRL](results/videos/hrrl_1.mp4) 分别在 65.25 和 65.86 mm 深度成功。可对照 [Baseline 信号](results/videos/baseline_1_trace.png) 与 [HRRL 信号](results/videos/hrrl_1_trace.png)。
- 案例 23 展示残差也可能损害结果。[Baseline](results/videos/baseline_23.mp4) 在 65.40 mm 成功，[HRRL](results/videos/hrrl_23.mp4) 进入插入阶段后仍未对准孔口并超时。这里的深度来自事后诊断，未用于决策。

![HRRL 案例 1 的力觉和控制过程](results/videos/hrrl_1_trace.png)

## 5　目录整理与回归验证

已迁移至 `/home/mr-beaver/Documents/robot/realman_hrrl`，旧 ChatGPT 目录已移除，参考项目 realman_rl_simtoreal 保持独立。工程不含指向原项目的符号链接。

| 位置 | 职责 |
|---|---|
| assets/、tools/build_scene.py | 本地资产、由配置重建的 MJCF 和碰撞几何 |
| controllers/impedance.py、controller.cpp | 设定阻抗、运动学、传感器接口与 1 kHz 自适应计算 |
| controllers/state_machine.py、residual.py | 操作序列与四种模式统一注入 |
| env.py、policy.py、ppo.py | 单回合、奖励、课程、LSTM、序列采样及优化 |
| config.yaml、settings.py | 可调参数及加载入口 |
| train.py、evaluate.py、benchmark.py | 训练、配对测试与端到端测速 |
| visualize.py、plot.py | 交互回放、视频、控制曲线与统计图 |
| tests/、tools/ | 物理、配置、采样器和实验归档回归 |
| runs/、results/ | 检查点、训练日志、评估、动作、审计与媒体 |

已移除旧的 hrrl Python 包层级。runs/hrrl 仍是 HRRL 方法的训练数据目录。重构前后用相同配置验证了以下内容。

1. [16 项测试](results/regression/tests.txt)全部通过。包括修改内环力矩变化率后验证 C++ 确实生效、修改 LSTM 宽度与学习率、临时重建场景并逐属性比较数值。[分辨率复核](results/regression/resolution.txt)与初始记录逐字节相同。
2. [加载及回归](results/regression/evaluation.txt)覆盖三种方法共 39 个正式权重文件。重新在线推理四组各 300 例，1,200 行 CSV 逐字节相同。三种学习方法分别有 23,299、23,605、23,517 个记录动作，全部逐元素一致。归档 NPZ 只用作比较基准。
3. CPU 上 HRRL 由 20,000 步恢复到 20,128 步，模型、优化器、采样器与随机状态和重构前同一段续训完全一致。[CUDA 验证](results/regression/cuda_resume.txt)另在临时目录将三种旧模型由 200,000 步各续训 128 步，并验证了新格式 HRRL 训练 256 步后恢复至 384 步。正式训练文件保持原样。
4. [回放检查](results/regression/replay.txt)中 7 个 MP4 均可解码，案例 1 的 HRRL 控制 CSV、四张统计图和汇总表可精确重现。初次重新渲染的媒体字节有差异。[显式使用 NVIDIA EGL 重试](results/regression/egl.txt)后 MP4 字节相同，PNG 最大颜色通道差 1/255。[单帧复核](results/regression/frame.txt)像素一致。不同渲染器、并行推理批大小或数学库可能带来差别。精确回放动力学时应使用归档动作。
5. [原始归档清单](results/regression/original.sha256)的 123 个文件全部通过 SHA-256 校验。资产清单、pip 依赖和结果审计均通过。旧检查点不含完整 YAML，应使用随项目提供的默认配置。新训练同时写入配置快照和实际命令参数。

## 6　复现命令

已安装环境的主机可从以下命令开始。全新环境先按 [README](README.md#快速开始) 创建。输出放在 repro 下，避免覆盖正式归档。

```bash
cd /home/mr-beaver/Documents/robot/realman_hrrl
conda activate realman_hrrl
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests
python -m tools.audit_results
python -m tools.regression
python benchmark.py --devices cpu cuda --parallel 4 8 12 --steps 2048

python evaluate.py --scenario both --episodes 300 --out repro/results/baseline_both.csv
for method in hrrl rpl rfl; do
    run="repro/$method/both/seed_0001"
    python train.py --mode "$method" --scenario both --seed 1 --steps 200000 \
        --device cuda --envs 12 --out "$run"
    python evaluate.py --checkpoint "$run/checkpoints/final.pt" \
        --episodes 300 --out "repro/results/${method}_both.csv"
done
python plot.py --runs repro --results repro/results
PYOPENGL_PLATFORM=egl MUJOCO_GL=egl python visualize.py \
    --checkpoint runs/hrrl/both/seed_0001/checkpoints/final.pt \
    --case 1 --actions results/hrrl_both.npz --output repro/case1.mp4
```

本次已验证代码与模型能够复现归档的控制结果。独立重训的统计稳定性、接触参数与真实材料的一致性、远偏移下的搜孔覆盖和多种随机初始化下的方法排序仍未验证。若继续研究，优先分析搜孔超时案例中首次接触位置、扫描覆盖与孔缘判别之间的关系，同时保留当前评估集作为冻结基准。
