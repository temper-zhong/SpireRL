# 无头实验复现指南

[项目首页](../README.zh-CN.md) · [研究记录](research.zh-CN.md) · [English](reproduce.md)

公开汇总数据足以重绘图表、复算配对统计。训练新策略需要在 Windows 上构建模拟器。原始轨迹、历史权重和游戏资源未随仓库发布，无法逐局重放历史模型。

## 1. 复算公开结果

在仓库根目录执行，使用 Python 3.10 及以上版本，无需构建模拟器。

```sh
python -m pip install numpy
python scripts/plot_results.py
python scripts/analyze_batching.py
```

| 数据 | 核对方法 |
| --- | --- |
| [19 个检查点](experiments/checkpoints.json) | 每行按 `columns` 排列。训练计数为累计值，评估计数只对应当前节点。`panels` 给出连续种子的起点和局数。故障机器人 A 组最终的第二幕到达率为 2,393 / 10,000 = 23.93%。 |
| [批量搜索配对实验](experiments/teacher_batching.json) | 各组记录起始权重的 SHA-256。`delta_counts` 统计同一种子下批量组减单局面组的楼层差。脚本先检查配对局数和均值，再在各角色内重采样。 |

第一条脚本重绘[学习曲线](experiments/learning.svg)和[角色对比图](experiments/act2.svg)。第二条脚本输出采样耗时降幅 21.3%，以及 256 对评估的平均楼层差 +0.3555 层。95% 区间包含零，现有数据无法确定策略表现是否提高。

## 2. 在 Windows 上构建 CPU 模拟器

建议在新克隆的仓库中执行。需要 Git、PowerShell 和带开发头文件的 64 位 Python。参考环境使用 Python 3.14.6 和 NumPy 2.4.6。`--upstream-only` 只获取固定版本的 AscensionAI 并应用[适配补丁](../scripts/ascensionai.patch)，无需 Steam 或游戏本体。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_runtime.py --upstream-only
git clone --recurse-submodules https://github.com/bpblakely/sts_lightspeed.git runtime/sts_lightspeed
git -C runtime/sts_lightspeed checkout 482b3ef29c93746ada7d6fd0fd16885d7cc30b1f
git -C runtime/sts_lightspeed submodule update --init --recursive
.\.venv\Scripts\python.exe -m pip install --target runtime/headless-tools/python cmake==4.5.1 ninja==1.13.2 pybind11==3.1.0
```

把 [LLVM-MinGW 20261117 Windows x64 UCRT 压缩包](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117)解压到 `runtime/headless-tools/`，确认其下存在 `llvm-mingw-20261117-ucrt-x86_64/bin/clang++.exe`。构建模拟器和特征扩展并检查接口。

```powershell
.\scripts\build_headless.ps1
.\.venv\Scripts\python.exe headless.py check --encoder structured-v2
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

检查输出应包含四个角色、1,761 个观测特征和 146 个动作槽位。CPU 环境会跳过 CUDA 专项测试。仅更新特征扩展时，可在相关进程停止后执行 `.\scripts\build_headless.ps1 -FeaturesOnly`。

## 3. 运行小型对照实验

### 编码器对照

从新权重开始，对故障机器人分别训练 `legacy` 和 `structured-v1`。两组使用相同的训练种子调度、2,048 个决策步和 8 个评估种子。样本量只适合验证训练与评估流程。

```powershell
.\.venv\Scripts\python.exe scripts/headless_encoder_ab.py --character DEFECT --decisions 2048 --eval-games 8 --seed 50000000
```

查看 `characters/defect/reports/headless_encoder_ab_*/summary.json` 的 `phase` 是否为 `complete`，并检查两组的逐局结果。比较注意力编码器时加上 `--baseline-encoder structured-v1 --candidate-encoder structured-v2`。

### 奖励函数对照

第一条命令对铁甲战士执行一次 PPO 更新，生成起始检查点。**已有同名权重时会续训并更新该文件**，请使用独立的实验目录。第二条命令复制起始快照，分别用[基线与战斗奖励](../spirerl/rewards.py)训练，两组共用初始模型、优化器状态、训练种子和决策预算。

```powershell
.\.venv\Scripts\python.exe headless.py run . --encoder structured-v1 --updates 1 --eval-every 0
.\.venv\Scripts\python.exe scripts/headless_reward_ab.py --character IRONCLAD --checkpoint checkpoints/policy_headless_structured.pt --updates 1 --repeats 1 --eval-games 8
```

检查 `reports/headless_reward_ab_*/summary.json` 中的权重哈希、共享评估种子和 `B_minus_A_floor`。这项小实验使用当前奖励实现，训练预算和权重均与[历史研究](research.zh-CN.md)不同。正式实验应预先确定决策预算和未见测试集，采用多个独立训练种子，记录代码版本、设备、超参数、模型哈希和截断次数。

## 4. 扩展训练

### 四角色独立训练

`fleet.py` 按 [fleet.json](../fleet.json) 启动四个后台进程。下面三行分别用于启动、查询和请求停止，在需要时单独执行。

```powershell
.\.venv\Scripts\python.exe fleet.py start --backend headless
.\.venv\Scripts\python.exe fleet.py status --backend headless
.\.venv\Scripts\python.exe fleet.py stop --backend headless
```

| 编码器 | 各角色 `checkpoints/` 中的文件 | 特征 |
| --- | --- | --- |
| `legacy` | `policy_headless.pt` | 原始观测 |
| `structured-v1`（默认） | `policy_headless_structured.pt` | 实体特征、属性表与动作槽位 |
| `structured-v2` | `policy_headless_attentive.pt` | 共享注意力编码器，独立策略与价值主干 |

启动时和每 128 次 PPO 更新后用固定种子评估，结果写入角色目录下的 `reports/headless_structured-v1_evaluation.json` 等文件。训练种子在 `data/seed_history/headless/`，可用 [seed_history.py](../seed_history.py) 导出。

### 六组奖励实验

新实验要求四个角色目录下**均已生成** `checkpoints/policy_headless.pt`。可先通过 `fleet.py start --backend headless --encoder legacy` 训练，确认保存后停止四路进程。六组实验对故障机器人和观者各设置 A/B 对照，铁甲战士和静默猎手仅训练基线。

```powershell
.\.venv\Scripts\python.exe scripts/headless_reward_fleet.py --games 1000 --eval-games 1000
```

`--games` 是每组累计训练尝试目标，计入 4,000 步截断和最后一个向量步一同结束的对局。报告保存在 `reports/headless_reward_fleet_*/summary.json`。加 `--resume` 并指定已完成的实验目录即可续训。扩展评估用 [extend_headless_evaluation.py](../scripts/extend_headless_evaluation.py)。持续训练脚本 [headless_continuous_fleet.py](../scripts/headless_continuous_fleet.py) 支持 `--silent-discard-adjustment-limit 5`，达到上限后只能补选至指定张数并确认。

### 战斗前瞻搜索与策略蒸馏

使用相同的检查点和留出种子对照贪心策略与战斗搜索。第二条命令将搜索动作作为独立示范，约束新旧策略分布差异，并在相同留出种子上评估蒸馏效果。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_headless_traversal.py --character IRONCLAD --checkpoint checkpoints/policy_headless_structured.pt --games 100
.\.venv\Scripts\python.exe scripts/train_headless_traversal.py --character IRONCLAD --checkpoint checkpoints/policy_headless_structured.pt --train-games 32 --eval-games 100
```

`--training-reward` 应匹配权重的训练奖励。静默猎手的搜索评估可加 `--fixed-discard-adjustment-limit 5`，蒸馏脚本对该角色默认设置上限 5。报告记录搜索覆盖率、额外模拟步数和对局指标。分支克隆保留模拟器内部随机状态，结论仅适用于模拟器。

### 六组在线搜索训练

[scripts/headless_search_fleet.py](../scripts/headless_search_fleet.py) 默认启动六组长期训练，每组目标为 100 万局。运行前请确认计算预算。用 `python dashboard/server.py --open` 打开本地看板，查看进度并暂停或继续。训练使用多种开局，固定评估只用标准开局。

- **调度。** 在暂停后修改 `reports/search_training_v2/manifest.json`。默认 `teacher_interval=2`，每批 64 步最多尝试 32 个局面。将 `teacher_batch_size` 从 1 改为 4 后，每 8 步选择至多 4 个战斗局面。未用名额不结转。
- **计时。** `progress.json` 的采样耗时已包含搜索。比较覆盖率时在同一时间窗内读取 `search.teacher_budget`、`search.teacher_attempts` 和 `search.simulated_steps` 的增量。
- **计算设备。** 默认使用 CPU。CUDA 分支需要单独的 `.venv-cuda` 和兼容的 PyTorch。通过 `arm_devices` 指定角色分支，CPU 执行采样和搜索，GPU 更新网络。`native_features=auto` 探测 C++ 特征扩展，设备不支持 CUDA Graph 时可设 `cuda_graph_ppo=false`。
- **恢复。** 每个分支的 `commit.json` 记录已保存模型和有效日志长度，`progress.json` 可能包含未保存进度。恢复后使用新种子开局。固定评估在 `evaluations/` 保存权重、逐局结果与 SHA-256，比较时请核对模型版本和更新数。

## 原版实况迁移

先按[实况指南](training_guide_zh.md)部署游戏与通信补丁。下例要求已生成故障机器人的结构化权重。每个进程使用独立的游戏目录与存档。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_headless_live.py --character DEFECT --checkpoint characters/defect/checkpoints/policy_headless_structured.pt --games 100 --workers 4
```

程序将数值种子转成游戏令牌并核对返回值，只映射协议提供的状态和合法指令。缺失观测留空，中间界面操作单独计数。用 `--resume` 指定未完成的 `summary.json` 可继续评估。
