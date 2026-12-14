# Slay the Spire 1 AI

面向《杀戮尖塔》一代的四角色强化学习项目。默认使用无头模拟器训练 PPO 策略，也可通过 CommunicationMod 接入原版游戏。当前实验以进阶 0、击败第三幕首领为目标。

[按时间查看开发日志](docs/development_log_zh.md) · [更新摘要](CHANGELOG.md) · [无头训练与评估](docs/headless.md)

## 公开仓库与后续更新

本仓库只保留源码、必要配置、启动与检查脚本、测试、固定评估种子和说明文档。游戏资源、第三方依赖副本、编译后的 Mod、模型、原始数据、日志和本机历史实验报告不随源码上传；下文的本机实验记录不代表仓库附带这些文件。

| 预留位置 | 用途 |
|---|---|
| `checkpoints/` | 本地模型与后续权重；默认只跟踪 `.gitkeep` 占位文件 |
| `data/` | 本地训练数据；默认只跟踪占位文件 |
| `reports/` | 后续评估报告；默认只跟踪占位文件，发布前应脱敏并明确选择文件 |
| `CHANGELOG.md` | 后续功能、模型和评估更新记录 |

大体积权重或数据后续可通过 GitHub Releases 单独提供。编译后的多角色 Mod 在本地生成，步骤见 `mods/README.md`。上述目录的本地现有文件不会因仓库精简而删除。

## 本机配置

- 原始 Steam 游戏：`E:\steam\steamapps\common\SlayTheSpire`。
- 独立运行副本：本项目的 `runtime/game/`，未复制原始存档。
- 项目专用 Mod 配置与数据：`runtime/profile/`、`data/`、`checkpoints/`。
- ModTheSpire、BaseMod、固定版本 CommunicationMod v1.2.1。
- Python：`.venv/Scripts/python.exe`，Python 3.14.6 / PyTorch 2.15.0+cpu / Gymnasium 1.3.0。
- 已检测到 RTX 4060 8GB。默认 `.venv` 使用 CPU，日常无头训练也可通过独立的 `.venv-cuda` 选择 GPU。

启动器使用独立的配置目录，只启用本项目要求的两个 Mod，不使用 Steam 安装目录作为工作目录。

## 四角色独立训练

双击 `训练看板.cmd` 打开本机中文训练看板。总览按最近一轮主训练和学习率实验汇总局数、通关、截断及目标进度，点击分支可查看模型保存时的局数、采样速度和最近的评估结果。固定种子评估页按累计训练局数选择结果，PPO 诊断页可切换训练日志和指标。页面默认每 10 秒刷新。也可运行 `.\.venv\Scripts\python.exe dashboard/server.py --open`，服务地址为 `http://127.0.0.1:8765/`。

双击 `四角色训练.cmd` / `继续训练.cmd` 启动四路无头模拟器训练，`查看状态.cmd` 查看进度，`停止训练.cmd` 保存并停止。各角色用独立的 PPO 模型和 16 个并行环境，按各自的 A0 配置训练。状态里的局数、胜局和采样速度按本次启动计，更新次数随检查点恢复。

六路在线搜索实验由独立协调器管理。请在训练看板的「新模型训练」页查看、暂停或继续六路任务。上述四角色脚本和 `fleet.py` 只控制日常训练。搜索训练的保存、恢复和分组指标见[无头训练说明](docs/headless.md)。

```powershell
.\.venv\Scripts\python.exe fleet.py start
.\.venv\Scripts\python.exe fleet.py status
.\.venv\Scripts\python.exe fleet.py stop
```

结构化观测的无头权重保存在各角色的 `checkpoints/policy_headless_structured.pt`，训练日志为 `logs/headless_structured_training.csv`。历史无头权重可继续用旧编码评估，也可通过 `--encoder legacy` 恢复训练。编译、留出评估和 CUDA 启动方式见 [无头模拟器构建](docs/headless.md)。

### 实况后端

用 `fleet.py start --backend live`、`fleet.py status --backend live` 或 `fleet.py stop --backend live` 可显式操作原有四路实况训练。以下表格与 `spire.py` 命令属于实况后端。

| 角色 | 工作目录 | 模型 |
|---|---|---|
| 铁甲战士 | 项目根目录 | `checkpoints/policy.pt`，继续已有训练 |
| 静默猎手 | `characters/silent/` | `characters/silent/checkpoints/policy.pt` |
| 故障机器人 | `characters/defect/` | `characters/defect/checkpoints/policy.pt` |
| 观者 | `characters/watcher/` | `characters/watcher/checkpoints/policy.pt` |

每一路拥有独立的游戏目录、存档、Mod 配置、模型、优化器、示范、种子游标、日志与守护进程。只共用 Python 依赖和只读游戏资源。新增角色先各收集 2 局自身示范，再做模仿学习和持续 PPO；不加载铁甲战士的模型。第一份 `policy.pt` 在首局 PPO 完成后产生。

铁甲战士保持原有 717 维编码。其余角色使用 878 维编码，新增稳定的卡牌身份表示、卡组计数、姿态、充能球顺序与数值、集中、真言及卡牌魔法数。它们使用项目内修补的 CommunicationMod：只补充可见数值，不修改游戏规则。补丁源代码是 `mods/PatchBridge.java`，原版与修补版校验值见 `mods/bridge_patch.json`。这些模型的编码不同，不能混用。

四路并行提高所有角色合计的采样量，不代表单个角色必然快四倍。重启电脑后需手动重新启动。底层 `spire.py` 命令只操作所在目录对应的一路，`fleet.py` 与上述桌面脚本操作全部角色。

## 查看实况训练进度

在本项目目录打开 PowerShell：

```powershell
.\.venv\Scripts\python.exe spire.py status
```

`health` 提供当前楼层、生命值、界面和通信计数；`checkpoints` 列出实际存在的模型文件；`recent_demonstrations` 和 `recent_training` 分别显示示范与 PPO 记录。

四角色实况汇总使用 `fleet.py status --backend live`。

首轮实验结果写入 **`artifacts/initial_training.json`**。该文件显示 `pipeline_completed: true`，才代表首轮训练完成。模型能力还要通过独立评估判断。

## 实况训练与继续训练

从当前权重持续训练，不设置总局数上限：

```powershell
.\.venv\Scripts\python.exe spire.py continuous --batch-games 10
```

每局结束会更新并保存模型；每批 10 局结束后重启游戏，从最新模型和优化器状态继续。守护进程会检测通信中断、游戏卡住和异常退出并重试；重复启动不会创建第二个守护进程。`status` 中的 `continuous` 显示守护进程、批次、累计更新数与最新心跳。

当前模型写入 `checkpoints/policy.pt`；另保留最近 20 份更新快照，以及开始持续训练前的模型 `checkpoints/policy_initial_before_continuous.pt`。原始通信记录每份最多约 8 MB，每批保留当前文件及两份轮换文件，保留最近 10 批；最初实验的记录保留。日志按批次清理，训练统计 CSV 保留。

运行期间临时阻止系统自动休眠，停止后恢复。关闭命令窗口不会停止后台训练。停止命令会留下停止标记，守护进程不会把手动停止当成崩溃重新拉起游戏。

全新模型的小规模连通性实验：

```powershell
.\.venv\Scripts\python.exe spire.py train --bc-games 2 --ppo-games 2
```

先收集 2 局规则策略示范，进行 10 轮模仿学习，再运行 2 局 PPO，每局 PPO 更新并保存一次。示范局属于数据收集，不能称为神经网络自己完成的局。

已有 `checkpoints/policy.pt` 后继续训练，例如再运行 50 局：

```powershell
.\.venv\Scripts\python.exe spire.py train --resume --ppo-games 50
```

`--resume` 跳过示范阶段，载入已有模型。所有局数必须为正数；上游的 0 代表无限训练，本项目入口禁止该值。

后续可用 20–150 局示范建立更可靠的起点，再扩大 PPO。**2+2 局用于验证流程，不足以说明获得了稳定通关模型。**

## 固定种子评估

```powershell
.\.venv\Scripts\python.exe spire.py baseline --games 100
.\.venv\Scripts\python.exe spire.py evaluate --games 100
```

两者使用 `seeds/eval_100.txt` 中同一批种子。先等当前模式结束并关闭项目实例，再启动另一模式。最初的接口验证只使用 1 局，并非完整的 100 局基准。

评估种子文件使用十进制整数。实况入口在发出 START 时转换为游戏的 35 进制令牌，核对返回值，并在本次 `data/<run_id>/evaluation_seeds.json` 中记录对应关系。历史实况直接发送数字字符串，跨版本配对时请核对游戏实际返回的数值种子。实况训练保留原有种子游标和指令记录方式。

评估网络使用训练时相同的 `(256, 256)` 隐藏层和 Tanh 激活。规则策略、模仿学习与 PPO 的成绩分开报告。

## 训练种子记录

每个角色在自己的目录下保存种子。实况的示范和 PPO 都记录开局指令里的种子原文，存于 `data/seed_history/live/`。无头训练记录每个实际采取第一步动作的对局种子，存于 `data/seed_history/headless/`。奖励实验把各分支的种子放在与检查点同名的 `.seeds/` 目录。

每满 10,000 条便无损压缩为 `seeds-XXXXXXXX.jsonl.gz`，未满一批的 `.jsonl` 随训练写入，重启后继续追加。每条包含 `run_id` 和 `seed`。实况的运行编号见状态中的 `run_id`，无头训练和奖励实验见 `seed_run_id`。导出会依序读取压缩批次及未满的批次，也可以用 `--run-id` 筛选单次训练。

```powershell
.\.venv\Scripts\python.exe seed_history.py data/seed_history/headless > data/ironclad_headless_seeds.jsonl
```

## 停止与文件位置

```powershell
.\.venv\Scripts\python.exe spire.py stop
```

先通知守护进程停止，再结束此项目对应的 Java 进程、子进程及遗留的代理进程。即时停止会丢弃未结束的一局，之前已保存的模型与示范进度仍保留。当前控制器一次管理一个游戏实例。

| 文件 | 内容 |
|---|---|
| `checkpoints/policy.pt` | 神经网络、优化器与 PPO 更新次数 |
| `checkpoints/policy_bc.pt` | 模仿学习结束时的网络 |
| `checkpoints/bc_progress.npz` | 示范中断进度；收集完成后上游可能清理 |
| `data/bc_demonstrations.npz` | 编码观测、示范动作与合法动作掩码 |
| `data/<run_id>/protocol.jsonl` | 原游戏消息与发出的指令 |
| `artifacts/health.json` | 最新运行状态 |
| `artifacts/continuous_state.json` | 持续训练守护进程与累计更新数 |
| `checkpoints/continuous/update_*.pt` | 最近 20 份模型更新快照 |
| `artifacts/initial_training.json` | 首轮实际结果与模型信息 |
| `external/AscensionAI/logs/bc_stats.csv` | 示范收集记录 |
| `external/AscensionAI/logs/training_stats.csv` | PPO 的奖励、楼层、胜负与损失 |
| `external/AscensionAI/logs/eval_stats.csv` | 固定种子评估结果 |
| `logs/` | 启动、失败和评估日志 |

## 模型设置与来源

- 基础实现：固定提交版本的 MIT 项目 AscensionAI，见 `THIRD_PARTY.md`。
- 当前源码实测为 717 维可见状态编码、134 个离散动作槽位，按状态屏蔽非法动作。
- 一部分界面仍由规则处理，例如商店与确认流程；不是全游戏每个决定都由网络学习。
- 两个 256 单元隐藏层、Tanh 激活，共享特征加策略头和价值头。
- 模仿学习率 0.001；PPO 学习率 0.0001；γ=0.995；GAE λ=0.95；clip=0.15。
- 训练种子从 `10000000` 起持久化递增，评估种子从 `20000000` 起；种子不是策略输入。
- 使用稠密奖励与终局奖励，同时记录真实楼层和胜负，避免只看奖励判断水平。
- 固定 Python、NumPy、Torch 初始种子，尚未声称跨平台或恢复后的逐位复现。

```powershell
.\.venv\Scripts\python.exe scripts/doctor.py --probe-torch --output artifacts/environment_report.json
```

需要重建实况运行时可使用 `scripts/setup_runtime.py`。参见[接口调研](docs/research.md)和[实况训练说明](docs/training_guide_zh.md)。

`scripts/validate_bridge.py` 可以利用记录的真实消息检查编码、掩码和隐藏信息不变性。首局 122 条状态已通过此检查，报告位于 `artifacts/bridge_validation.json`；这不等于通关能力验证。

**`runtime/` 中的游戏文件来自用户自己的安装，不应随代码包公开或分发。**
