# 无头模拟器构建

后端使用 [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) 的四角色分支，通过本机 Python 加载 `sts_env` 原生扩展。实况训练依然使用 CommunicationMod，两个后端分别保存权重。

在项目根目录，准备现有 `.venv` 使用的 x64 Python 和以下项目内构建依赖。

```powershell
git clone --recurse-submodules https://github.com/bpblakely/sts_lightspeed.git runtime/sts_lightspeed
git -C runtime/sts_lightspeed checkout 482b3ef29c93746ada7d6fd0fd16885d7cc30b1f
git -C runtime/sts_lightspeed submodule update --init --recursive
.\.venv\Scripts\python.exe -m pip install --target runtime/headless-tools/python cmake==4.5.1 ninja==1.13.2 pybind11==3.1.0
```

把 [LLVM-MinGW 20261117 Windows x64 UCRT 压缩包](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117) 解压到 `runtime/headless-tools/`，保留压缩包内的版本目录。然后构建并检查 Python 接口。

```powershell
.\scripts\build_headless.ps1
.\.venv\Scripts\python.exe headless.py check
.\.venv\Scripts\python.exe fleet.py start --backend headless
.\.venv\Scripts\python.exe fleet.py status --backend headless
```

完整构建生成模拟器 `sts_env` 和用于 CPU 采样的特征扩展 `sts_features`。如果模拟器已构建，只需重新编译特征扩展，可在项目根目录执行 `.\scripts\build_headless.ps1 -FeaturesOnly`。Windows 上请先暂停已加载待替换扩展的分支。

每个角色默认把结构化编码的模型和优化器保存到 `checkpoints/policy_headless_structured.pt`。卡牌、遗物、药水及怪物身份使用独立的类别特征，卡牌、遗物和药水同时读取模拟器的属性表。手牌、目标和选项保留对应的动作槽位。历史 `policy_headless.pt` 及所有里程碑权重仍按旧编码加载和评估。可用 `fleet.py start --backend headless --encoder legacy` 恢复旧版日常训练。

日常训练在启动时及每 128 次 PPO 更新后用固定留出种子评估，记录第二幕、第三幕、通关和截断。各角色的结果在 `reports/headless_structured-v1_evaluation.json`。连续四次评估的平均楼层和通关数都没有刷新历史最优时，报告标记 `plateau_warning`。

四路训练默认使用 CPU。独立的 `.venv-cuda` 使用 `torch 2.15.0+cu132`。在 RTX 4060 上可先用一个角色验证设备和显存，模拟器向量步进仍使用本机串行构建。

```powershell
.\.venv-cuda\Scripts\python.exe -X utf8 headless.py check --device cuda
.\.venv-cuda\Scripts\python.exe -X utf8 headless.py run characters/defect --device cuda --num-envs 128
```

从新权重对比两套编码，保持奖励、训练种子流、决策预算和留出面板一致。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/headless_encoder_ab.py --character DEFECT --decisions 32768 --eval-games 100
```

可通过 `--encoder structured-v2` 使用条件注意力和独立的策略、价值主干。新版在保留手牌、选项和敌人动作槽位的同时，对有效槽位计算注意力摘要。该版本使用独立检查点 `policy_headless_attentive.pt`。对照命令可加 `--baseline-encoder structured-v1 --candidate-encoder structured-v2`。

### 六路搜索训练的采样与推理

在 `reports/search_training_v2/manifest.json` 的 `arm_devices` 中可以为指定分支启用 `cuda`。分支重新启动时从已提交的权重和优化器续训。CPU 执行模拟器、逐步推理和搜索，CUDA 执行 PPO 与蒸馏更新。权重复制可以和终局记录写入同时进行。下一批采样前会等待复制完成，并刷新卡牌、遗物和药水特征表。

第五版增加两项配置。已有实验可在暂停后编辑清单的 `settings`，续训时生效。

| 设置 | 缺省值 | 用法 |
| --- | --- | --- |
| `teacher_batch_size` | `1` | 每组目标局面数，可选 `1`、`2`、`4`、`8`。设为 `1` 保留单局调度。 |
| `native_features` | `"auto"` | 对 `structured-v2`，自动模式在 CUDA 分支的 CPU 采样副本上探测 `sts_features`。未构建扩展时沿用原有特征处理。设为 `true` 时要求扩展可用，纯 CPU 分支也使用冻结采样副本。设为 `false` 关闭原生特征处理。 |

教师每隔 `teacher_interval` 个向量环境采样步获得一次尝试预算。以间隔 2、每批 64 步、每组 4 个局面为例，每 8 步轮选至多 4 个不同的战斗局面，完整一批合计最多尝试 32 次。符合条件的局面不足时，未用完的组内名额失效。接近训练目标、只剩单环境时每组至多选 1 个局面。短批次之间只保留调度计数，不缓存旧局面和策略输出。

同一深度的候选分支合并计算策略，叶节点价值和最终评分仍逐局计算。只有真正执行前瞻搜索的局面才会强制选取教师动作并生成蒸馏样本。调整组大小会改变教师介入时机和后续轨迹。验证新设置时应使用相同起始权重、训练种子和决策总数，分别比较搜索覆盖、模拟步数和固定留出评估。

看板的“搜索教师调度”按分支显示实际启用的原生特征处理和目标组大小。进度文件 `progress.json` 中的 `search.teacher_budget`、`search.teacher_attempts`、`search.teacher_batches` 分别累计第五版以来的预算次数、尝试局面数和非空组数。预算使用率按尝试局面数除以预算次数计算。`search.searched_decisions` 与 `search.simulated_steps` 包含旧版历史，比较不同调度时请取各自同一观察窗口内的计数增量。

固定评估使用原生向量环境的无效动作约定。已结束的槽位传入 `-1`，模拟器在变更状态前返回。每步拒绝数必须与已结束的槽位数完全一致。升级模拟器时应复测此约定。训练仍使用正常的自动重置。

CUDA 的普通 PPO 更新每个训练轮次只上传一次打乱后的索引，在检查 KL 早停时集中读取统计。六路搜索默认对完整小批次使用 CUDA Graph 重放前向、反向和梯度裁剪。Adam、在线蒸馏及不足一个小批次的尾部单独执行。若设备不支持捕获，可将实验清单的 `settings.cuda_graph_ppo` 设为 `false` 后续训。CPU 或带行为克隆样本的更新沿用原有 PPO 实现。

看板的“六路训练耗时”和各分支的 `progress.json` 显示最近一批的权重同步、采样、搜索、PPO 与蒸馏耗时，单位为毫秒。采样已经包含搜索。保存和评估记录最近一次耗时。评估另记实际决策步数和跳过步数。首次建立 CUDA Graph 的时间计入首批更新。

### 六路搜索训练的保存与恢复

首次启动执行 `.\.venv\Scripts\python.exe -B -X utf8 scripts/headless_search_fleet.py`。已有实验通过看板的「新模型训练」页暂停和继续。暂停后会保存训练中的批次，续训将用新种子重新开局。

- `commit.json` 指向最近成功提交的模型并记录每段日志的有效条数。重启时核对模型更新数和日志长度。进度文件 `progress.json` 临时无法替换时记录警告，下次发布重试。模型或提交清单写入失败仍会报错。
- `counts.games` 包括本次启动中尚待保存的终局，`saved` 是最近保存的局数。`counts.seed_endings` 还包含旧会话回滚的记录，差额见 `counts.rolled_back_episodes`。看板按标准、加牌、精简三种开局分别展示第二幕到达率。迁移旧实验时只统计每段已提交的记录。
- `training_revision=2` 使用采样时的原始合法动作分布作为蒸馏的 KL 参考。在线蒸馏沿用 PPO 的 Adam 状态，只更新策略头，`diagnostics.distill_kl` 记录更新前的分布偏移。旧模型中已被清空的动量从首次新更新开始积累。
- 新训练及续训使用零填充，并清除旧空槽位的 Adam 动量。直接评估未迁移的旧权重时沿用原有表示。烟雾弹逃离不再触发战斗结束奖金。单环境按局数停止时，孤立的最后一步只记录决策和终局，计入 `untrained_decisions`，不会增加 PPO 更新数。
- 修复版每次固定评估都在分支的 `evaluations/` 中保存同名的权重与逐局结果，评估摘要附权重相对路径与 SHA-256。比较修复前后结果时请核对评估时的更新数和版本，旧评估不会自动改写。

课程开局只用于训练且默认关闭。每个角色的项目实验配置可设置 `start_share`、`start_max`、`thin_share`，启用后逐局种子日志会记录这些参数。固定种子评估始终使用标准开局。模拟器成绩迁移到原版游戏仍需实测。

日常训练逐局记录实际进入采样的种子，保存在角色目录的 `data/seed_history/headless/`。奖励实验在每个分支的检查点旁创建同名 `.seeds/` 目录，报告中的 `seed_history` 指向它，`seed_run_id` 对应记录内的 `run_id`。每满 10,000 条无损压缩，用根目录的 `seed_history.py <目录>` 导出。留出评估的种子继续随评估结果保存。

## 奖励 A/B 实验

```powershell
.\.venv\Scripts\python.exe scripts/headless_reward_ab.py --character IRONCLAD --updates 48 --repeats 2 --eval-games 100
```

A 使用现有无头奖励，B 使用实况 `v2` 的公式移植版。每轮两组共用同一份起始模型和优化器、训练种子及决策步数。评估用固定的留出种子和贪心策略，记录最终楼层、到达第二幕、通关和达到步数上限的次数。每个种子只统计初始的一局。

修改 `headless_rewards.py` 里的 `v2` 可以测试另一套奖励。报告、起始快照和实验检查点保存在角色目录的 `reports/headless_reward_ab_*/` 下。现有训练任务继续使用默认奖励。

四角色基线与故障机器人、观者的配对 2.0 可同时启动。

```powershell
.\.venv\Scripts\python.exe scripts/headless_reward_fleet.py --games 1000 --eval-games 1000
```

每路达到 1,000 次训练尝试后退出，最后一批里同一步结束的尝试一并记录。正常终局、4,000 步截断及训练决策步数分开报告。故障机器人和观者的 A/B 在各自相同的 1,000 个留出种子上评估。结果在 `reports/headless_reward_fleet_*/summary.json`，实验权重与日常训练权重分别保存。

续跑已完成的六路实验时，`--resume` 指向上一轮报告目录，`--games` 是每路累计目标。每路加载自己的最终模型和优化器，保留已完成的次数，并从新一批训练种子开始。续跑生成独立报告，便于和上一阶段对照。

启动新的训练时可用 `--eval-games 10000` 设置最终评估规模。对已启动的训练，可运行 `scripts/extend_headless_evaluation.py <报告目录> --games 10000`。它等每组保存最终权重，核对并复用原有种子结果，再补齐新种子。扩展报告写入该次实验的 `evaluation_10000/summary.json`。


## 静默猎手 A 的弃牌调整上限

从已完成的六路实验创建持续训练时，可为静默猎手 A 设置固定张数弃牌的调整上限。将示例中的报告目录换成自己的六路实验目录。

```powershell
.\.venv\Scripts\python.exe scripts/headless_continuous_fleet.py --source 'reports/headless_reward_fleet_示例' --silent-discard-adjustment-limit 5
```

达到 5 次调整后，系统会继续补选至牌面规定的张数，然后只开放确认。报告进度与检查点的种子日志分段记录这个设置。

## 遍历机智

用同一已保存的无头检查点和同一批留出种子，比较贪心出牌与按局面触发的战斗试走。能直接判断的普通攻防只计算当前一手。需要权衡时，默认最多试走 4 个候选，每个分支最多 48 步。报告记录战斗中有多少步触发搜索、额外模拟了多少步，以及各自的楼层、到达第二幕、通关和截断情况。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_headless_traversal.py --character IRONCLAD --checkpoint checkpoints/policy_headless_structured.pt --games 100
```

也可指定已完成的里程碑检查点。静默猎手的持续训练对照可使用 `--fixed-discard-adjustment-limit 5` 来匹配该次实验的规则。报告写到角色目录的 `reports/headless_traversal_*/summary.json`。默认用累计奖励和价值头估计前瞻分支的回报，与战斗启发式分数等权结合。`--leaf-value-weight 0` 可复现纯启发式打分。`--training-reward` 须与权重的训练奖励一致。分支克隆保留模拟器的随机状态，因此成绩适用于无头评估。

搜索动作可在独立训练种子上保存成示范并蒸馏到策略头。蒸馏保留原策略的分布作为约束，并分别对照蒸馏前后的固定留出种子。检查点和示范保存在独立报告目录，报告中的 `passes_holdout` 标明楼层、第二幕到达数和通关数是否通过对照。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/train_headless_traversal.py --character IRONCLAD --checkpoint checkpoints/policy_headless.pt --train-games 32 --eval-games 100
```

## 原版实况迁移

实况评估入口使用现有无头权重控制原版游戏。它把 CommunicationMod 的可见状态投影到原生观测布局，并用当前协议实际提供的指令构建动作掩码。地图、选牌、商店等界面的动作按原生槽位映射。部分模拟器专用战斗计数在现有实况协议中不可用，缺失字段使用空值。为暴露奖励选项或关闭中间界面的流程操作单独计数。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_headless_live.py --character DEFECT --checkpoint <已完成的故障机器人检查点> --games 100 --workers 4
```

每个进程使用独立的游戏目录、存档和 Mod 配置。评估把数值种子转成原版游戏的种子字符串，并核对游戏返回的种子。报告按结束的对局逐局保存。用 `--resume <summary.json>` 可从还未完成的种子续跑。可选的 `--fast-mod` 和 `--speed` 只配置本次隔离评估，报告记录加速 Mod 的哈希和倍速。
