# <img src="dashboard/spire.svg" alt="" width="34" /> SpireRL

**《杀戮尖塔》的强化学习与搜索研究**

[English](README.md) · 简体中文　|　[研究记录](docs/research.zh-CN.md) · [实验复现](docs/headless.md) · [版本更新](CHANGELOG.md)

鼓励角色在战斗中保留生命值，能让它在整局游戏中走得更远吗？训练时让策略学习搜索选出的动作，能否在评估时省去搜索开销？SpireRL 用**带合法动作掩码的 PPO** 研究这两个问题，覆盖《杀戮尖塔》一代的四个角色。实验设定为进阶 0，以击败第三幕首领为目标。

## V6 · 观者出牌排序

[下载 V6 模型包](https://github.com/temper-zhong/SpireRL/releases/tag/v6-watcher-20261218) · [加载与复测](docs/watcher-order.zh-CN.md#使用与复算)

V6 冻结观者的基础策略，由独立网络对可出的牌和目标排序。模型包包含两份配套权重、种子清单和评测摘要。四角色共用模型的训练方法见[共享预训练](docs/shared-pretraining.zh-CN.md)。

[SpireNet 一代适配实验](docs/spirenet-sts1.zh-CN.md)直接调用开源轨迹存储和 PPO 学习器。后续单独训练[观者出牌顺序](docs/watcher-order.zh-CN.md)，在 512 个独立开局上，进入第二幕由 147 局增至 232 局，进入第三幕由 1 局增至 13 局，仍未通关。

观者和故障机器人的独立训练记录见 [V5 训练与评估](docs/structured-v5.zh-CN.md)和 [V4 训练与评估](docs/structured-v4.zh-CN.md)。运行 `python dashboard/server.py --open` 可在本地看板切换实验版本。

## 实验发现

![四个角色在 19 个固定种子评估节点上的平均结束楼层。各组最终楼层均高于首个节点，训练期间存在明显波动。](docs/experiments/learning.svg)

第一项研究跟踪了六组训练，每组评估 19 次。上图展示四个角色的基线策略。横轴为累计训练尝试次数，纵轴为贪心策略在各角色固定种子上的平均结束楼层。另两组实验分别为故障机器人和观者更换了奖励函数。

- **楼层提高，通关仍不稳定。** 故障机器人基线到达第二幕的比例从首个节点的 9.89% 上升到最终的 23.93%。六组最终策略合计评估 **42,000 局，通关 0 局**。较早的两个检查点各有 1 局通关。
- **奖励变化对不同指标的影响不一致。** 故障机器人采用战斗奖励后，最终评估的第二幕到达率从 23.93% 降至 16.02%，第三幕到达局数从 4 局变为 6 局。两组各评估 10,000 局，每组只训练了一次，第三幕样本仍很少。
- **批量搜索缩短了采样时间。** 在另一项配对实验中，每组同时处理 4 个搜索局面后，平均采样耗时降低 **21.3%**。结束楼层平均增加 0.36 层，按评估种子配对重采样得到的 95% 区间为 −0.57 至 +1.29 层。

[查看四角色对比图、奖励函数对照表和研究局限 →](docs/research.zh-CN.md)

## 技术实现

| 模块 | 设计 |
| --- | --- |
| [策略网络](spirerl/policy.py) | 分别编码卡牌、遗物、敌人和选项，保留动作槽位，屏蔽非法动作。注意力版本为策略与价值估计设置独立主干。 |
| [训练流程](headless.py) | 并行收集轨迹，区分步数截断与自然终局，使用[带裁剪的 PPO](spirerl/ppo.py) 更新网络。 |
| [搜索教师](spirerl/traversal.py) | 在部分战斗局面试走候选动作，用搜索结果指导策略头学习，并限制新策略偏离采样时的动作分布。 |
| [实况迁移](spirerl/live.py) | 把 CommunicationMod 返回的可见状态和合法指令映射至模型接口，单独检验原版游戏中的表现。 |

## 复现实验分析

只需 Python 和 NumPy，即可从[公开汇总数据](docs/experiments/)重绘两张图并复算配对区间。此步骤无需游戏本体、模型权重或显卡。

```sh
git clone https://github.com/temper-zhong/SpireRL.git
cd SpireRL
python -m pip install numpy
python scripts/plot_results.py
python scripts/analyze_batching.py
```

要运行训练实验，先按 [Windows 环境说明](docs/headless.md)构建模拟器，再用同一组 8 个评估种子比较两种编码器。

```powershell
.\.venv\Scripts\python.exe scripts/headless_encoder_ab.py --character DEFECT --decisions 2048 --eval-games 8 --seed 50000000
```

这项小实验从新权重开始，用于检查训练和评估流程。历史检查点和原始轨迹保留在本地，仅凭公开文件无法精确重放原训练过程。

项目基于 [AscensionAI](https://github.com/JustinoChan/AscensionAI)、[sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) 和 [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) 构建。详见[第三方依赖及项目改动](THIRD_PARTY.md)。
