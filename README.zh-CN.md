# <img src="dashboard/spire.svg" alt="" width="34" /> SpireRL

**《杀戮尖塔》的强化学习与搜索研究**

[English](README.md) · 简体中文　|　[研究记录](docs/research.zh-CN.md) · [实验复现](docs/headless.md) · [版本更新](CHANGELOG.md)

SpireRL 用**带合法动作掩码的 PPO** 训练《杀戮尖塔》一代的四个角色，目标是在进阶 0 击败第三幕首领。四个角色共用一个策略，在训练中尝试不同的开局，能否让它们在标准开局下更常打进第三幕？

## V6 · 四角色共享训练

加入开局课程并续训 8 万局后，模型在 256 个标准开局中有 **32 局进入第三幕**。续训 2 万局时，同一组开局中有 14 局进入第三幕。两次验证均未通关。

本轮从 B1 权重继续训练，计划新增 46 万局。约 60% 使用标准开局，15% 额外提供五次选牌机会，15% 使用精简牌组，10% 允许自选 3 至 5 张初始牌升级。

![四角色训练采样的平均结束楼层。横轴从零开始，虚线标记每角色累计训练 11,413 局后引入开局课程。](docs/experiments/shared-openings.svg)

图中虚线标记引入开局课程的时刻。此前每角色累计训练 **11,413 局**，包括原始训练 10,000 局、实验 A 的 913 局和 B1 的 500 局。到 2026 年 12 月 21 日图中最后一个节点，每角色又训练了 2 万局。曲线按实际局数加权计算近 20 批的平均结束楼层，虚线两侧分别计算。

### 续训 8 万局后的标准开局验证

四角色合计每训练 2 万局，就用指数移动平均权重（EMA）进行一次贪心验证。每个角色有各自固定的 64 个标准开局，验证局数不计入训练预算。

| 角色 | 平均结束楼层 | 进入第二幕 | 进入第三幕 |
| --- | ---: | ---: | ---: |
| 铁甲战士 | 29.13 | 53 / 64 | 9 / 64 |
| 静默猎手 | 26.36 | 51 / 64 | 8 / 64 |
| 故障机器人 | 32.02 | 58 / 64 | 13 / 64 |
| 观者 | 21.13 | 32 / 64 | 2 / 64 |
| **四角色合计** | **27.16** | **194 / 256** | **32 / 256** |

两个验证节点来自同一次训练。由于缺少同期只用标准开局续训的对照组，暂时无法区分开局课程和增加训练局数各自带来的影响。

## 已发布模型 · V6 观者出牌排序

[下载 V6 模型包](https://github.com/temper-zhong/SpireRL/releases/tag/v6-watcher-20261218) · [加载与复测](docs/watcher-order.zh-CN.md#使用与复算)

这是单独的观者实验。训练时冻结观者的基础策略，由独立网络对可出的牌和目标排序。模型包包含观者的两份配套权重、种子清单和评测摘要。四角色共享模型仍在训练中。

[SpireNet 一代适配实验](docs/spirenet-sts1.zh-CN.md)直接调用开源轨迹存储和 PPO 学习器。后续单独训练[观者出牌顺序](docs/watcher-order.zh-CN.md)，在 512 个独立开局上，进入第二幕由 147 局增至 232 局，进入第三幕由 1 局增至 13 局，仍未通关。

早期训练记录见[共享预训练](docs/shared-pretraining.zh-CN.md)、[V5 训练与评估](docs/structured-v5.zh-CN.md)和 [V4 训练与评估](docs/structured-v4.zh-CN.md)。运行 `python dashboard/server.py --open` 可在本地看板切换实验版本。

## 早期实验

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

只需 Python 和 NumPy，即可从[公开汇总数据](docs/experiments/)重绘早期实验的两张基线图并复算配对区间。上方 V6 训练曲线取自本地日志。以下命令无需游戏本体、模型权重或显卡。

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
