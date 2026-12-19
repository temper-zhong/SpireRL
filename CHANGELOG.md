# Changelog · 版本更新

[English](README.md) · [简体中文](README.zh-CN.md) · [Research](docs/research.md) · [研究记录](docs/research.zh-CN.md) · [Git history](https://github.com/temper-zhong/SpireRL/commits/main/)

Milestones are listed by development date, oldest first. Dates do not imply tagged releases.

## 2026-12-11 · Four-character training / 四角色训练

- Published the live training pipeline and tests. Added headless PPO, reward comparisons and per-episode seed tracking.
- 公开四角色实况训练与测试，接入无头模拟器、并行 PPO、奖励对照和逐局种子记录。

## 2026-12-12 · Evaluation protocol / 评估协议

- Added fixed-seed evaluations at roughly 50,000-attempt intervals, a limit on repeated discard adjustments for Silent and combat lookahead.
- 六组策略约每新增 5 万次训练尝试做一次固定种子评估。限制静默猎手在固定张数弃牌时的反复调整，引入战斗前瞻搜索。

## 2026-12-13 · Training diagnostics / 训练诊断

- Completed three Defect learning-rate runs of 500,000 attempts each. Added a [local dashboard](dashboard/) for progress, evaluations and PPO diagnostics.
- 完成故障机器人三组学习率实验，每组训练 50 万次。新增本地看板，展示训练进度、固定种子评估和 PPO 指标。

## 2026-12-14 · Search and distillation / 搜索与蒸馏

- Completed the six-arm reward study at one million attempts per arm. Published the [19-checkpoint series](docs/experiments/checkpoints.json) and [matched search timings](docs/experiments/teacher_batching.json).
- Added a shared attention encoder with separate actor and critic networks, online search distillation, batched teacher queries and optional native features. The live evaluator checks the seed returned by the game.
- Renamed the project **SpireRL**. Shared the policy and training modules across workers. Use `spire.py --worker-root characters/defect status` for a single live worker or `fleet.py status --backend headless` for the simulator fleet.
- 六组奖励实验各完成 100 万次训练尝试，公开 19 个检查点的学习曲线、角色对照和批量搜索配对数据。
- 新增共享注意力编码器与独立策略、价值主干，支持在线搜索蒸馏、批量教师调度和可选原生特征处理。实况评估核对游戏返回的种子。
- 项目更名为 **SpireRL**。各角色共用训练代码，保留独立配置和种子。公开文档分为双语研究记录、复现指南和版本更新，详细运行日记保留在本地。

## 2026-12-16 · Strategic PPO and V3 / 策略对照与 V3

- Added paired comparisons of learning rate and rollout length, plus a V3 entity transformer with auxiliary outcome prediction.
- 增加[学习率与采样长度对照](docs/strategic-ppo.zh-CN.md)，引入 [V3 实体 Transformer](docs/structured-v3.zh-CN.md) 与辅助结果预测。每组仅续训一次，通关差异仍需复测。

## 2026-12-17 · GPU scheduling and V5 / 单卡轮训与 V5

- After long stalls during concurrent V4 training, switched to one active role per GPU turn. The coordinator checks update counts, memory availability and checkpoint integrity. V5 adds practice on failed rooms.
- [V4](docs/structured-v4.zh-CN.md) 双进程训练长时间停滞后改为单角色轮训，按更新数判断停滞并检查显存与存档。故障根因尚未确认。[V5](docs/structured-v5.zh-CN.md) 增加失败房间练习。

## 2026-12-18 · Watcher V6 / 观者出牌排序

- Trained a card and target ranker on a frozen Watcher policy after four-character pretraining and specialist adaptation. On 512 paired starts, Act II arrivals rose from 147 to 232. Neither policy won.
- 完成[四角色共享预训练](docs/shared-pretraining.zh-CN.md)和[专项适配](docs/spirenet-sts1.zh-CN.md)，在冻结的观者策略上训练[出牌排序器](docs/watcher-order.zh-CN.md)。512 个配对开局中，进入第二幕从 147 局增至 232 局，两组均未通关。

## 2026-12-19 · V6 release / 模型发布

- Published the [paired V6 weights and evaluation manifest](https://github.com/temper-zhong/SpireRL/releases/tag/v6-watcher-20261218). The [CPU evaluation](docs/reproduce.md#watcher-v6) runs without the separate SpireNet training package.
- 发布 V6 基础权重与排序器，提供种子清单、校验值和配对评估摘要。本地看板可核对两份权重和训练、评测种子的隔离情况。
