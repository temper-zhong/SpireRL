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
