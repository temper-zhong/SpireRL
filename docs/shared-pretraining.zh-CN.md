# 一代四角色共享预训练

本轮使用本地一代无头模拟器，A0 标准开局，击败第三幕首领算通关。四个角色从同一套随机权重开始。V4、V5 独立实验的模型、优化器、进度和种子记录都留在原目录。

| 角色 | 项目标识 | 一代模拟器返回名 | 首阶段局数 |
|---|---|---|---:|
| 铁甲战士 | IRONCLAD | IRONCLAD | 2,500 |
| 静默猎手 | THE_SILENT | SILENT | 2,500 |
| 故障机器人 | DEFECT | DEFECT | 2,500 |
| 观者 | WATCHER | WATCHER | 2,500 |

[训练脚本](../scripts/pretrain_shared.py) · [核验脚本](../scripts/audit_shared.py)。运行时的状态、存档清单和核验结果位于本地 `reports/shared_pretraining/`。

## 共享范围

每轮由一个 GPU 进程按顺序采集各角色的轨迹。同一时刻只有一个角色在推进自己的 16 个环境，其他角色的模拟器保留在内存中。每个角色每轮最多 128 个向量步。全部采样结束后，按角色和环境分开计算回报边界，将最多 8,192 条决策打乱后交给同一个 PPO 学习器。四个角色共享 Transformer、动作头、价值头、13 个辅助预测、优化器和更新计数。每个角色的观测仍含一代原生角色编号，策略能按状态使用对应的角色特征。

各角色分别维护种子、未完成对局、延迟标签和统计。每人每 500 局对齐一次，先达到阶段局数的角色等待其余角色。各自累计局数相同，不同角色的决策条数会因对局长短而不同。每个阶段结束和零局时，分别用每角色 64 个固定种子做无搜索的贪心评测。评测不占预训练局数。重复使用的固定种子只监测趋势。

共享阶段统一把 V5 的逐步奖励乘以 0.04，PPO 使用一轮、小批次 128、基础学习率 0.0001。保留静态动作偏好、动作正则和辅助预测，暂停人工示范、搜索接管和失败重练。算法变动与角色共享同时发生，和原 V5 的差值不能单独归因于共享。当前目标是获得可以复用的共同起点，专项训练需另行启动。

## 读取同一份权重

每轮提交后，`reports/shared_pretraining/shared.pt` 更新为最新的完整共享模型。它可以直接用于四个角色。下列代码在项目根目录运行，以 CPU 加载同一份模型。一次加载即可接收任意角色的原生观测。需要训练专项模型时，也可以按角色加载。

```python
from pathlib import Path
from headless import STS1_SHARED, make_trainer, simulator

native = simulator()
path = Path("reports/shared_pretraining/shared.pt")
shared = make_trainer(native, path, encoder=STS1_SHARED, character="SHARED")
watcher = make_trainer(native, path, encoder=STS1_SHARED, character="WATCHER")
```

显式指定四个角色之一时会复制全部学习到的参数，重置专项优化器和更新计数。把专项权重写入新目录即可保留共同起点。已有 V5 存档继续维持原有模型格式。预训练自身恢复时使用 `SHARED` 身份和提交清单中的优化器、对局快照、更新计数。

## 运行和核验

[训练脚本](../scripts/pretrain_shared.py)和[核验脚本](../scripts/audit_shared.py)从项目根目录运行。首次启动、暂停、续训和独立核查分别使用下面对应的命令。正在运行时无需重复启动。

```powershell
& .venv-cuda/Scripts/python.exe -B -X utf8 -u scripts/pretrain_shared.py --per-role 2500
& .venv/Scripts/python.exe -B -X utf8 scripts/pretrain_shared.py --pause
& .venv-cuda/Scripts/python.exe -B -X utf8 -u scripts/pretrain_shared.py --resume
& .venv/Scripts/python.exe -B -X utf8 scripts/audit_shared.py
```

暂停会等待当前共享更新或评测结束。与 V4、V5 共用调度锁和 GPU 锁。连续 5 分钟未提交更新会告警，10 分钟会请求恢复，宽限期为 30 秒，最多重试 3 次。运行状态可查看 `supervisor.json`、`events.jsonl` 和 `worker.log`。评测期间不会更新策略。

`rounds/` 逐轮保存各角色开局种子、终局记录、步数和损失。核验只读取已提交的轮次，检查训练与评测种子互斥、各角色已完成和在途的局数及决策步数、原生状态重放和四个角色加载后所有权重相等。核验文件是带时间与版本号的快照。
