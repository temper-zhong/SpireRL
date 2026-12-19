# V6 观者出牌顺序的训练与独立评测

2026 年 12 月 18 日。以 [SpireNet 一代适配实验](spirenet-sts1.zh-CN.md) 的观者专项 EMA 权重为起点，冻结原模型，单独训练一个网络决定先出哪张牌、打哪个目标。原模型仍决定是否出牌、是否用药、何时结束回合和所有战外动作。评测使用一代模拟器 A0 标准开局，关闭搜索，击败第三幕首领才算通关。

## 512 个留出开局

| 指标 | 原模型 | 加入出牌排序 |
|---|---:|---:|
| 平均结束楼层 | 17.59 | 20.72 |
| 打到第一幕首领 | 422 | 452 |
| 进入第二幕 | 147（28.7%） | 232（45.3%） |
| 进入第三幕 | 1（0.2%） | 13（2.5%） |
| 打到第三幕首领 | 0 | 1 |
| 通关 / 截断 | 0 / 0 | 0 / 0 |

平均多走 3.13 层，以种子配对重采样 10,000 次，95% 区间为 [2.52, 3.76]。115 个开局从第一幕出局变为进入第二幕，30 个开局反向变化。进入第三幕新增 12 局，原有 1 局保留。只训练过一个初始化，区间反映开局差异。所有 1,024 局均按记录的 256,175 个原生动作重放，终局楼层、幕数、步数和胜负一致。

| 第一幕首领 | 原模型打赢 / 遇到 | 加入出牌排序后打赢 / 遇到 |
|---|---:|---:|
| 六火亡魂 | 35 / 151 | 70 / 159 |
| 守护者 | 26 / 132 | 42 / 144 |
| 史莱姆老大 | 86 / 139 | 120 / 149 |

每组到达首领的种子、牌组和入场血量会变化。新模型还有 220 局死于第一幕首领。232 局进入第二幕后，148 局在遇到首领前出局，71 局死于首领。第三幕唯一一次首领战输给时间吞噬者。

## 训练和选择依据

- **删牌对照**使用 256 个开发开局，种子从 5,200,000,000 开始。第一幕有 11 局原本移除或转化 Eruption，改为选未升级打击，进入第二幕新增和丢失各 1 局。最终保留原删牌策略。
- **训练数据**来自另外 512 局，种子从 5,300,000,000 开始。重放原模型的决策，找出 54,320 个原本准备出牌且有不同牌或目标可选的局面。按开局种子模 8 分组，余数为零的 64 局用于验证。训练集 47,891 个局面，验证集 6,429 个。
- **教师**在一代模拟器副本上从每个可选首张牌和目标开始，向后最多试到本回合第 5 张，每层保留最多 5 个后续状态，遇到选牌界面、回合切换或战斗结束停止。启发式评分考虑战斗胜负、预估失血、敌方剩余生命、姿态与增益。模拟分支可能受训练局的隐藏抽牌顺序影响。学生推理只看当前可见信息，训练分数也不能解释为胜率。
- **学生**根据牌、姿态、能量、敌人意图和血量学习候选动作的概率分布。首领战样本权重为 2。训练 24 轮，按验证集相对教师最优动作的平均分差选出第 21 轮，分差上限为 30。分差超过 3 的比例从 21.81% 降到 8.77%。
- **开发集选择**比较了两种混合权重。学生占 80% 时 119 局进入第二幕、5 局进入第三幕。由学生独立排序时分别为 130 局和 9 局。原模型为 88 局和 1 局。选定独立排序后，在 5,400,000,000 至 5,400,000,511 上做上表的独立评测。

## V6 训练看板

运行项目根目录的 `训练看板.cmd`，在左栏选择 [V6 训练](http://127.0.0.1:8765/#v6)。首版使用上面的观者模型和 512 局独立评测。页面中的「基础模型」指冻结的观者专项 EMA。「本地数据源」列出配套权重和评测目录。首版的 `fit.json` 汇总了排序权重中的最佳轮次、训练和验证局面数，以及从 `labels.npz` 验证集复算的基础模型分差。

「新建 V6 训练」会采集 512 局，重新训练排序网络 24 轮，再对两组模型各评测 512 局。看板每 10 秒更新采集、标注、训练和评测进度。后续训练沿用首版的固定评测种子以便比较，结果属于复测。每次结果单独保存到 `reports/search_training_v6/日期-时间/`，可以在页面上切换记录。首领战明细只在有重放核验报告时显示。

任务完成后自动结束。点击「停止本次训练」会在批次间退出，保留已写入的文件。当前排序训练不支持断点续训。

## 使用与复算

[下载 V6 模型包](https://github.com/temper-zhong/SpireRL/releases/download/v6-watcher-20261218/SpireRL-v6-watcher.zip) · [训练与评测脚本](../scripts/train_watcher_order.py) · [训练搜索](../spirerl/watcher_turn.py) · [出牌网络](../spirerl/watcher_order.py)

在新克隆的仓库里按[无头复现指南](headless.md)构建模拟器，然后在根目录执行以下命令，验证模型包并用 CPU 复测 8 个种子。脚本会核对基础模型 `ema.pt` 和排序器 `watcher_order.pt` 的配对关系与观测签名。只加载基础模型时不会启用排序。复测无需安装外部 SpireNet 训练源码。

```powershell
$archive = Join-Path $env:TEMP 'SpireRL-v6-watcher.zip'
Invoke-WebRequest 'https://github.com/temper-zhong/SpireRL/releases/download/v6-watcher-20261218/SpireRL-v6-watcher.zip' -OutFile $archive
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne '2f2febc5ecf79f4ca12e2c5a0ed63643ba1a7f3b4376124aca1de49a98c23341') { throw 'V6 checksum mismatch' }
Expand-Archive -LiteralPath $archive -DestinationPath .
.\.venv\Scripts\python.exe scripts/train_watcher_order.py --device cpu --order reports/spirenet_watcher_20261218/watcher_order.pt --output reports/v6_check --eval-seed 5400000000 --eval-games 8
```

结果见 `reports/v6_check/summary.json`。模型包在 `reports/watcher_order_holdout_20261218/` 中提供训练及评测种子、拟合指标、原始汇总和重放核验摘要。逐局训练轨迹和大体积教师标签保留在本地。

如已配置支持 CUDA 的 `.venv-cuda`，第一条命令复测全部 512 局，第二条重新训练并评估。每次运行请使用新的输出目录。重用已查看的开局只适合复测。

```powershell
& .venv-cuda/Scripts/python.exe -B -X utf8 -u scripts/train_watcher_order.py --order reports/spirenet_watcher_20261218/watcher_order.pt --output reports/watcher_repeat --eval-seed 5400000000 --eval-games 512
& .venv-cuda/Scripts/python.exe -B -X utf8 -u scripts/train_watcher_order.py --output reports/watcher_retrain --games 512 --epochs 24
```
