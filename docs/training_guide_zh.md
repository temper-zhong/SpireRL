# 原版游戏实况训练与评估

[项目首页](../README.zh-CN.md) · [无头模拟器](headless.md) · [研究记录](research.zh-CN.md)

实况实验用 CommunicationMod 接收游戏状态并发送合法指令。游戏本体执行战斗和事件，网络依据可见状态选择动作。实况协议提供的状态、动作和随机性与模拟器有差异，两个后端分别保存权重和成绩。

## 准备隔离环境

1. 在 Windows 上安装《杀戮尖塔》一代并启动一次以生成偏好设置。通过 Steam 创意工坊安装 ModTheSpire 和 BaseMod。
2. 将仓库放在无空格、仅含 ASCII 字符的路径下。默认从 Windows 的 Program Files (x86) 下查找 Steam。使用其他游戏库时，在仓库根目录新建以下 `project.local.json` 并填入本机路径。这个文件由 Git 忽略。创意工坊目录应包含 `1605060445` 和 `1605833019`。

```json
{
  "game_directory": "D:/SteamLibrary/steamapps/common/SlayTheSpire",
  "workshop_directory": "D:/SteamLibrary/steamapps/workshop/content/646570"
}
```

在项目根目录执行以下命令。安装程序先准备铁甲战士环境，复制游戏文件至本地 `runtime/game/`，校验原版 CommunicationMod，安装 Python 依赖并生成环境报告。

```powershell
python scripts/setup_runtime.py
.\.venv\Scripts\python.exe spire.py status
```

其他角色需要先按[通信补丁说明](../mods/README.md)构建多角色 JAR。再为所需角色各执行一次安装。下例部署故障机器人，静默猎手和观者分别使用 `THE_SILENT`、`WATCHER`。

```powershell
.\.venv\Scripts\python.exe scripts/setup_runtime.py --character DEFECT --skip-install
.\.venv\Scripts\python.exe spire.py --worker-root characters/defect status
```

角色目录见 [fleet.json](../fleet.json)。各角色共用根目录的 Python 入口，分别保存运行环境、存档、日志和模型。请在该角色停止运行后再更新环境。

## 检查训练链路

在新环境中先用规则策略检查协议，再用两局示范做行为克隆、两局在线交互做 PPO 更新。每条命令结束后再执行下一条。

```powershell
.\.venv\Scripts\python.exe spire.py baseline --games 2
.\.venv\Scripts\python.exe spire.py train --bc-games 2 --ppo-games 2
.\.venv\Scripts\python.exe spire.py status
```

检查 `artifacts/` 下的状态、`logs/` 下的游戏日志以及 `checkpoints/policy.pt`。这几局只能验证指令、采样、优化和权重保存。验证策略能力时应在独立的固定种子上对照规则策略，并同时报告楼层、到达第二幕的比例、通关和截断。

## 检验模拟器策略迁移

用 [evaluate_headless_live.py](../scripts/evaluate_headless_live.py) 将已训练的无头策略接入实况，具体命令见[实况迁移](headless.md#原版实况迁移)。记录模型哈希、数值种子、游戏返回的种子、无法映射的指令和缺失观测。比较两种后端时，保持角色、进阶、开局条件和种子一致，单独披露协议失败的局数。
