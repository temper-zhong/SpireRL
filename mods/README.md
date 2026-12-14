# 本地构建多角色通信补丁

仓库保留 `PatchBridge.java` 和 `bridge_patch.json`，不上传编译后的 JAR。铁甲战士使用原版 CommunicationMod；其他角色使用增加可见卡牌数值、姿态与充能球槽位的补丁版。补丁不改变游戏规则。

前提：拥有游戏及所需 Mod，已按[实况指南](../docs/training_guide_zh.md)配置本机路径并运行 `scripts/setup_runtime.py`，且安装了可编译 Java 8 字节码的 JDK（`javac` 在 PATH 中）。

在项目根目录的 PowerShell 中执行：

```powershell
$ErrorActionPreference = 'Stop'
$source = 'runtime/game/mods/CommunicationMod.jar'
$expected = '12b99249eccfd5245ddb0b6b7575e1a1dfba0ce0ed6fad5bd5bbd4a303897ef5'
if ((Get-FileHash $source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
    throw 'Expected the original CommunicationMod v1.2.1; do not patch an already patched JAR.'
}
New-Item -ItemType Directory -Force 'artifacts/bridge-build' | Out-Null
javac -source 8 -target 8 -cp 'runtime/game/ModTheSpire.jar' -d 'artifacts/bridge-build' 'mods/PatchBridge.java'
if ($LASTEXITCODE -ne 0) { throw 'Patch compilation failed.' }
& 'runtime/game/jre/bin/java.exe' -cp 'artifacts/bridge-build;runtime/game/ModTheSpire.jar' PatchBridge $source 'runtime/game/desktop-1.0.jar' 'mods/CommunicationMod-multicharacter.jar'
if ($LASTEXITCODE -ne 0) { throw 'Patch generation failed.' }
```

输出为 `mods/CommunicationMod-multicharacter.jar`，已加入 Git 忽略规则。JAR 的归档时间戳会影响文件哈希，重新构建后应记录实际 SHA256，不能假定与历史 `patched_sha256` 逐字节一致。

确认对应角色训练已停止，再运行 `.\.venv\Scripts\python.exe scripts/setup_runtime.py --character DEFECT --skip-install`。脚本将输出复制到该角色的 `runtime/game/mods/CommunicationMod.jar`。其他角色见[实况指南](../docs/training_guide_zh.md)。不要覆盖原始 Steam 安装或打包发布游戏资源。
