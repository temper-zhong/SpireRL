# Reproducing the experiments

[SpireRL](../README.md) · [Research notes](research.md) · [简体中文](headless.md)

The published aggregates are sufficient to regenerate the plots and paired statistics. A fresh training run requires the Windows simulator. Historical weights, raw trajectories and game files are not distributed, so exact replay of the original policies is unavailable.

## 1. Recompute the published results

Run these commands at the repository root with Python 3.10+ and NumPy. No simulator, GPU or game is needed.

```sh
python -m pip install numpy
python scripts/plot_results.py
python scripts/analyze_batching.py
```

| Input | How to check the result |
| --- | --- |
| [checkpoints.json](experiments/checkpoints.json) | Each row follows `columns`. Training counts are cumulative. Evaluation counts describe that checkpoint only. Each character's panel lists the first seed and number of consecutive seeds. Divide `eval_act2` by that number. Defect A at the last checkpoint gives 2,393 / 10,000 = 23.93%. |
| [teacher_batching.json](experiments/teacher_batching.json) | Each entry identifies the starting checkpoint by SHA-256. `delta_counts` counts matched floor differences (group of four minus single). The script validates the pair count and mean difference before resampling within characters. |

The plotting script writes [learning.svg](experiments/learning.svg) and [act2.svg](experiments/act2.svg). The analysis prints a 21.3% reduction in rollout time and a mean change of +0.3555 floors across 256 pairs. The 95% percentile interval spans zero. The histogram preserves the paired differences but cannot reconstruct individual trajectories.

## 2. Build the CPU simulator

Use a fresh checkout, Git, PowerShell and a 64-bit Windows Python installation with development headers. The reference environment used Python 3.14.6 and NumPy 2.4.6. Run the commands from the repository root. The [setup script](../scripts/setup_runtime.py) fetches the pinned AscensionAI dependency and applies the [local patch](../scripts/ascensionai.patch). The `--upstream-only` option skips Steam and live game setup.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_runtime.py --upstream-only
git clone --recurse-submodules https://github.com/bpblakely/sts_lightspeed.git runtime/sts_lightspeed
git -C runtime/sts_lightspeed checkout 482b3ef29c93746ada7d6fd0fd16885d7cc30b1f
git -C runtime/sts_lightspeed submodule update --init --recursive
.\.venv\Scripts\python.exe -m pip install --target runtime/headless-tools/python cmake==4.5.1 ninja==1.13.2 pybind11==3.1.0
```

Extract the [LLVM-MinGW 20261117 Windows x64 UCRT archive](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117) under `runtime/headless-tools/`. Check that `llvm-mingw-20261117-ucrt-x86_64/bin/clang++.exe` is present there. Build the simulator and feature extension, then check the observation and action schema.

```powershell
.\scripts\build_headless.ps1
.\.venv\Scripts\python.exe headless.py check --encoder structured-v2
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

Expect four characters, 1,761 observation features and 146 action slots. CUDA-specific tests can skip on CPU.

## Watcher V6

After step 2, run the following from a fresh repository root. This example verifies the [release archive](https://github.com/temper-zhong/SpireRL/releases/tag/v6-watcher-20261218) before extraction. It evaluates the frozen Watcher policy with and without card ordering. No V5 checkpoints or external SpireNet training sources are needed for this evaluation.

```powershell
$archive = Join-Path $env:TEMP 'SpireRL-v6-watcher.zip'
Invoke-WebRequest 'https://github.com/temper-zhong/SpireRL/releases/download/v6-watcher-20261218/SpireRL-v6-watcher.zip' -OutFile $archive
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne '2f2febc5ecf79f4ca12e2c5a0ed63643ba1a7f3b4376124aca1de49a98c23341') { throw 'V6 checksum mismatch' }
Expand-Archive -LiteralPath $archive -DestinationPath .
.\.venv\Scripts\python.exe scripts/train_watcher_order.py --device cpu --order reports/spirenet_watcher_20261218/watcher_order.pt --output reports/v6_check --eval-seed 5400000000 --eval-games 8
```

Inspect `reports/v6_check/summary.json`. The eight seeds are a smoke test. To repeat the 512-start panel, use `--eval-games 512` and a new output directory. The reference results, seed lists and weight hashes are in `reports/watcher_order_holdout_20261218/`. A rerun of these seeds is not an independent test. Training trajectories and optimizer snapshots are excluded.

## 3. Run small controlled comparisons

**Encoders.** Train fresh `legacy` and `structured-v1` policies on Defect. Both receive 2,048 decisions, the same training seed schedule and the same eight evaluation seeds. This checks the pipeline. The sample is too small for a performance claim.

```powershell
.\.venv\Scripts\python.exe scripts/headless_encoder_ab.py --character DEFECT --decisions 2048 --eval-games 8 --seed 50000000
```

Inspect `characters/defect/reports/headless_encoder_ab_*/summary.json` for `phase: complete`, per-seed outcomes and the paired comparison.

**Rewards.** In a fresh checkout, take one PPO update to create an Ironclad checkpoint. The first command resumes and updates any existing checkpoint at the same path. The second command snapshots it and runs two separate reward arms with matching initial weights, optimizer state, decision budgets and seeds.

```powershell
.\.venv\Scripts\python.exe headless.py run . --encoder structured-v1 --updates 1 --eval-every 0
.\.venv\Scripts\python.exe scripts/headless_reward_ab.py --character IRONCLAD --checkpoint checkpoints/policy_headless_structured.pt --updates 1 --repeats 1 --eval-games 8
```

Inspect `reports/headless_reward_ab_*/summary.json` for the checkpoint hash, shared evaluation panel and `B_minus_A_floor`. This small trial uses the current reward code. The [historical study](research.md) used older policies, a different training budget and an earlier treatment of combat escapes.

For a new study, record the Git revision, device, encoder, checkpoint hash, optimizer settings, training and evaluation seeds, decision budget and truncations. Repeat across training seeds before comparing policies. [Live validation](training_guide_zh.md) additionally needs the original game and mods.
