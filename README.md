# <img src="dashboard/spire.svg" alt="" width="34" /> SpireRL

**Reinforcement learning and search for Slay the Spire**

English · [简体中文](README.zh-CN.md)　|　[Experiments](docs/research.md) · [Reproduction](docs/reproduce.md) · [Changelog](CHANGELOG.md)

How much does a policy learn from a reward that favors short-term combat survival? Can it learn from lookahead without paying for search at evaluation time? SpireRL studies these questions with **masked PPO** across all four characters in *Slay the Spire*, at Ascension 0 with Act III as the objective.

## V6 · Watcher card ordering

[Download V6 for Watcher](https://github.com/temper-zhong/SpireRL/releases/tag/v6-watcher-20261218) · [Run the model](docs/reproduce.md#watcher-v6) · [Experiment details in Chinese](docs/watcher-order.zh-CN.md)

V6 keeps the base policy frozen and trains a second network to rank playable cards and targets. On 512 paired starts without search, **232 games reached Act II**, compared with 147 for the base policy. Mean final floor rose from 17.59 to 20.72. Neither policy cleared Act III. The archive includes both required weights, seed lists and evaluation summaries.

## Earlier experiments

![Mean final floor across 19 fixed-seed evaluations. The four baselines all finish above their first checkpoint, with substantial fluctuations.](docs/experiments/learning.svg)

The first study tracked six training runs at 19 checkpoints each. The plot shows the four baseline policies. Each point is the mean final floor of greedy play on the same character-specific evaluation seeds. The two additional runs test an alternative reward on Defect and Watcher.

- **Progress and wins diverged.** Defect reached Act II in 23.93% of its final baseline evaluations, up from 9.89% at the first checkpoint. Across all six final policies, **0 of 42,000 evaluation games** cleared Act III. Two earlier checkpoints each recorded one evaluation win.
- **Reward shaping had mixed effects.** On Defect, combat shaping lowered the final Act II rate from 23.93% to 16.02%, while Act III counts went from 4 to 6 in 10,000 games. Rare outcomes and a single training run per condition limit the conclusion.
- **Batching reduced rollout time.** In a separate matched study, grouping four search queries reduced mean rollout time by **21.3%**. The paired change in final floor was +0.36, with a 95% bootstrap interval of −0.57 to +1.29 across evaluation seeds.

[See the character comparison, reward table and limitations →](docs/research.md)

## How it works

| Component | Design |
| --- | --- |
| [Policy](spirerl/policy.py) | Encode cards, relics, enemies and choices as entities. Preserve action slots and mask illegal actions. The attention variant separates actor and critic networks. |
| [Learning](headless.py) | Collect parallel trajectories, distinguish truncation from termination and optimize a [clipped PPO objective](spirerl/ppo.py). |
| [Search teacher](spirerl/traversal.py) | Simulate candidate actions in selected combat states. Distill the chosen actions into the policy head while constraining drift from the rollout policy. |
| [Transfer](spirerl/live.py) | Translate visible CommunicationMod states and legal commands for live evaluation. Simulator and live results are reported separately. |

## Reproduce the analysis

With Python and NumPy, regenerate both figures and the paired bootstrap estimate from the [published aggregates](docs/experiments/). This path requires no game installation, model weights or GPU.

```sh
git clone https://github.com/temper-zhong/SpireRL.git
cd SpireRL
python -m pip install numpy
python scripts/plot_results.py
python scripts/analyze_batching.py
```

To train a small experiment, follow the [Windows setup](docs/reproduce.md) and then compare two encoders on the same eight evaluation seeds.

```powershell
.\.venv\Scripts\python.exe scripts/headless_encoder_ab.py --character DEFECT --decisions 2048 --eval-games 8 --seed 50000000
```

This smoke test uses fresh weights. Historical checkpoints and raw trajectories are excluded, so the original training runs cannot be replayed exactly from this repository.

SpireRL builds on [AscensionAI](https://github.com/JustinoChan/AscensionAI), [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) and [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod). See [third-party dependencies and local modifications](THIRD_PARTY.md).
