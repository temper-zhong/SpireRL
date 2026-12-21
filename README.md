# <img src="dashboard/spire.svg" alt="" width="34" /> SpireRL

**Reinforcement learning and search for Slay the Spire**

English · [简体中文](README.zh-CN.md)　|　[Experiments](docs/research.md) · [Reproduction](docs/reproduce.md) · [Changelog](CHANGELOG.md)

SpireRL trains agents to defeat the Act III boss in *Slay the Spire* at Ascension 0. The agents use **masked PPO** to choose among legal actions. The current experiment asks whether one policy can learn all four characters and reach later acts more often on standard starts.

## V6 · One policy for four characters

**32 of 256 standard starts reached Act III** after 80,000 games of training with varied openings, up from 14 on the same seeds after 20,000 games. At the 80,000-game checkpoint, 194 runs reached Act II and none defeated the Act III boss.

The shared policy continues from checkpoint B1. Of the 460,000 planned training games, about 60% use standard starts. The other games offer five extra card rewards (15%), a smaller starting deck (15%), or a choice of three to five starter cards to upgrade (10%).

![Mean final floor during training for all four characters. The opening curriculum begins after 11,413 games per character.](docs/experiments/shared-openings.svg)

The dashed line marks **11,413 games per character** across the original run (10,000), experiment A (913) and B1 (500). The curve ends at the December 21, 2026 checkpoint, after another 20,000 games per character. The 20-batch average resets at the line so the two opening distributions stay separate.

### Standard starts after 80,000 curriculum games

Every 20,000 training games across all four characters, we evaluate the policy using an exponential moving average (EMA) of the weights. It plays greedily on the same 64 standard starts per character. Validation games do not count toward the training budget.

| Character | Mean final floor | Reached Act II | Reached Act III |
| --- | ---: | ---: | ---: |
| Ironclad | 29.13 | 53 / 64 | 9 / 64 |
| Silent | 26.36 | 51 / 64 | 8 / 64 |
| Defect | 32.02 | 58 / 64 | 13 / 64 |
| Watcher | 21.13 | 32 / 64 | 2 / 64 |
| **All four** | **27.16** | **194 / 256** | **32 / 256** |

Both checkpoints come from one training run. Without a parallel run using only standard starts, we cannot separate the effect of varied openings from the effect of additional training.

## Released model · V6 Watcher card ordering

[Download V6 for Watcher](https://github.com/temper-zhong/SpireRL/releases/tag/v6-watcher-20261218) · [Run the model](docs/reproduce.md#watcher-v6) · [Experiment details in Chinese](docs/watcher-order.zh-CN.md)

This separate Watcher experiment freezes the base policy and trains a second network to rank playable cards and targets. On 512 paired starts without search, **232 games reached Act II**, compared with 147 for the base policy. Mean final floor rose from 17.59 to 20.72. Neither policy cleared Act III. The archive includes both Watcher weights, seed lists and evaluation summaries. The shared policy is still in training.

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

With Python and NumPy, regenerate the two earlier baseline figures and the paired bootstrap estimate from the [published aggregates](docs/experiments/). The V6 training chart above is a snapshot from local logs. The commands below require no game installation, model weights or GPU.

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
