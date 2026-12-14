# What changed when we changed the reward?

[SpireRL](../README.md) · [简体中文](research.zh-CN.md) · [Reproduce the analysis](reproduce.md)

The baseline reward produced higher mean final floors for both characters in the reward comparison. It also produced more Act II arrivals. **The ranking did not hold for every outcome.** Defect reached Act III four times with the baseline and six times with the alternative. The small counts make it difficult to distinguish a real effect from variation between runs.

## 1. Reward comparison

All six policies trained in the headless simulator at Ascension 0 with Act IV disabled. Four used the baseline. Defect and Watcher also trained with a second reward. Each pair started from a shared character checkpoint. Each arm accumulated one million training attempts, including truncations at 4,000 steps. Episode lengths differ, so the arms consumed different numbers of decisions.

| Reward | Progress and combat | Terminal signal |
| --- | --- | --- |
| A · Baseline | Floor and act changes, clipped HP change, combat completion and a small per-step cost | +25 for a win, −6 for a loss |
| B · Combat shaping | Floor progress, HP loss in combat, remaining HP fraction on combat completion, elite and boss bonuses | Wins scale with remaining HP. Losses depend on final floor. |

The two [reward functions](../spirerl/rewards.py) change several terms together. This comparison cannot isolate the effect of any single term. The current implementation also corrects the combat bonus for smoke-bomb escapes, a fix introduced after this historical run.

### Final checkpoint

![Act II reach rates by character and reward. Baseline rates are 7.90% for Ironclad, 5.60% for Silent, 23.93% for Defect and 1.97% for Watcher.](experiments/act2.svg)

| Character | Reward | Training decisions | Evaluation games | Mean floor | Act II | Act III | Truncated | Wins |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ironclad | A | 229.2M | 1,000 | 14.48 | 79 | 0 | 6 | 0 |
| Silent | A | 419.3M | 1,000 | 13.46 | 56 | 0 | 14 | 0 |
| Defect | A | 211.6M | 10,000 | 15.89 | 2,393 | 4 | 0 | 0 |
| Defect | B | 207.8M | 10,000 | 13.90 | 1,602 | 6 | 0 | 0 |
| Watcher | A | 307.3M | 10,000 | 10.90 | 197 | 0 | 167 | 0 |
| Watcher | B | 287.1M | 10,000 | 8.74 | 15 | 0 | 187 | 0 |

Act II and III counts include all games reaching at least that act. The denominator includes truncated episodes. Mean final floor includes the last recorded floor of those episodes. The different seed panels and character mechanics make within-character comparisons the most informative.

### Learning over 19 checkpoints

![Baseline mean final floor against cumulative training attempts](experiments/learning.svg)

We evaluated each arm from approximately 100,000 to 1,000,000 attempts in increments of about 50,000. Each evaluation used the highest-scoring legal action without search. Each character reused its own contiguous panel of seeds beginning at 20,000,000 for Ironclad, 21,000,000 for Silent, 22,000,000 for Defect and 23,000,000 for Watcher. Both reward arms of a character used the same panel.

- **Training** produced 5,929,607 natural endings and 70,393 truncations. Defect A and B each won twice during training.
- **Evaluation** produced one win for Defect B at checkpoint 7 and one for Defect A at checkpoint 8. At checkpoint 19, the six policies won 0 of 42,000 games. This count includes repeated seeds across A/B pairs.
- **Interpretation** is limited by one training run per arm and repeated inspection of the same evaluation panels. The 19 checkpoints are correlated. A stronger test would match decision budgets, repeat each condition across independent training seeds and reserve a final unseen panel.

[Aggregate results for all 114 evaluations](experiments/checkpoints.json) · [Plotting code](../scripts/plot_results.py)

## 2. Does batching the search teacher help?

This separate experiment used four attention-based policies with online distillation. Each pair shared starting weights, optimizer state, training seed and evaluation seeds. Ironclad, Silent and Defect used reward A. Watcher used B. We compared a teacher that considers one position every two vector steps with one that considers up to four positions every eight steps. Both have a budget of 32 opportunities per rollout. Changing the grouping changes when the teacher intervenes and can change the trajectory.

Each arm ran 128 updates per character, using 32 environments × 64 steps per update. That gives 1,048,576 decisions across four characters per condition. Evaluation used 64 matched standard starts per character, greedy play and no search teacher.

| Metric | Single position | Group of four |
| --- | ---: | ---: |
| Mean rollout time including search | 541.3 ms | 425.8 ms |
| Mean search time within rollout | 239.2 ms | 125.5 ms |
| Mean final floor | 20.336 | 20.691 |
| Reached Act II / III | 112 / 8 | 119 / 6 |
| Wins / truncations | 0 / 0 | 0 / 0 |

Rollout time fell by 21.3% on the test system with CPU sampling and RTX 4060 updates. This timing excludes PPO updates. Of 256 paired games, the grouped policy finished higher in 85, lower in 77 and tied in 94. Its mean difference was **+0.36 floors**. The 95% percentile interval was **[−0.57, +1.29]**, based on 20,000 paired bootstrap resamples within characters, using RNG seed 42. The interval reflects evaluation-seed variation for these trained policies. It does not cover variation from retraining.

The experiment supports a local sampling speedup. It leaves the effect on win rate unresolved. Simulator search can clone hidden random state, while the live bridge receives a subset of the game state. Transfer performance requires separate, matched live trials.

[Aggregate timings and paired differences](experiments/teacher_batching.json) · [Statistical analysis](../scripts/analyze_batching.py) · [Search teacher](../scripts/headless_search_fleet.py)
