"""V4 intervention, supervision and independent evaluation."""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from scripts.headless_reward_ab import evaluate, summarize
from scripts.headless_search_fleet import SearchTeacher
from spirerl.rewards import baseline
from supervisor import atomic_json


def progress_reward(before, after, terminated, won, *, escaped=False):
    reward = baseline(before, after, terminated, won, escaped=escaped)
    cleared = ((before[:, 7] == 1) & (after[:, 7] == 0) & (after[:, 0] > 0)
               & ~np.asarray(escaped) & (~terminated | won.astype(bool)))
    # Room numbers are one-based in the native global block (ELITE=4, BOSS=7).
    return reward + cleared * (.15 + .45 * (before[:, 8] == 4) + 1.5 * (before[:, 8] == 7))


def measure(native, obs, masks, actions):
    def block(key):
        start, n, width = native.OBS_LAYOUT[key]
        return obs[:, start:start+n*width].reshape(len(obs), n, width)

    hand, monsters, player, q = map(block, ('hand', 'monsters', 'player', 'choices'))
    incoming = (monsters[..., 8] * monsters[..., 9]).sum(1)
    attack = np.isin(hand[..., 0], [native.CARD_IDS.index('Strike_'+c)+1 for c in ('B', 'P')])
    defend = np.isin(hand[..., 0], [native.CARD_IDS.index('Defend_'+c)+1 for c in ('B', 'P')])
    playable = masks[:, :50].reshape(-1, 10, 5).any(2)
    end = actions == native.ACT_END_TURN
    choice = (actions >= native.ACT_CHOOSE) & (actions < native.ACT_CONFIRM)
    chosen = q[np.arange(len(obs)), (actions-native.ACT_CHOOSE).clip(0, 63)]
    scry = (obs[:, 7] == 1) & (player[:, 0, 7] == 2) & (obs[:, 26] == 23)
    reward = ((obs[:, 6] == native.SCREEN_NAMES.index('REWARDS'))
              & ((q[..., 0] == native.CHOICE_KINDS.index('CARD')) & masks[:, 81:145]).any(1))
    flags = dict(end=end, end_strike=end & (playable & attack).any(1),
                 end_defend=end & (incoming > player[:, 0, 2]) & (playable & defend).any(1),
                 use=(actions >= 50) & (actions < 75), discard=(actions >= 75) & (actions < 80),
                 scry=scry, unpick=scry & choice & (chosen[:, 3] > 0),
                 take=choice & reward & (chosen[:, 0] == native.CHOICE_KINDS.index('CARD')),
                 skip=choice & reward & (chosen[:, 0] == native.CHOICE_KINDS.index('SKIP')))
    return Counter({key: int(flag.sum()) for key, flag in flags.items()})


class Coach(SearchTeacher):
    """Search replaces selected combat actions. Strategic coaching stays off-policy."""

    def __init__(self, native, trainer, settings, actor):
        super().__init__(native, trainer, progress_reward, {}, settings, rollout_policy=actor)
        self.planner.batch_leaves = getattr(actor, 'capacity', None) is not None
        self.native = native
        self.screens = {native.SCREEN_NAMES.index(k): k.lower() for k in
                        ('REWARDS', 'CARD_SELECT', 'MAP', 'TREASURE', 'REST', 'SHOP', 'BOSS_RELIC')}

    @torch.no_grad()
    def strategy_examples(self, batch):
        obs, legal = batch.observations, batch.action_masks
        select = np.flatnonzero(np.isin(obs[:, 6], list(self.screens)) & (legal[:, 81:145].sum(1) > 1))
        if not len(select):
            return []
        x = torch.as_tensor(obs[select], device=self.trainer.device)
        choices = torch.as_tensor(legal[select, 81:145], device=x.device)
        # Use the resource-aware teacher alone. Never label ties or replace
        # strategic actions in the actual PPO sampling distribution.
        scores = self.trainer.shared.strategy(x).masked_fill(~choices, -1e8)
        values, slots = scores.topk(2, dim=1)
        gap = (values[:, 0] - values[:, 1]).cpu().numpy()
        best = slots[:, 0].cpu().numpy() + 81
        return [(obs[i], legal[i], int(a), self.screens[int(obs[i, 6])])
                for i, a, diff in zip(select, best, gap) if diff >= .45]

    def teach_batch(self, batch):
        trainer = self.trainer
        strategic = self.strategy_examples(batch)
        meta = Counter('guide_' + screen for *_, screen in strategic)
        meta['strategy_examples'] = len(strategic)
        meta['search_examples'] = len(self.examples)
        meta['search_changes'] = sum(int(r[3]) for r in self.examples)
        examples = [(o, m, a, 1.5 if change else 1.) for o, m, a, change, _ in self.examples]
        if hasattr(self, 'practice_meta'):
            meta.update(self.practice_meta)
            count = meta['practice_examples']
            meta['search_examples'] -= count
            meta['search_changes'] -= meta['practice_changes']
            if count:
                examples[-count:] = [(o, m, a, 2. * w) for o, m, a, w in examples[-count:]]
        # Decay the influence of static heuristics as experience grows.
        support = .55 / (1. + trainer.total_updates / 2000)
        examples.extend((o, m, a, support) for o, m, a, _ in strategic)
        if not examples:
            return meta, 0.
        x, masks, actions, weights = [np.asarray(c) for c in zip(*examples)]
        device = trainer.device
        weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
        total = weights.new_zeros(())
        # The stored priors on searched states are from the frozen actor before
        # the intervention. KL anchors constrain supervised drift after PPO.
        priors = None
        if self.examples:
            priors = torch.as_tensor(np.stack([row[4] for row in self.examples]), device=device)
        rates = [group['lr'] for group in trainer.optimizer.param_groups]
        try:
            trainer.set_lr(self.settings['distill_lr'])
            trainer.optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(x), trainer.batch_size):
                part = slice(start, start+trainer.batch_size)
                legal = torch.as_tensor(masks[part], device=device, dtype=torch.bool)
                targets = torch.as_tensor(actions[part], device=device, dtype=torch.long)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=getattr(trainer, 'bf16', False)):
                    features = trainer.features(x[part])
                    logits = trainer.policy_head(features)
                logp = logits.float().masked_fill(~legal, -1e8).log_softmax(-1)
                cost = (F.nll_loss(logp, targets, reduction='none') * weights[part]).sum()
                if start < len(self.examples):
                    prior = priors[part].float()
                    prior = prior.masked_fill(~legal[:len(prior)], -1e8).softmax(-1)
                    cost = cost + self.settings['anchor_weight'] * F.kl_div(logp[:len(prior)], prior, reduction='sum')
                loss = cost / len(x)
                loss.backward()
                total.add_(loss.detach())
            params = [*trainer.shared.parameters(), *trainer.policy_head.parameters()]
            torch.nn.utils.clip_grad_norm_(params, trainer.max_grad_norm, error_if_nonfinite=True)
            trainer.optimizer.step()
            return meta, total.item()
        finally:
            for group, rate in zip(trainer.optimizer.param_groups, rates, strict=True):
                group['lr'] = rate


def panel(native, trainer, folder, role, games, seeds):
    """No search or distillation, same seeds throughout. Does not advance training RNG."""
    actions = Counter()
    def track(obs, legal, selected, scores):
        actions.update(measure(native, obs, legal, selected))

    config = dict(ascension=0, act4_heart=False, character=role)
    # Keep the simulator's own actions and encounter log for exact offline
    # replay. The compact checkpoint and the dashboard still get only totals.
    episodes = []
    rows = evaluate(native, config, trainer, seeds, multiselect_guard=True, on_decisions=track,
                    on_episode=episodes.append)
    result = dict(attempted=games, update=trainer.total_updates, **summarize(rows),
                  act3_reached=sum(r['act'] >= 3 for r in rows), actions=actions)
    atomic_json(folder / 'evaluations' / f'{trainer.total_updates:08}.json',
                dict(result, rows=rows, episodes=sorted(episodes, key=lambda e: e['slot'])))
    return result
