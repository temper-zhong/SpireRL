"""Adapt sts_env frames to the released SpireNet v2.2 rollout store and learner."""
# ruff: noqa: E402 -- register the local v2.2 package under its own import name first.
from copy import deepcopy
import importlib.util
import json
import sys

import numpy as np
import torch
from torch import nn

from headless import MAX_EPISODE_STEPS, ROOT
from spirerl.multiselect import GuardedEnv
from spirerl.rewards import smoke_bomb_uses


SOURCE = ROOT / 'external/spirenet-v2.2/py'
CONFIG = SOURCE / 'configs/runs/S39-defect-4m.json'


def _load_package():
    # The project's CLI is also named spire.py. Never shadow it on sys.path.
    path = SOURCE / 'spire/__init__.py'
    if not path.is_file():
        raise ImportError(f'Extract SpireNet v2.2 under {SOURCE.parent}')
    spec = importlib.util.spec_from_file_location('_spirenet_v22', path)
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)


# The external package name must be installed before these relative dependencies load.
if '_spirenet_v22' not in sys.modules:
    _load_package()

from _spirenet_v22.distributions import exploration_table, legal_uniform_log_probs
from _spirenet_v22.learner import Learner, PPOConfig
from _spirenet_v22.rewards import Facts, RewardConfig, RoomIds
from _spirenet_v22.rollout import RolloutConfig, RolloutStore
from _spirenet_v22.schema import Kind, MsgType, Result, TerminalReason
from _spirenet_v22.train import build


class Model(nn.Module):
    """Keep the STS1 encoder, action slots and initial weights for paired evaluation."""

    def __init__(self, trainer):
        super().__init__()
        self.shared = trainer.shared
        self.policy_head = trainer.policy_head
        self.value_head = trainer.value_head

    def forward(self, batch):
        f = self.shared(batch['obs'])
        aux = self.value_head.auxiliary(f.state)
        return dict(logits=self.policy_head(f).masked_fill(~batch['legal'], -torch.inf),
                    value=self.value_head(f).squeeze(-1), pwin_logit=aux[:, 0],
                    floors_pred=aux[:, 4].sigmoid(), hp_pred=aux[:, 5].sigmoid())


class Samples:
    @staticmethod
    def collate(samples):
        obs, masks = zip(*samples)
        return dict(obs=torch.from_numpy(np.stack(obs)), legal=torch.from_numpy(np.stack(masks)))


def learner_for(trainer, minibatch=8192, micro_batch=128):
    source = json.loads(CONFIG.read_bytes())
    # STS1 enumerates actions directly, without the host's choice/target grouping.
    ppo = build(PPOConfig, dict(source['ppo'], minibatch=minibatch, micro_batch=micro_batch,
                                exploration_choice_uniform=False))
    opts = source['learner']
    return Learner(deepcopy(Model(trainer)), Samples(), ppo, device=trainer.device, fast=False,
                   acting_weights='ema', confident_keep=opts['confident_keep'],
                   confident_tau=opts['confident_tau'], confident_exempt_kinds=opts['confident_exempt_kinds'])


class Frames:
    """Translate public decisions and derive kill counters before the environment resets."""

    def __init__(self, native):
        self.native = native
        self.rooms = RoomIds(*(native.ROOM_NAMES.index(k) + 1 for k in ('ELITE', 'BOSS')))
        self.kinds = np.array([Kind.NONE, Kind.EVENT, Kind.REWARD, Kind.REWARD, Kind.CARD_SELECT,
                               Kind.MAP, Kind.TREASURE, Kind.REST, Kind.SHOP, Kind.COMBAT])
        if tuple(native.SCREEN_NAMES) != ('INVALID', 'EVENT', 'REWARDS', 'BOSS_RELIC', 'CARD_SELECT',
                                          'MAP', 'TREASURE', 'REST', 'SHOP', 'BATTLE'):
            raise ValueError('Unknown STS1 screen layout')
        self.choices, self.count, self.stride = native.OBS_LAYOUT['choices']
        self.card = native.CHOICE_KINDS.index('CARD')
        self.input_state = native.OBS_LAYOUT['player'][0] + 7

    def classify(self, obs, legal):
        kinds = self.kinds[obs[:, 6].astype(int)]
        choices = obs[:, self.choices:self.choices + self.count * self.stride:self.stride]
        cards = (choices == self.card) & legal[:, self.native.ACT_CHOOSE:self.native.ACT_CONFIRM]
        kinds[(obs[:, 6] == 2) & cards.any(1)] = Kind.CARD_REWARD
        kinds[(obs[:, 7] == 1) & (obs[:, self.input_state] == 2)] = Kind.CARD_SELECT
        if (kinds == Kind.NONE).any():
            raise ValueError('Invalid decision frame')
        return kinds

    def kills(self, before, after, actions, lost, won):
        escaped = smoke_bomb_uses(self.native, before, actions)
        ended = (after[:, 7] == 0) | (after[:, 3] != before[:, 3]) | won
        cleared = (before[:, 7] == 1) & ended & ~lost & ~escaped
        return np.column_stack([cleared & (before[:, 8] == room)
                                for room in (self.rooms.elite, self.rooms.boss)])

    @staticmethod
    def facts(row, counts, kind, n_actions, *, reason=TerminalReason.NONE):
        terminal = reason != TerminalReason.NONE
        result = Result.WIN if reason == TerminalReason.WIN else Result.LOSS
        return Facts(MsgType.TERMINAL if terminal else MsgType.OBS, result if terminal else Result.IN_PROGRESS,
                     int(kind), int(row[3]), int(row[8]), bool(row[7]),
                     min(1., max(0., float(row[0]) / max(1., float(row[1])))), int(n_actions),
                     False, int(counts[0]), int(counts[1]), reason)

    def store(self, sink):
        source = json.loads(CONFIG.read_bytes())
        # One whole STS1 episode fits in memory. Do not force-release unlabeled segments.
        return RolloutStore(sink, self.rooms, rewards=RewardConfig(**source['rewards']),
                            config=RolloutConfig(**dict(source['rollout'], max_pending_steps=MAX_EPISODE_STEPS)))


@torch.no_grad()
def sample(policy, obs, legal, epsilon):
    f = policy.features(obs)
    logits = policy.policy_head(f).float().cpu()
    values = policy.value_head(f).float().flatten().cpu().numpy()
    mask = torch.from_numpy(legal)
    if not mask.any(1).all() or not torch.isfinite(logits[mask]).all() or not np.isfinite(values).all():
        raise RuntimeError('Missing legal action or nonfinite behavior policy')
    logp = legal_uniform_log_probs(logits.masked_fill(~mask, -torch.inf), epsilon)
    # Upstream returns zero logp on padding so that reductions stay finite.
    selected = torch.multinomial(logp.exp().masked_fill(~mask, 0.), 1)
    return selected.flatten().numpy(), logp.gather(1, selected).flatten().numpy(), values


def collect(native, policy, role, first_seed, games, slots, version, cfg):
    """Collect a finite batch with one immutable behavior policy and no search intervention."""
    size = min(slots, games)
    env = GuardedEnv(native, native.VecEnv(size, 0, threads=1, max_steps=MAX_EPISODE_STEPS,
                                         final_act=False, record=True, characters=role),
                     fixed_discard_adjustment_limit=5 if role == 'THE_SILENT' else None)
    env.reset(list(range(first_seed, first_seed + size)))
    frames = Frames(native)
    segments, rows = [], []
    store = frames.store(segments.append)
    eps = torch.from_numpy(exploration_table(cfg.exploration_by_kind))
    counts = np.zeros((size, 2), dtype=int)
    active = np.ones(size, bool)
    remaining = games - size
    character = native.OBS_LAYOUT['class'][0]
    while active.any():
        slots_now = np.flatnonzero(active)
        obs = env.obs[slots_now]
        legal = env.mask[slots_now].astype(bool)
        seeds = env.seed[slots_now]
        kinds = frames.classify(obs, legal)
        chosen, logp, values = sample(policy, obs, legal, eps[kinds])
        actions = np.full(size, -1, np.int32)
        actions[slots_now] = chosen
        for j, i in enumerate(slots_now):
            if not store.in_episode(i):
                store.begin_episode(i, [int(obs[j, character])], seed_id=int(seeds[j]))
            facts = frames.facts(obs[j], counts[i], kinds[j], legal[j].sum())
            store.add_step(i, facts, (obs[j], legal[j]), chosen[j], logp[j], values[j], version)
        parked = size - len(slots_now)
        if env.step(actions, expected_invalid=parked) != parked:
            raise RuntimeError('Rejected STS1 action')
        terminal = env.terminated[slots_now].astype(bool)
        won = env.won[slots_now].astype(bool)
        truncated = env.truncated[slots_now].astype(bool)
        finished = terminal | truncated
        after = env.obs[slots_now, :9]
        after[finished] = env.final_obs[slots_now[finished], :9]
        counts[slots_now] += frames.kills(obs, after, chosen, terminal & ~won, won)
        for j in np.flatnonzero(finished):
            i = slots_now[j]
            reason = (TerminalReason.DECISION_CAP if truncated[j] else
                      TerminalReason.WIN if won[j] else TerminalReason.DEATH)
            store.end_episode(i, frames.facts(after[j], counts[i], Kind.TERMINAL, 0, reason=reason))
            counts[i] = 0
            if remaining:
                remaining -= 1
            else:
                active[i] = False
        if finished.any():
            for game in env.pop_episodes():
                rows.append({k: game[k] for k in ('seed', 'steps', 'floor', 'act', 'won', 'truncated')})
    by_seed = {r['seed']: r for r in rows}
    cursor = dict.fromkeys(by_seed, 0)
    for seg in segments:
        seed = seg.meta.seed_id
        if (cursor[seed] != seg.start or not seg.win_mask.all()
                or not (seg.win == bool(by_seed[seed]['won'])).all()):
            raise RuntimeError('Incomplete episode or inconsistent win label')
        cursor[seed] += len(seg)
    if len(rows) != games or len(by_seed) != games or store.stats.forced_releases or any(
            cursor[seed] != game['steps'] for seed, game in by_seed.items()):
        raise RuntimeError('Incomplete STS1 batch')
    return segments, rows
