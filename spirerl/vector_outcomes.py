"""Budgeted v3 rollouts, with one outcome trace per simulator slot."""
from collections import deque
from hashlib import sha256

import numpy as np

from external.AscensionAI.scripts.ppo_model import GameBuffer
from headless import MAX_EPISODE_STEPS
from spirerl.multiselect import GuardedEnv
from spirerl.outcomes import OutcomeTrace
from spirerl.rewards import smoke_bomb_uses


def prefix(obs, actions, settlement):
    b = GameBuffer()
    b.observations = obs
    b.actions = actions
    b.settlement = settlement
    return b


class BudgetEnv:
    """Finish every started game. Never train against an auto-reset or parked slot."""

    def __init__(self, native, role, seeds, remaining, history, resume=None, *, milestones=False, v5=False):
        self.native = native
        self.size = len(seeds)
        self.history = history
        self.raw = native.VecEnv(self.size, 0, threads=1, max_steps=MAX_EPISODE_STEPS,
                                 final_act=False, record=True, characters=role)
        self.raw.reset(seeds)
        self.guard = GuardedEnv(native, self.raw, fixed_discard_adjustment_limit=5 if role == 'THE_SILENT' else None)
        spire = (native.OBS_LAYOUT['player'][0] + 4, native.ROOM_NAMES.index('BOSS') + 1) if v5 else None
        self.traces = [OutcomeTrace(milestones=milestones, spire=spire) for _ in seeds]
        self.live = np.zeros(self.size, bool)
        self.lengths = np.zeros(self.size, np.int64)
        if resume:
            self.restore(resume)
        self.available = remaining - int(self.live.sum())
        if self.available < 0:
            raise ValueError('More unfinished games than remaining budget')

    def __getattr__(self, name):
        return getattr(self.guard, name)

    @property
    def done(self):
        return self.available == 0 and not self.live.any()

    @property
    def mask(self):
        mask = self.guard.mask
        if self.available < self.size:
            parked = np.flatnonzero(~self.live)[self.available:]
            if len(parked):
                mask = mask.copy()
                # One dummy action excludes parked slots from the search teacher.
                mask[parked] = 0
                mask[parked, 0] = 1
        return mask

    def step(self, actions):
        if self.available:
            starting = np.flatnonzero(~self.live)[:self.available]
            if len(starting):
                self.history.append(self.seed[starting].tolist())
                self.live[starting] = True
                self.available -= len(starting)
        parked = self.size - int(self.live.sum())
        # As in native evaluation, -1 keeps a slot completely untouched.
        applied = np.where(self.live, actions, -1) if parked else actions
        rejected = self.guard.step(applied, expected_invalid=parked)
        self.lengths += self.live
        self.live[self.terminated.astype(bool) | self.truncated.astype(bool)] = False
        return rejected - parked

    def label(self, batch, episodes):
        """Native steps are time-major but rollout has flattened each slot contiguously."""
        stride = len(batch) // self.size
        games = [deque() for _ in self.traces]
        for episode in episodes:
            games[episode['slot']].append(episode)
        indices, delayed, targets = [], [], []
        for slot, trace in enumerate(self.traces):
            start = slot * stride
            stop = start + int(self.lengths[slot])
            if start == stop:
                continue
            indices.append(np.arange(start, stop))
            boundaries = np.flatnonzero(batch.settlement[start:stop, 3:].any(1)) + start + 1
            for end in [*boundaries, stop]:
                if start == end:
                    continue
                game = games[slot].popleft() if batch.settlement[end-1, 3:].any() else None
                segment = slice(start, end)
                b = prefix(batch.observations[segment], batch.actions[segment], batch.settlement[segment])
                if game is None:
                    # A single unfinished game must not pin a whole vector rollout.
                    b.observations = b.observations.copy()
                    b.actions = b.actions.copy()
                    b.settlement = b.settlement.copy()
                elif game['steps'] != len(b) + sum(map(len, trace.pending)):
                    raise RuntimeError('Outcome trace length disagrees with native episode')
                released = trace.append(b, game)
                if len(released[0]):
                    delayed.append(released)
                targets.append(b.aux_targets)
                start = end
        if any(games) or any(bool(t.pending) != live for t, live in zip(self.traces, self.live)):
            raise RuntimeError('Mismatched game boundaries')
        self.lengths.fill(0)
        kept = np.concatenate(indices)
        if len(kept) != len(batch):
            for key in ('observations', 'actions', 'action_masks', 'values', 'log_probs', 'rewards',
                        'in_combat', 'dones', 'settlement'):
                setattr(batch, key, getattr(batch, key)[kept])
        batch.aux_targets = np.concatenate(targets)
        if delayed:
            return tuple(np.concatenate(parts) for parts in zip(*delayed, strict=True))
        return batch.observations[:0], batch.aux_targets[:0]

    def snapshot(self):
        # Seeds and the legal action prefix are enough to reconstruct both the
        # simulator and its delayed targets, without serializing native pointers.
        actions = [[int(a) for b in trace.pending for a in b.actions] for trace in self.traces]
        return dict(seeds=self.seed.tolist(), actions=actions, obs_sha256=sha256(self.obs.tobytes()).hexdigest())

    def restore(self, snapshot):
        actions = [np.asarray(a, np.int32) for a in snapshot['actions']]
        lengths = np.array(list(map(len, actions)))
        self.live[:] = lengths > 0
        obs = [np.empty((n, self.obs.shape[1]), np.float32) for n in lengths]
        settlements = [np.zeros((n, 5), np.float32) for n in lengths]
        # Align the ends so a slot is never parked in the middle of a multiselect.
        for left in range(int(lengths.max()), 0, -1):
            active = np.flatnonzero(lengths >= left)
            chosen = np.full(self.size, -1, np.int32)
            for i in active:
                step = lengths[i] - left
                obs[i][step] = self.obs[i]
                chosen[i] = actions[i][step]
            if not self.guard.mask[active, chosen[active]].all():
                raise RuntimeError('Invalid checkpoint action')
            escape = smoke_bomb_uses(self.native, self.obs[:, :22], chosen)
            parked = self.size - len(active)
            if (self.guard.step(chosen, expected_invalid=parked) != parked
                    or self.terminated.any() or self.truncated.any()):
                raise RuntimeError('Checkpoint replay crossed a game boundary')
            for i in active:
                step = lengths[i] - left
                hp, maximum, combat = self.obs[i, [0, 1, 7]]
                settlements[i][step, :3] = hp / max(1, maximum), combat, escape[i] and not combat
        if sha256(self.obs.tobytes()).hexdigest() != snapshot['obs_sha256']:
            raise RuntimeError('Restored simulator does not match checkpoint')
        for i in np.flatnonzero(self.live):
            trace = self.traces[i]
            trace.append(prefix(obs[i], actions[i], settlements[i]))
            trace.counts.fill(0)  # Already in the committed counters.
