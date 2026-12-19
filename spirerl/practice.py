"""Replay training failures at native STS1 decisions, outside the PPO and game budgets."""
from collections import Counter

import numpy as np


class FailurePractice:
    """Owned by the rollout thread. Only immutable seed/action prefixes cross a commit."""

    def __init__(self, native, role, first_seed, settings, saved=None):
        self.n = native
        self.role = role
        self.first = first_seed
        self.size = settings['capacity']
        self.batch = settings['roots']
        self.period = settings['interval']
        self.player = native.OBS_LAYOUT['player'][0]
        self.bank = list((saved or {}).get('bank', ()))
        self.cursor = (saved or {}).get('cursor', 0)
        for row in self.bank:
            self.validate(row)

    def validate(self, row):
        if not (self.first <= row['seed'] < self.first + 2**26 and row['role'] == self.role):
            raise ValueError('Practice seed or character outside this training lane')

    def remember(self, episodes):
        for e in episodes:
            if not e['lost'] or e['truncated'] or not e.get('death') or not e['death'].get('encounter'):
                continue
            if e['ascension'] != 0 or e['final_act'] or e.get('start_cards') or e.get('start_thin'):
                raise ValueError('Practice requires a standard STS1 run')
            focus = (e['act'] == 1 and e['death']['room'] == 'BOSS' if self.role == 'WATCHER'
                     else e['act'] == 2)
            row = dict(seed=e['seed'], role=e['character'], actions=e['actions'], floor=e['floor'],
                       act=e['act'], focused=focus)
            self.validate(row)
            self.bank.append(row)
        self.bank = self.bank[-self.size:]

    def snapshot(self):
        return dict(bank=list(self.bank), cursor=self.cursor)

    def positions(self, row):
        # Recreate the actual encounter, including relics, RNG, cards and HP.
        env = self.n.Env()
        env.reset(row['seed'], 0, False, self.role)
        normal = []
        for original in row['actions']:
            x = env.observe()
            if (x[3] == row['floor'] and x[4] == row['act'] and x[7] == 1
                    and x[self.player + 7] == 1 and env.mask()[:self.n.ACT_DISCARD].any()):
                normal.append(env.clone())
            if not env.step(original):
                raise RuntimeError('Native practice replay rejected a training action')
        if not env.lost:
            raise RuntimeError('Training failure did not replay to its recorded outcome')
        if len(normal) > self.batch:
            return [normal[i] for i in np.linspace(0, len(normal)-1, self.batch, dtype=int)]
        return normal

    def collect(self, planner, episodes, update):
        self.remember(episodes)
        if not self.bank or update % self.period:
            return [], Counter()
        focused = [r for r in self.bank if r['focused']]
        candidates = focused if focused and self.cursor % 4 != 3 else self.bank
        row = candidates[self.cursor % len(candidates)]
        self.cursor += 1
        positions = self.positions(row)
        meta = Counter(practice_fights=1, practice_focused=int(row['focused']),
                       practice_replay_steps=len(row['actions']))
        if not positions:
            return [], meta
        obs = np.stack([e.observe() for e in positions])
        masks = np.stack([e.mask() for e in positions]).astype(bool)
        scores = planner.predict_logits(obs)
        roots, greedy = [], []
        for i, env in enumerate(positions):
            legal = np.flatnonzero(masks[i])
            ranked = legal[np.argsort(-scores[i, legal], kind='stable')].tolist()
            greedy.append(ranked[0])
            actions = planner._rank_candidates(obs[i], ranked)
            if len(actions) >= 2:
                hp = float(planner._monsters(obs[i])[:, 1].sum())
                roots.append((i, env, actions, hp))
        choices = list(greedy)
        before = planner.stats['simulated_steps']
        if roots:
            planner._search_many(roots, choices)
        meta['practice_search_steps'] = planner.stats['simulated_steps'] - before
        examples = []
        for i, _, _, _ in roots:
            if not masks[i, choices[i]]:
                raise RuntimeError('Illegal practice action')
            examples.append((obs[i], masks[i], choices[i], choices[i] != greedy[i], scores[i]))
        meta['practice_examples'] = len(examples)
        meta['practice_changes'] = sum(int(x[3]) for x in examples)
        return examples, meta
