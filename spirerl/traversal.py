"""Selective combat lookahead for the native simulator."""

from collections import Counter

import numpy as np

from spirerl.multiselect import GuardedEnv


NAME = 'Selective combat lookahead'
PLAYER_NORMAL = 1  # InputState in observation schema 3

# These cards have no draw, scaling, stance or status effects of their own.
PLAIN_ATTACKS = ('Strike_R', 'Strike_G', 'Strike_B', 'Strike_P', 'Slice', 'Swift Strike', 'Cleave', 'Bludgeon')
PLAIN_BLOCKS = ('Defend_R', 'Defend_G', 'Defend_B', 'Defend_P')


class _Branch:
    """Adapt a scalar simulator clone to the shared multi-select guard."""

    def __init__(self, env):
        self.env = env.clone()
        self.env.record = False
        self.obs = self.env.observe()[None, :]
        self.potions_used = 0
        self.escaped = False
        self.reward_sum = 0.0
        self.discount = 1.0

    @property
    def mask(self):
        return self.env.mask()[None, :]

    @property
    def terminated(self):
        return np.array([self.env.done])

    @property
    def truncated(self):
        return np.array([False])

    def step(self, actions):
        if not self.env.step(int(actions[0])):
            return 1
        self.obs[0] = self.env.observe()
        return 0


class TraversalPolicy:
    """Evaluates a few alternatives with a copied simulator state and a greedy rollout policy."""

    def __init__(self, native, predict_logits, *, candidates=4, rollout_steps=48, discard_limit=None,
                 predict_values=None, reward=None, gamma=0.995, value_weight=0.0, batch_leaves=False):
        if candidates < 2 or rollout_steps < 1:
            raise ValueError('Lookahead needs at least two candidates and one step')
        self.native = native
        self.predict_logits = predict_logits
        self.candidates = candidates
        self.rollout_steps = rollout_steps
        self.discard_limit = discard_limit
        if not 0 <= value_weight <= 1 or (value_weight and (predict_values is None or reward is None)):
            raise ValueError('Value scoring requires a critic, its training reward and a weight between 0 and 1')
        self.predict_values = predict_values
        self.reward = reward
        self.gamma = gamma
        self.value_weight = value_weight
        self.batch_leaves = batch_leaves
        self.stats = Counter(dict.fromkeys(('combat_decisions', 'simple_decisions', 'searched_decisions',
                                            'changed_decisions', 'branches', 'simulated_steps', 'critic_leaves'), 0))
        self.global_offset = native.OBS_LAYOUT['global'][0]
        self.player_offset = native.OBS_LAYOUT['player'][0]
        self.relic_offset, self.relic_slots, self.relic_width = native.OBS_LAYOUT['relics']
        self.hand_offset, _, self.hand_width = native.OBS_LAYOUT['hand']
        self.monster_offset, self.monster_slots, self.monster_width = native.OBS_LAYOUT['monsters']
        self.plain_attacks = {native.CARD_IDS.index(card) + 1 for card in PLAIN_ATTACKS}
        self.plain_blocks = {native.CARD_IDS.index(card) + 1 for card in PLAIN_BLOCKS}
        simple_intents = ('ATTACK', 'ATTACK_BUFF', 'ATTACK_DEBUFF', 'ATTACK_DEFEND', 'DEFEND',
                          'DEFEND_BUFF', 'BUFF', 'SLEEP', 'STUN')
        self.visible_intents = [native.INTENT_NAMES.index(intent) + 1 for intent in simple_intents]
        self.attack_fact = native.CARD_FACT_NAMES.index('attack')
        self.block_fact = native.CARD_FACT_NAMES.index('block')
        self.block_powers = [self.player_offset + native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index(power)
                             for power in ('BARRICADE', 'BLUR', 'CONSTRICTED', 'JUGGERNAUT')]
        self.reactive_powers = [native.MONSTER_BASE + native.MONSTER_STATUS_NAMES.index(power)
                                for power in ('THORNS', 'SHARP_HIDE', 'BEAT_OF_DEATH', 'TIME_WARP', 'MALLEABLE')]
        self.block_or_energy_relics = [native.RELIC_NAMES.index(name) + 1 for name in ('Calipers', 'Ice Cream')]
        self.smoke_bomb = native.POTION_NAMES.index('Smoke Bomb') + 1

    def _monsters(self, obs):
        start = self.monster_offset
        rows = obs[start:start + self.monster_slots * self.monster_width].reshape(self.monster_slots, self.monster_width)
        return rows[(rows[:, 0] != 0) & (rows[:, 4] == 0)]

    def _card(self, obs, action):
        slot = action // self.monster_slots
        start = self.hand_offset + slot * self.hand_width
        return tuple(map(int, obs[start:start + 3]))  # card ID, upgraded, cost this turn

    def _rank_candidates(self, obs, ranked):
        by_kind = {}
        extras = []
        seen = set()
        for action in ranked:
            if action < self.native.ACT_POTION:
                card, upgraded, cost = self._card(obs, action)
                facts = self.native.CARD_FACTS[upgraded, card - 1]
                kind = 'attack' if facts[self.attack_fact] else 'block' if facts[self.block_fact] else 'setup'
                if card in self.plain_attacks or card in self.plain_blocks:
                    move = (card, upgraded, cost, action % self.monster_slots)
                    if move in seen:
                        continue
                    seen.add(move)
            elif action < self.native.ACT_DISCARD:
                kind = 'potion'
            elif action == self.native.ACT_END_TURN:
                kind = 'end_turn'
            else:
                continue
            if kind in by_kind:
                extras.append(action)
            else:
                by_kind[kind] = action
        return [*by_kind.values(), *extras][:self.candidates]

    def _advance(self, branch, guarded, action):
        start = self.global_offset
        used_smoke_bomb = False
        if self.native.ACT_POTION <= action < self.native.ACT_DISCARD:
            slot = (action - self.native.ACT_POTION) // self.monster_slots
            branch.potions_used += 1
            used_smoke_bomb = branch.obs[0, self.global_offset + 17 + slot] == self.smoke_bomb
        if guarded.step([action]):
            raise RuntimeError(f'{NAME} received a rejected combat action: {action}')
        branch.escaped |= used_smoke_bomb and branch.obs[0, start + 7] == 0
        self.stats['simulated_steps'] += 1

    def _advance_many(self, active, moves):
        g = self.global_offset
        if self.value_weight:
            before = np.stack([b.obs[0, g:g + 9] for b, _ in active])
        for (branch, guard), action in zip(active, moves, strict=True):
            self._advance(branch, guard, int(action))
        if self.value_weight:
            after = np.stack([b.obs[0, g:g + 9] for b, _ in active])
            rewards = self.reward(before, after, np.array([b.env.done for b, _ in active]),
                                  np.array([b.env.won for b, _ in active]),
                                  escaped=np.array([b.escaped for b, _ in active]))
            for (branch, _), reward in zip(active, rewards, strict=True):
                branch.reward_sum += branch.discount * float(reward)
                branch.discount *= self.gamma

    def _score(self, branch, initial_enemy_hp):
        obs = branch.obs[0]
        hp, max_hp = obs[self.global_offset:self.global_offset + 2]
        hp_ratio = float(hp / max(1, max_hp))
        if branch.env.lost:
            return (0, 0.0, -branch.potions_used)
        if not obs[self.global_offset + 7] and not branch.escaped:
            return (2, hp_ratio, -branch.potions_used)
        remaining_hp = float(np.maximum(self._monsters(obs)[:, 1], 0).sum())
        if branch.escaped:
            remaining_hp = initial_enemy_hp
        return (1, hp_ratio - 0.5 * remaining_hp / max(1, initial_enemy_hp), -branch.potions_used)

    def _ordinary_intents(self, obs, monsters):
        start = self.relic_offset
        relics = obs[start:start + self.relic_slots * self.relic_width:self.relic_width]
        return (len(monsters) > 0 and np.isin(monsters[:, 7], self.visible_intents).all()
                and not monsters[:, self.reactive_powers].any() and not obs[self.block_powers].any()
                and not np.isin(relics, self.block_or_energy_relics).any())

    def _simple_action(self, env, obs, monsters, ranked):
        if self.native.ACT_POTION <= ranked[0] < self.native.ACT_DISCARD or not self._ordinary_intents(obs, monsters):
            return None
        attacks = {}
        blocks = []
        potion_available = False
        for action in ranked:
            if action >= self.native.ACT_DISCARD:
                continue
            if action >= self.native.ACT_POTION:
                potion_available = True
                continue
            card = self._card(obs, action)
            if card[0] in self.plain_attacks:
                attacks.setdefault((*card, action % self.monster_slots), action)
            elif card[0] in self.plain_blocks:
                blocks.append((card[1], card[2], action))
            else:
                return None
        incoming = float((monsters[:, 8] * monsters[:, 9]).sum())
        exposed = incoming > obs[self.player_offset + 2]
        if exposed and (potion_available or (attacks and blocks)):
            return None
        if not attacks:
            if exposed and blocks:
                if len({cost for _, cost, _ in blocks}) > 1:
                    return None
                return max(blocks, key=lambda block: block[0])[2]
            return self.native.ACT_END_TURN
        if len({card[2] for card in attacks}) > 1:
            return None

        best_action, best_score = None, None
        enemy_hp = float(monsters[:, 1].sum())
        player_hp = obs[self.global_offset]
        for action in attacks.values():
            branch = _Branch(env)
            self._advance(branch, branch, action)
            after = branch.obs[0]
            if branch.env.lost or after[self.global_offset] < player_hp:
                return None
            remaining = self._monsters(after)
            # Count damage to health plus block removed when a target survives.
            score = (self._score(branch, enemy_hp)[0], -float(remaining[:, 1:4:2].sum()))
            if best_score is None or score > best_score:
                best_action, best_score = action, score
        return best_action

    def _search_many(self, roots, decisions):
        # Batch independent simulations at the same depth. Each root still
        # owns its own candidates, outcome groups and normalization range.
        branches = [_Branch(env) for _, env, actions, _ in roots for _ in actions]
        active = [(b, GuardedEnv(self.native, b, fixed_discard_adjustment_limit=self.discard_limit))
                  for b in branches]
        self._advance_many(active, [a for _, _, actions, _ in roots for a in actions])
        for _ in range(self.rollout_steps - 1):
            active = [(b, g) for b, g in active if not b.env.done and b.obs[0, self.global_offset + 7]]
            if not active:
                break
            observations = np.concatenate([b.obs for b, _ in active])
            legal = np.concatenate([g.mask for _, g in active]).astype(bool)
            moves = np.where(legal, self.predict_logits(observations), -np.inf).argmax(axis=1)
            self._advance_many(active, moves)
        # A V4 search has at most 4 roots x 3 branches. They all fit in
        # the same fixed 16-slot inference graph. Normalize per root below.
        returns = self._returns(branches) if self.batch_leaves and self.value_weight else None
        start = 0
        for position, _, actions, enemy_hp in roots:
            end = start + len(actions)
            scores = self._scores(branches[start:end], enemy_hp, None if returns is None else returns[start:end])
            best = actions[max(range(len(scores)), key=scores.__getitem__)]
            self.stats['changed_decisions'] += best != decisions[position]
            decisions[position] = best
            start = end

    def _returns(self, branches):
        returns = np.array([branch.reward_sum for branch in branches])
        live = [i for i, branch in enumerate(branches) if not branch.env.done]
        if live:
            leaves = np.concatenate([branches[i].obs for i in live])
            values = np.asarray(self.predict_values(leaves)).reshape(-1)
            if len(values) != len(live) or not np.isfinite(values).all():
                raise RuntimeError(f'{NAME} critic returned invalid leaf values')
            returns[live] += values * np.array([branches[i].discount for i in live])
            self.stats['critic_leaves'] += len(live)
        return returns

    def _scores(self, branches, enemy_hp, returns=None):
        scores = [self._score(branch, enemy_hp) for branch in branches]
        if not self.value_weight:
            return scores
        if returns is None:
            returns = self._returns(branches)
        # Blend normalized scores within each outcome. A high value cannot outrank a known loss or victory.
        for outcome in {score[0] for score in scores}:
            indices = [i for i, score in enumerate(scores) if score[0] == outcome]
            heuristic = np.array([scores[i][1] for i in indices])
            value = returns[indices]
            combined = (1 - self.value_weight) * self._normalize(heuristic) + self.value_weight * self._normalize(value)
            for i, score in zip(indices, combined, strict=True):
                scores[i] = (outcome, score, scores[i][2])
        return scores

    @staticmethod
    def _normalize(values):
        spread = np.ptp(values)
        return (values - values.min()) / spread if spread else np.zeros_like(values)

    def __call__(self, env, slot, logits, legal):
        return self.choose_many(env, [slot], [logits], [legal])[0]

    def choose_many(self, env, slots, logits, masks, *, return_searched=False):
        """Optionally identify real searches in the caller's original slot order."""
        roots, decisions = [], []
        for slot, scores, legal in zip(slots, logits, masks, strict=True):
            decisions.append(self._prepare(env, int(slot), scores, legal, roots, len(decisions)))
        if roots:
            self._search_many(roots, decisions)
        if return_searched:
            searched = [False] * len(decisions)
            for position, *_ in roots:
                searched[position] = True
            return decisions, searched
        return decisions

    def _prepare(self, env, slot, logits, legal, roots, position):
        obs = env.obs[slot]
        ranked = np.flatnonzero(legal)
        ranked = ranked[np.argsort(-logits[ranked], kind='stable')].tolist()
        default = ranked[0]
        if obs[self.global_offset + 7] != 1 or obs[self.player_offset + 7] != PLAYER_NORMAL:
            return default
        self.stats['combat_decisions'] += 1
        if len(ranked) == 1 or self.native.ACT_DISCARD <= default < self.native.ACT_END_TURN:
            return default

        snapshot = env.env(slot)
        monsters = self._monsters(obs)
        action = self._simple_action(snapshot, obs, monsters, ranked)
        if action is not None and legal[action]:
            self.stats['simple_decisions'] += 1
            self.stats['changed_decisions'] += action != default
            return action
        else:
            candidates = self._rank_candidates(obs, ranked)
            if len(candidates) < 2:
                return default
            roots.append((position, snapshot, candidates, float(monsters[:, 1].sum())))
            self.stats['searched_decisions'] += 1
            self.stats['branches'] += len(candidates)
        return default
