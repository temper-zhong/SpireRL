"""V4 policy. Only information visible in the current observation enters these scores."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from spirerl.transformer import Entities, EntityTransformer, PointerHead, WIDTH, projection
from spirerl.outcomes import V4_TARGETS
from spirerl import sts1


class TacticalFeatures(NamedTuple):
    entities: Entities
    prior: torch.Tensor
    context: torch.Tensor

    @property
    def state(self):
        return self.entities.state


class TacticalEncoder(EntityTransformer):
    """Supply action-specific starting preferences and explicit resource margins."""

    def __init__(self, native, *, sts1_fixes=False):
        facts = sts1.card_facts(native) if sts1_fixes else native.CARD_FACTS
        super().__init__(native, card_facts=facts)
        self.sts1_fixes = sts1_fixes
        self.screen_ids = {k: i for i, k in enumerate(native.SCREEN_NAMES)}
        self.rooms = {k: i + 1 for i, k in enumerate(native.ROOM_NAMES)}
        self.orb = native.CLASS_ORBS
        self.strength = native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index('STRENGTH')
        self.frost = native.ORB_NAMES.index('FROST') + 1
        self.orb_width = native.ORB_W
        self.max_orbs = native.MAX_ORBS
        self.smoke = native.POTION_NAMES.index('Smoke Bomb') + 1
        self.block_potion = native.POTION_NAMES.index('Block Potion') + 1
        self.fairy = native.POTION_NAMES.index('Fairy Potion') + 1
        self.miracle = native.CARD_IDS.index('Miracle') + 1
        self.ice_cream = native.RELIC_NAMES.index('Ice Cream') + 1
        reactive = ['THORNS', 'SHARP_HIDE', 'BEAT_OF_DEATH', 'TIME_WARP', 'ASLEEP', 'ANGRY', 'MALLEABLE']
        self.register_buffer('reactive', torch.tensor([
            native.MONSTER_BASE + native.MONSTER_STATUS_NAMES.index(k) for k in reactive
        ]), persistent=False)
        for key, card in [('strikes', 'Strike_'), ('defends', 'Defend_')]:
            self.register_buffer(key, torch.tensor([native.CARD_IDS.index(card + c) + 1 for c in 'BP']),
                                 persistent=False)
        f = dict(zip(native.CARD_FACT_NAMES, np.moveaxis(facts, -1, 0)))
        # Let the encoder see the signed amount. The setup bonus only rewards
        # positive Focus, without penalizing a situational finisher twice.
        focus_gain = np.maximum(0, f['self_Focus']) if sts1_fixes else f['self_Focus']
        damage = f['damage'] * np.maximum(1, f['hits'])
        orbs = f['orb_lightning'] + f['orb_frost'] + f['orb_dark'] + f['orb_plasma']
        # Low-cost draw, scaling and cards that enable stance/orb synergies.
        quality = (.6 * f['uncommon'] + 1.1 * f['rare'] + .5 * f['power'] + .8 * orbs
                   + .7 * f['draw'] + .8 * f['aoe'] + 1.5 * focus_gain
                   + .6 * (f['calm'] + f['exit_stance']) + .45 * f['wrath']
                   + .085 * damage + .075 * f['block'] - .45 * f['cost']
                   - 3 * (f['curse'] + f['status']) - f['basic'])
        setup = (1.5 * (orbs > 0) + 1.8 * f['power'] + .8 * f['draw'].clip(0, 2)
                 + 1.1 * focus_gain + .6 * f['energy'].clip(0, 1))
        cards = np.stack([damage, f['attack'], f['block'], setup, f['calm'], f['exit_stance'],
                          f['wrath'], f['evoke'], f['basic'], f['aoe'], quality], axis=-1)
        self.register_buffer('ratings', torch.tensor(np.pad(cards, ((0, 0), (1, 0), (0, 0))),
                                                     dtype=torch.float32), persistent=False)

    def strategy(self, obs):
        """Score spending, deck composition, route risk, campfires and scry."""
        q = self.block(obs, 'choices')
        kind, item, attr, extra = q[..., :4].unbind(-1)
        screen = obs[:, 6:7]
        k, s = self.kind, self.screen_ids
        hp = obs[:, :1] / obs[:, 1:2].clamp_min(1)
        card = kind == k['CARD']
        ids = (item * card).long()
        up = (attr * card).long()
        quality = self.ratings[up, ids, -1] + .65 * up
        deck = self.block(obs, 'deck')[..., 0]
        copies = ((deck[:, None, :] == ids[:, :, None]) & card[:, :, None]).sum(2)
        # Requiring a better offer as the deck grows creates a real skip option.
        threshold = ((obs[:, 22:23] - 11.) * .16).clamp(.15, 2.5)
        take = 1.8 * (quality - threshold - .45 * copies).clamp(-3, 3)
        scores = ((kind == k['GOLD']) * 8. + (kind == k['RELIC']) * 6.
                  + (kind == k['POTION']) * 5. + (kind == k['SINGING_BOWL']) * 1.2
                  + (kind == k['OPEN_CHEST']) * 5. + card * take)
        room = self.rooms
        route = ((attr == room['REST']) * (1.7 + 2.5 * (hp < .6))
                 + (attr == room['ELITE']) * (2.3 * (hp > .75) - 4. * (hp < .55))
                 + (attr == room['SHOP']) * (3. * (obs[:, 2:3] >= 145) - 2. * (obs[:, 2:3] < 85))
                 + (attr == room['EVENT']) * .8 + (attr == room['MONSTER']) * (obs[:, 3:4] < 5) * 1.6)
        scores = torch.where(kind == k['MAP_NODE'], route, scores)
        rest = (item == 0) * (7. * (hp < .62) - 2. * (hp > .84)) + (item == 1) * 3.5
        scores = torch.where(kind == k['REST_OPTION'], rest, scores)
        shop = ((kind == k['CARD_REMOVE']) * 2.7 + (kind == k['RELIC']) * 3.5
                + (kind == k['POTION']) * (.8 + 1.5 * (hp < .5))
                + card * (take - 1.) - extra / 130.)
        scores = torch.where(screen == s['SHOP'], shop, scores)
        remove = (obs[:, 26:27] == 4) | (obs[:, 26:27] == 1) | (obs[:, 26:27] == 2)
        scores = torch.where(screen == s['CARD_SELECT'], torch.where(remove, -quality, quality), scores)
        scry = (obs[:, 7:8] == 1) & (obs[:, 26:27] == 23) & (self.block(obs, 'player')[:, 0, 7:8] == 2)
        # SCRY allows immediate confirmation. Never undo a chosen discard and cycle.
        scry_scores = torch.where(extra > 0, -10000., -quality)
        return torch.where(scry, scry_scores, scores)

    def priorities(self, obs):
        hand = self.block(obs, 'hand')
        foes = self.block(obs, 'monsters')
        player = self.block(obs, 'player')[:, 0]
        cls = self.block(obs, 'class')[:, 0]
        ids = hand[..., 0].long()
        facts = self.ratings[hand[..., 1].long(), ids]
        dmg, attack, block, setup, calm, exit_stance, wrath, evoke, basic, aoe, _ = facts.unbind(-1)
        stance = cls[:, 1:2]
        angry = stance == 2
        energy = player[:, 3:4]
        orbs = cls[:, self.orb:self.orb+self.max_orbs*self.orb_width].reshape(len(obs), self.max_orbs, -1)
        frost = ((orbs[..., 0] == self.frost) * orbs[..., 1]).sum(1, keepdim=True)
        incoming = (foes[..., 8] * foes[..., 9]).sum(1, keepdim=True)
        gap = (incoming - player[:, 2:3] - frost).clamp_min(0)
        hp = obs[:, :1] / obs[:, 1:2].clamp_min(1)
        crowded = (foes[..., 6].sum(1, keepdim=True) > 1)
        threat = (gap >= 4)
        # An approximate finisher bonus, never a legality constraint.
        hit = (dmg + player[:, self.strength:self.strength+1]) * (1 + angry.float() + 2. * (stance == 3))
        health = foes[..., 1] + foes[..., 3]
        kill = ((hit[..., None] >= health[:, None]) & (foes[:, None, :, 6] > 0)
                & (hand[..., 4:5] > 0) & (dmg[..., None] > 0))
        attack_score = attack * (1.65 + .105 * dmg.clamp(0, 25) + .9 * angry + 1.6 * aoe * crowded)
        defense = (block > 0) * (1.9 * (gap > 0) + 1.7 * threat + .11 * torch.minimum(block, gap)
                                 - 2.0 * (gap == 0) * basic)
        stance_score = (calm + exit_stance) * (1.5 * angry + 3. * angry * threat)
        stance_score += wrath * (1.8 * (incoming == 0) + 1.2 * (stance == 1) - 4.5 * threat - 2. * angry)
        play = attack_score + defense + setup + stance_score + evoke * (3.7 * (orbs[:, :1, 0] > 1) - .8)
        play = torch.where(ids == self.miracle, 1.7 - 5. * (energy > 0), play)
        moves = (play[..., None] + 5. * kill - .01 * health[:, None] * hand[..., 4:5]).flatten(1)
        useful = (hand[..., 3] > 0) & ((attack > 0) | ((block > 0) & (gap > 0)) | (play > 1.))
        end = .3 - 3.8 * useful.any(1, keepdim=True)
        pots = obs[:, 17:22]
        hard = (obs[:, 8:9] == self.rooms['BOSS']) | (obs[:, 8:9] == self.rooms['ELITE'])
        use = (-2.8 + 2.6 * hard + 2.3 * (gap >= 8) + 1.1 * (hp < .45)
               + .8 * ((pots > 0).sum(1, keepdim=True) >= obs[:, 16:17]))
        use = use + (pots == self.block_potion) * (3. * (gap >= 7) - 6. * (gap == 0))
        use = use - 4. * (pots == self.smoke)
        discard = -6. - 5. * (pots == self.fairy)
        scores = torch.cat([moves, use.repeat_interleave(5, dim=1), discard, end, self.strategy(obs),
                            torch.zeros_like(end)], dim=1)
        context = torch.cat([hp, energy / 3., gap / 15., frost / 10., incoming / 20., angry.float(),
                             obs[:, 22:23] / 25., obs[:, 2:3] / 200.], 1)
        return scores, context.clamp(-2, 3)

    def forward(self, obs, *, capacity=None):
        entities = super().forward(obs, capacity=capacity)
        return TacticalFeatures(entities, *self.priorities(obs))

    def action_loss(self, obs, features, masks, probabilities):
        """Discourage recurring errors on free decisions, with no changes to action legality."""
        hand = self.block(obs, 'hand')[..., :1]
        playable = masks[:, :50].reshape(-1, 10, 5).any(2)
        strike = ((hand == self.strikes).any(2) & playable).any(1)
        defend = ((hand == self.defends).any(2) & playable).any(1)
        reacts = (self.block(obs, 'monsters')[:, :, self.reactive] != 0).any(dim=(1, 2))
        conserve = (self.block(obs, 'relics')[:, :, 0] == self.ice_cream).any(1)
        gap = features.context[:, 2] > 0
        waste = (strike | (defend & gap)) & ~reacts & ~conserve
        full = (obs[:, 17:22] > 0).sum(1) >= obs[:, 16]
        replace = full & ((obs[:, 6] == self.screen_ids['REWARDS']) | (obs[:, 6] == self.screen_ids['SHOP']))
        risk = waste * probabilities[:, 80] + ~replace * probabilities[:, 75:80].sum(1)
        free = masks.sum(1) > 1
        penalty = (-torch.log1p(-risk.clamp_max(.9999)) * free).sum() / free.sum().clamp_min(1)

        # Keep a skip option competitive for weak offers. Compare only the
        # take/skip distribution, not the order of picking gold and relics.
        choices = self.block(obs, 'choices')
        kinds = choices[:, :, 0]
        card = masks[:, 81:145] & (kinds == self.kind['CARD'])
        skip = masks[:, 81:145] & (kinds == self.kind['SKIP'])
        offer = (sts1.isolated_offer(choices, masks[:, 81:145], card, skip) if self.sts1_fixes
                 else card.any(1) & skip.any(1))
        both = (obs[:, 6] == self.screen_ids['REWARDS']) & offer
        prior = features.prior[:, 81:145].masked_fill(~(card | skip), -1e8).softmax(1)
        desired = (prior * skip).sum(1)
        p = probabilities[:, 81:145]
        actual = (p * skip).sum(1) / (p * (card | skip)).sum(1).clamp_min(1e-12)
        skip_cost = ((desired - actual).square() * both).sum() / both.sum().clamp_min(1)
        return .35 * penalty + .04 * skip_cost


class TacticalHead(PointerHead):
    """Learn separate context-dependent gains for six action families plus pointer residuals."""

    def __init__(self, native):
        super().__init__(native)
        self.gate = nn.Linear(WIDTH + 8, 6)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        index = np.repeat(np.arange(6), [50, 25, 5, 1, 64, 1])
        self.register_buffer('family', torch.tensor(index), persistent=False)

    def forward(self, features):
        logits = super().forward(features.entities).float()
        adjust = self.gate(torch.cat([features.state, features.context], 1)).float()
        gain = 1. + .65 * torch.tanh(adjust[:, self.family])
        return (logits + gain * features.prior).masked_fill(features.prior <= -9999, -10000.)


class ProgressValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Sequential(projection(WIDTH), nn.Linear(WIDTH, 1))
        self.auxiliary = nn.Sequential(projection(WIDTH), nn.Linear(WIDTH, len(V4_TARGETS)))
        self.register_buffer('weights', torch.tensor([0., 0., 0., .12, .10, .12, .12, .10, .08]))

    def set_support(self, counts):
        # Only committed or freshly observed *games* count, never the length of a run.
        support = [counts.get(k, 0) for k in ('wins', 'act2', 'act3')]
        self.weights[:3].copy_(self.weights.new_tensor([
            peak * min(1., n / 16) for n, peak in zip(support, (.20, .08, .08))
        ]))

    def forward(self, features):
        return self.value(features.state)
