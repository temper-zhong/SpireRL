"""Entity Transformer and source/target scoring for the v3 observation schema."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from spirerl.policy import EntityFeatures, scale


WIDTH = 192
DEPTH = 4
HEADS = 6
FEED_FORWARD = 768


class Entities(NamedTuple):
    state: torch.Tensor
    hand: torch.Tensor
    enemies: torch.Tensor
    potions: torch.Tensor
    choices: torch.Tensor
    targeted: torch.Tensor


def projection(size):
    return nn.Sequential(nn.Linear(size, 512), nn.SiLU(), nn.Linear(512, WIDTH))


class EntityTransformer(nn.Module):
    """Pack only present entities for attention, then recover the simulator's slot order."""

    def __init__(self, native, *, card_facts=None):
        super().__init__()
        self.layout = dict(native.OBS_LAYOUT)
        self.retain = native.CLASS_RETAIN
        self.kind = {name: i for i, name in enumerate(native.CHOICE_KINDS)}
        self.cards = EntityFeatures(native.CARD_FACTS if card_facts is None else card_facts, WIDTH)
        self.potions = EntityFeatures(native.POTION_FACTS, WIDTH)
        self.relics = EntityFeatures(native.RELIC_FACTS, WIDTH)
        self.role = nn.Embedding(len(native.CHARACTERS) + 1, WIDTH, padding_idx=0)
        self.stance = nn.Embedding(len(native.STANCE_NAMES), WIDTH)
        self.room = nn.Embedding(len(native.ROOM_NAMES) + 1, WIDTH, padding_idx=0)
        self.enemy = nn.Embedding(len(native.MONSTER_NAMES) + 1, WIDTH, padding_idx=0)
        self.intent = nn.Embedding(len(native.INTENT_NAMES) + 1, WIDTH, padding_idx=0)
        self.event = nn.Embedding(len(native.EVENT_NAMES) + 1, WIDTH, padding_idx=0)
        self.screen = nn.Embedding(len(native.SCREEN_NAMES), WIDTH)
        self.choice_kind = nn.Embedding(len(self.kind), WIDTH, padding_idx=0)
        self.world = projection(self.layout['global'][2] - 5)
        self.player = projection(self.layout['player'][2])
        self.character = projection(self.layout['class'][2] - 10)
        self.hand = nn.Linear(5, WIDTH)
        self.monsters = nn.Linear(self.layout['monsters'][2] - 2, WIDTH)
        self.choice = nn.Linear(5, WIDTH)
        self.relic_count = nn.Linear(1, WIDTH)
        self.edge = nn.Embedding(9, WIDTH)
        self.map_position = nn.Embedding(self.layout['map'][1], WIDTH)
        self.piles = ('deck', 'draw', 'discard', 'exhaust')
        # The CPU already owns the raw simulator rows. Check eligibility for
        # fixed-size CUDA graphs here, with no GPU-to-CPU shape round trips.
        columns = list(range(17, 22))
        for key in ('hand', 'monsters', 'choices', 'relics', 'map', *self.piles):
            start, count, stride = self.layout[key]
            columns.extend(range(start, start + count * stride, stride))
        self.presence_columns = np.array(columns)
        self.types = nn.Parameter(torch.randn(9 + len(self.piles), WIDTH) * 0.1)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(WIDTH, HEADS, FEED_FORWARD, dropout=0., activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(DEPTH)
        )
        self.norm = nn.LayerNorm(WIDTH)
        targeted = torch.as_tensor(native.POTION_FACTS[:, native.POTION_FACT_NAMES.index('targeted')])
        self.register_buffer('potion_target', torch.cat((torch.zeros(1), targeted)).bool(), persistent=False)

    def block(self, obs, name):
        start, count, width = self.layout[name]
        return obs[:, start:start + count * width].reshape(len(obs), count, width)

    def choices(self, rows):
        kind, item = rows[..., 0].long(), rows[..., 1].long()
        card = kind == self.kind['CARD']
        with_card = card | (kind == self.kind['MATCH_CARD'])
        relic = kind == self.kind['RELIC']
        potion = kind == self.kind['POTION']
        node = kind == self.kind['MAP_NODE']
        # The first field is a different namespace for each choice kind.
        features = (
            self.choice_kind(kind)
            + self.cards(item * with_card, rows[..., 2] * card)
            + self.relics(item * relic) + self.potions(item * potion)
            + self.room((rows[..., 2] * node).long())
        )
        numbers = torch.cat(((item * ~(with_card | potion | relic)).unsqueeze(-1), rows[..., 2:]), dim=-1)
        return features + self.choice(scale(numbers))

    def fits(self, observations, capacity):
        occupied = np.count_nonzero(observations[:, self.presence_columns], axis=1)
        return bool(occupied.max(initial=0) + 3 <= capacity)

    def forward(self, obs, *, capacity=None):
        g = self.block(obs, 'global')[:, 0]
        cls = self.block(obs, 'class')[:, 0]
        hand, foes, choices, relics, nodes = (self.block(obs, key) for key in
                                             ('hand', 'monsters', 'choices', 'relics', 'map'))
        pots = g[:, 17:22].long()
        # Stance, ordered orbs, and character counters remain available in the
        # class token. Retain flags travel with their individual cards.
        world = (self.world(scale(torch.cat((g[:, :17], g[:, 22:]), -1)))
                 + self.screen(g[:, 6].long()) + self.room(g[:, 8].long()) + self.event(g[:, 9].long()))
        character = (self.character(scale(torch.cat((cls[:, :self.retain], cls[:, self.retain+10:]), -1)))
                     + self.role(cls[:, 0].long()) + self.stance(cls[:, 1].long()))
        held = cls[:, self.retain:self.retain+10, None]
        hand_tokens = (self.cards(hand[..., 0], hand[..., 1])
                       + self.hand(scale(torch.cat((hand[..., 2:], held), -1))))
        enemy_tokens = (self.enemy(foes[..., 0].long()) + self.intent(foes[..., 7].long())
                        + self.monsters(scale(torch.cat((foes[..., 1:7], foes[..., 8:]), -1))))
        # The last row connects directly to x=3. Its native displacement
        # bit can exceed 7 or wrap negative, unlike ordinary L/C/R edges.
        edges = nodes[..., 1].long()
        edges = torch.cat((edges[:, :-7], (edges[:, -7:] != 0).long() * 8), dim=1)
        groups = [
            world[:, None], self.player(scale(self.block(obs, 'player'))), character[:, None],
            hand_tokens, enemy_tokens, self.potions(pots), self.choices(choices),
            self.relics(relics[..., 0]) + self.relic_count(scale(relics[..., 1:])),
            self.room(nodes[..., 0].long()) + self.edge(edges) + self.map_position.weight,
        ]
        present = [torch.ones_like(g[:, :3], dtype=torch.bool), hand[..., 0] != 0,
                   foes[..., 0] != 0, pots != 0, choices[..., 0] != 0,
                   relics[..., 0] != 0, nodes[..., 0] != 0]
        for name in self.piles:
            pile = self.block(obs, name)
            groups.append(self.cards(pile[..., 0], pile[..., 1]))
            present.append(pile[..., 0] != 0)

        valid = torch.cat(present, dim=1)
        rows = torch.cat([x + t for x, t in zip(groups, self.types.unbind(), strict=True)], dim=1)
        # Index 0 always exists. Drop masked rows before quadratic attention.
        lengths = valid.sum(1)
        index = valid.cumsum(1) - 1
        if capacity is None:
            width = int(lengths.max().item())
            i, j = valid.nonzero(as_tuple=True)
            packed = rows.new_zeros(len(obs), width, WIDTH)
            packed[i, index[i, j]] = rows[i, j]
        else:
            # Invert the cumulative positions without nonzero(), dynamic
            # allocations or device scalar reads. The final slot is scratch.
            width = capacity
            positions = index.masked_fill(~valid, width)
            sources = torch.arange(valid.size(1), device=obs.device).expand_as(index)
            slots = index.new_zeros(len(obs), width + 1)
            slots.scatter_(1, positions, sources)
            packed = rows.gather(1, slots[:, :width, None].expand(-1, -1, WIDTH))
        padding = torch.arange(width, device=obs.device)[None, :] >= lengths[:, None]
        for layer in self.layers:
            packed = layer(packed, src_key_padding_mask=padding)
        packed = self.norm(packed)
        # Restore only action-addressable rows. Padding never aliases a real entity.
        end = 3 + hand.size(1) + foes.size(1) + pots.size(1) + choices.size(1)
        restored = packed.gather(1, index[:, 3:end, None].expand(-1, -1, WIDTH))
        restored = restored.masked_fill(~valid[:, 3:end, None], 0)
        slots = restored.split([hand.size(1), foes.size(1), pots.size(1), choices.size(1)], dim=1)
        targeted = torch.cat((hand[..., 4].bool(), self.potion_target[pots] & g[:, 7:8].bool()), dim=1)
        return Entities(packed[:, 0], *slots, targeted)


class PointerHead(nn.Module):
    """Score PLAY, USE, DISCARD, END, CHOOSE, CONFIRM in native order."""

    def __init__(self, native):
        super().__init__()
        offsets = (native.ACT_PLAY, native.ACT_POTION, native.ACT_DISCARD, native.ACT_END_TURN,
                   native.ACT_CHOOSE, native.ACT_CONFIRM, native.N_ACTIONS)
        if offsets != (0, 50, 75, 80, 81, 145, 146):
            raise ValueError('Unexpected native action layout')
        self.context = projection(WIDTH)
        self.source = nn.Linear(WIDTH, WIDTH)
        self.target = nn.Linear(WIDTH, WIDTH, bias=False)
        self.verbs = nn.Parameter(torch.randn(6, WIDTH) * .1)
        self.score = nn.Sequential(nn.Linear(WIDTH, 384), nn.SiLU(), nn.Linear(384, 1))

    def forward(self, features):
        state, hand, enemies, potions, choices, targeted = features
        sources = torch.cat((self.source(hand) + self.verbs[0], self.source(potions) + self.verbs[1]), dim=1)
        targets = self.target(enemies)[:, None] * targeted[:, :, None, None]
        moves = (sources[:, :, None] + targets).flatten(1, 2)
        end = self.verbs[3].expand(len(state), 1, -1)
        confirm = self.verbs[5].expand(len(state), 1, -1)
        actions = torch.cat((moves, self.source(potions) + self.verbs[2], end,
                             self.source(choices) + self.verbs[4], confirm), dim=1)
        return self.score(torch.tanh(actions + self.context(state)[:, None])).squeeze(-1)


class MultiTaskValue(nn.Module):
    def __init__(self):
        super().__init__()
        from spirerl.outcomes import WEIGHTS
        self.register_buffer('weights', torch.tensor(WEIGHTS), persistent=False)
        self.value = nn.Sequential(projection(WIDTH), nn.Linear(WIDTH, 1))
        self.auxiliary = nn.Sequential(projection(WIDTH), nn.Linear(WIDTH, 6))

    def forward(self, features):
        return self.value(features.state)
