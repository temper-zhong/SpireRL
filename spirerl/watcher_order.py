"""Learn a relative order over playable Watcher card/target pairs from public features."""
import torch
from torch import nn
import torch.nn.functional as F

from spirerl.sts1 import card_facts


class CardOrder(nn.Module):
    """The parent still decides whether to play a card, use a potion, select, or end."""

    def __init__(self, native):
        super().__init__()
        self.layout = native.OBS_LAYOUT
        self.role = native.CHARACTERS.index('WATCHER') + 1
        self.boss = native.ROOM_NAMES.index('BOSS') + 1
        self.vulnerable = native.MONSTER_BASE + native.MONSTER_STATUS_NAMES.index('VULNERABLE')
        self.weak = native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index('WEAK')
        self.strength = native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index('STRENGTH')
        self.ids = {key: i + 1 for i, key in enumerate(native.CARD_IDS)}
        cols = ('damage', 'hits', 'block', 'draw', 'energy', 'attack', 'power', 'aoe', 'wrath',
                'calm', 'exit_stance', 'retain', 'scry')
        table = torch.tensor(card_facts(native)[:, :, [native.CARD_FACT_NAMES.index(k) for k in cols]])
        self.register_buffer('table', F.pad(table, (0, 0, 1, 0)), persistent=False)
        self.card = nn.Embedding(len(self.ids)+1, 16, padding_idx=0)
        self.encode = nn.Sequential(nn.Linear(16+len(cols)+3, 64), nn.SiLU(), nn.Linear(64, 48))
        self.common = nn.Linear(48+15, 64)
        self.own = nn.Linear(48, 64)
        self.pair = nn.Linear(8, 64)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def block(self, x, key):
        start, count, stride = self.layout[key]
        return x[:, start:start+count*stride].reshape(-1, count, stride)

    def forward(self, x):
        h = self.block(x, 'hand')
        m = self.block(x, 'monsters')
        p = self.block(x, 'player')[:, 0]
        stance = self.block(x, 'class')[:, 0, 1:2]
        calm, wrath, divine = stance == 1, stance == 2, stance == 3
        ids, upgraded = h[..., 0].long(), h[..., 1].long()
        fact = self.table[upgraded, ids]
        hand = self.encode(torch.cat([self.card(ids), fact.asinh(), h[..., 1:4]], -1))
        playable = h[..., 3]
        targeted = h[..., 4:5]
        live = m[..., 6]
        enemy = (m[..., 1] + m[..., 3]) * live
        incoming = m[..., 8] * m[..., 9]
        threat = incoming.sum(1, keepdim=True)
        gap = threat - p[:, 2:3]
        count = live.sum(1, keepdim=True)
        enter = ((fact[..., 8] > 0) | (ids == self.ids['Indignation'])) & ~wrath
        leave = ((fact[..., 9] + fact[..., 10] > 0) | (ids == self.ids['InnerPeace'])
                 | ((ids == self.ids['FearNoEvil']) & (threat > 0)))
        context = torch.cat([p[:, :1]/50, p[:, 2:3]/10, p[:, 3:4], threat/10, gap/10, gap > 0,
                             calm, wrath, divine, count, enemy.sum(1, keepdim=True)/60,
                             (playable * enter).sum(1, keepdim=True),
                             (playable * leave).sum(1, keepdim=True),
                             (playable * fact[..., 0]).sum(1, keepdim=True)/15,
                             x[:, 8:9] == self.boss], 1)
        shared = self.common(torch.cat([context.clamp(-5, 5), (hand * playable[..., None]).sum(1)], 1))
        hits = torch.where(ids == self.ids['BowlingBash'], count, fact[..., 1].clamp_min(1))
        amount = (fact[..., 0] + p[:, self.strength:self.strength+1]).clamp_min(0) * hits
        amount = amount * (1. + wrath + 2. * divine) * (1. - .25 * (p[:, self.weak:self.weak+1] > 0))
        estimated = amount[..., None] * (1. + .5 * (m[:, None, :, self.vulnerable] > 0) * targeted)
        health = enemy[:, None, :] * targeted
        attack = incoming[:, None, :] * targeted
        margin = (estimated - health) * targeted
        pair = torch.stack([health/30, attack/10, estimated/10, margin/10, margin >= 0,
                            attack > 0, targeted * m[:, None, :, 3]/10,
                            ((margin >= 0) * attack)/10], -1)
        scores = self.head(shared[:, None, None] + self.own(hand)[:, :, None] + self.pair(pair.clamp(-5, 5)))
        return scores.flatten(1)


def order_loss(scores, labels, boss):
    """Regret of each candidate relative to the best simulated sequence for this hand."""
    legal = labels.isfinite()
    gaps = (labels.amax(1, keepdim=True) - labels).clamp_max(30.)
    dist = (-gaps / 2.).masked_fill(~legal, -torch.inf).softmax(1)
    logp = scores.float().masked_fill(~legal, -1e8).log_softmax(1)
    # Multiple first moves can lead to the same best sequence.
    weight = 1. + boss.float()
    return (-(dist * logp).sum(1) * weight).sum() / weight.sum()


class GreedyOrder:
    """Use the trained ranker on ordinary card plays, preserving all other greedy choices."""

    def __init__(self, model, scale=1.):
        if not 0 <= scale <= 1:
            raise ValueError('Order mixture must be between zero and one')
        self.model = model
        self.scale = scale

    @torch.inference_mode()
    def choose_many(self, env, slots, logits, mask):
        import numpy as np
        chosen = np.where(mask, logits, -np.inf).argmax(1)
        rows = np.flatnonzero((chosen < 50) & (mask[:, :50].sum(1) > 1))
        if not len(rows):
            return chosen
        x = torch.as_tensor(env.obs[slots[rows]], device=self.model.table.device)
        active = ((self.model.block(x, 'class')[:, 0, 0] == self.model.role)
                  & (self.model.block(x, 'player')[:, 0, 7] == 1) & (x[:, 7] == 1))
        rank = self.model(x).float().cpu().numpy()
        if not np.isfinite(rank).all():
            raise RuntimeError('Nonfinite card order')
        scores = self.scale * rank + (1. - self.scale) * logits[rows, :50]
        action = np.where(mask[rows, :50], scores, -np.inf).argmax(1)
        chosen[rows] = np.where(active.cpu().numpy(), action, chosen[rows])
        return chosen
