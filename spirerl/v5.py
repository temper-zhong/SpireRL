"""Role-specific STS1 policy and value heads. Only public observations enter the model."""
import torch
from torch import nn

from spirerl.outcomes import V5_TARGETS
from spirerl.tactical import TacticalEncoder, TacticalFeatures, ProgressValue
from spirerl.transformer import WIDTH, projection


class SpireValue(ProgressValue):
    def __init__(self):
        super().__init__()
        self.auxiliary = nn.Sequential(projection(WIDTH), nn.Linear(WIDTH, len(V5_TARGETS)))
        # The four local targets have supervision from the first batch.
        self.weights = torch.cat((self.weights, torch.tensor([.08, .08, .10, .08])))


class SpireEncoder(TacticalEncoder):
    def __init__(self, native, role, *, shared=False):
        if not shared and role not in ('DEFECT', 'WATCHER'):
            raise ValueError('V5 requires a separate DEFECT or WATCHER policy')
        super().__init__(native, sts1_fixes=True)
        self.shared_roles = shared
        if shared:
            self.watcher_id = native.CHARACTERS.index('WATCHER') + 1
            self.defect_id = native.CHARACTERS.index('DEFECT') + 1
            self.strikes = torch.tensor([native.CARD_IDS.index('Strike_' + key) + 1 for key in 'RGBP'])
            self.defends = torch.tensor([native.CARD_IDS.index('Defend_' + key) + 1 for key in 'RGBP'])
        self.watcher = role == 'WATCHER'
        self.ids = {k: i+1 for i, k in enumerate(native.CARD_IDS)}
        self.focus = native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index('FOCUS')
        self.artifact = native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index('ARTIFACT')
        self.weak = native.N_PLAYER_BASE + native.PLAYER_STATUS_NAMES.index('WEAK')
        self.wrath = native.STANCE_NAMES.index('WRATH')
        self.calm = native.STANCE_NAMES.index('CALM')
        self.lightning = native.ORB_NAMES.index('LIGHTNING') + 1
        self.situation = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, WIDTH))

    def strategy(self, obs):
        base = super().strategy(obs)
        if self.shared_roles:
            role = self.block(obs, 'class')[:, 0, :1]
            return (base + (role == self.watcher_id) * self._bonus(obs, True)
                    + (role == self.defect_id) * self._bonus(obs, False))
        return base + self._bonus(obs, self.watcher)

    def _bonus(self, obs, watcher):
        choices = self.block(obs, 'choices')
        card = choices[..., 0] == self.kind['CARD']
        item = choices[..., 1]
        deck = self.block(obs, 'deck')[..., 0]
        screen = obs[:, 6:7]
        acquire = (screen == self.screen_ids['REWARDS']) | (screen == self.screen_ids['SHOP'])
        upgrade = (screen == self.screen_ids['CARD_SELECT']) & (obs[:, 26:27] == 3)
        ids = self.ids
        if watcher:
            # The cost reduction on Eruption+ frees one energy for a stance exit.
            boost = (3.5 * (item == ids['Eruption']) + 1.3 * (item == ids['Vigilance'])
                     + 1.3 * (item == ids['Adaptation']))
            synergy = (1.2 * (item == ids['InnerPeace']) + 1.1 * (item == ids['FearNoEvil'])
                       + .8 * (item == ids['EmptyFist']) + .9 * (item == ids['EmptyBody'])
                       + 1.1 * (item == ids['MentalFortress']) + 1.2 * (item == ids['Adaptation']))
        else:
            capacity = (deck == ids['Capacitor']).any(1, keepdim=True)
            scaling = (deck == ids['Defragment']).any(1, keepdim=True)
            boost = (1.35 * (item == ids['Zap']) + 1.25 * (item == ids['Dualcast'])
                     + 1.6 * (item == ids['Defragment']))
            synergy = (1.1 * (item == ids['Glacier']) + .9 * (item == ids['Coolheaded'])
                       + .9 * (item == ids['Electrodynamics']) + .8 * (item == ids['Capacitor'])
                       - 2.4 * (item == ids['Consume']) * ~capacity
                       - 1.2 * ((item == ids['Reprogram']) | (item == ids['Hyperbeam'])) * scaling)
        return card * (acquire * synergy + upgrade * boost)

    def resources(self, obs, context):
        if not self.shared_roles:
            return self._resources(obs, context, self.watcher)
        # The native class token follows every observation through shuffling.
        # A mixed PPO minibatch must never depend on the last collected role.
        role = self.block(obs, 'class')[:, 0, :1]
        w = self._resources(obs, context, True)
        d = self._resources(obs, context, False)
        generic = torch.cat((d[0][:, :6], torch.zeros_like(d[0][:, 6:])), 1)
        return tuple(torch.where(role == self.watcher_id, a,
                                 torch.where(role == self.defect_id, b,
                                             generic if i == 0 else torch.zeros_like(b)))
                     for i, (a, b) in enumerate(zip(w, d, strict=True)))

    def _resources(self, obs, context, watcher):
        hand = self.block(obs, 'hand')
        player = self.block(obs, 'player')[:, 0]
        cls = self.block(obs, 'class')[:, 0]
        foes = self.block(obs, 'monsters')
        card = hand[..., 0].long()
        fact = self.ratings[hand[..., 1].long(), card]
        usable = hand[..., 3].bool()
        live = foes[..., 6].bool()
        total = (foes[..., 1] + foes[..., 3]).masked_fill(~live, 0)
        health = total.sum(1, keepdim=True)
        count = live.sum(1, keepdim=True)
        energy = player[:, 3:4]
        incoming = (foes[..., 8] * foes[..., 9]).sum(1, keepdim=True)
        gap = (incoming - player[:, 2:3]).clamp_min(0)
        danger = gap >= obs[:, :1].clamp_min(1)
        boss = obs[:, 8:9] == self.rooms['BOSS']
        ids = self.ids
        if watcher:
            wrath, calm = cls[:, 1:2] == self.wrath, cls[:, 1:2] == self.calm
            # Native intent already includes Wrath. Eruption's own hit precedes
            # the stance change. Never double the displayed damage a second time.
            leave = (fact[..., 4] > 0) | (fact[..., 5] > 0) | (card == ids['InnerPeace'])
            if self.shared_roles:
                attacking = (live & (foes[..., 9] > 0)).any(1, keepdim=True)
                leave = leave | ((card == ids['FearNoEvil']) & attacking)
            exits = (leave & usable).any(1, keepdim=True)
            enter = fact[..., 6] > 0
            if self.shared_roles:
                # Indignation enters immediately. Vengeance takes effect next turn.
                enter = enter | ((card == ids['Indignation']) & ~wrath)
            cost = hand[..., 2].clamp_min(0)
            cheap = cost.masked_fill(~(leave & usable), 99.).amin(1, keepdim=True)
            can_exit = energy - cost + 2. * calm >= cheap
            unsafe = (incoming * 2 > player[:, 2:3]) & ~wrath
            delta = (leave * wrath * ((gap > 0) * 1.6 + danger * 2.)
                     + (card == ids['InnerPeace']) * (~calm * .9 + wrath * 1.4)
                     + enter * (1.2 * can_exit - 1.7 * unsafe * ~can_exit))
            # Fear No Evil depends on the selected enemy's own intent.
            target = (card == ids['FearNoEvil'])[..., None] * (foes[:, None, :, 9] > 0) * (
                .8 + 2.2 * wrath[:, :, None] * (gap[:, :, None] > 0))
            end = -2. * wrath * exits * (gap > 0)
            extra = [wrath, calm, exits, (usable & enter).any(1, keepdim=True),
                     (usable & leave).sum(1, keepdim=True) / 3., (wrath * gap) / 20.]
        else:
            orbs = cls[:, self.orb:self.orb+self.max_orbs*self.orb_width].reshape(len(obs), self.max_orbs, -1)
            slots = cls[:, 2:3]
            occupied = (orbs[..., 0] > 1).sum(1, keepdim=True)
            focus = player[:, self.focus:self.focus+1]
            lightning = ((orbs[..., 0] == self.lightning) * orbs[..., 1]).sum(1, keepdim=True)
            first = orbs[:, :1, 0]
            evoke = orbs[:, :1, 2]
            scarce = (slots <= 1) & (slots > 0)
            penalty = (card == ids['Consume']) * (3.8 * scarce + 3. * (slots == 0))
            drain = ((card == ids['Reprogram']) | (card == ids['Hyperbeam']))
            blocked = player[:, self.artifact:self.artifact+1] > 0
            lethal = (first == self.lightning) & (count == 1) & (2 * evoke >= health)
            defense = (first == self.frost) & (context[:, 2:3] > 0)
            delta = ((card == ids['Dualcast']) * (4. * lethal + 2. * defense - 3. * (first <= 1))
                     + (card == ids['Capacitor']) * (slots < 3) * 1.8
                     + (card == ids['Defragment']) * (occupied >= 2) * 1.1
                     - drain * (occupied > 0) * ~blocked * 1.2 - penalty)
            target = torch.zeros_like(foes[:, None, :, 0])
            end = -2. * lethal * ((card == ids['Dualcast']) & usable).any(1, keepdim=True)
            extra = [focus / 5., slots / 5., occupied / 5., lightning / 12., evoke / 16., context[:, 3:4]]

        common = [boss, count / 3., health / 100., danger, player[:, self.weak:self.weak+1] > 0, energy / 3.]
        features = torch.cat(common + extra, 1).float().clamp(-3, 3)
        return features, (delta[..., None] + target).flatten(1), end

    def forward(self, obs, *, capacity=None):
        features = super().forward(obs, capacity=capacity)
        resource, moves, end = self.resources(obs, features.context)
        state = features.state + self.situation(resource)
        p = features.prior
        prior = torch.cat((p[:, :50] + moves, p[:, 50:80], p[:, 80:81] + end, p[:, 81:]), 1)
        return TacticalFeatures(features.entities._replace(state=state), prior, features.context)
