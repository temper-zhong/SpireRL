"""Versioned PPO inputs for the native Slay the Spire observation schema."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from external.AscensionAI.scripts.ppo_model import PPOTrainer
from headless import ATTENTIVE, ENCODERS, LEGACY, TACTICAL, TRANSFORMER, STS1_V5, STS1_SHARED
from spirerl.role_support import CHARACTERS


def scale(values):
    return torch.asinh(values) / 3


class EntityFeatures(nn.Module):
    """Combine learned identity and fixed simulator facts, with 0 for an empty slot."""

    def __init__(self, facts, width):
        super().__init__()
        facts = torch.tensor(facts, dtype=torch.float32)
        self.count = facts.shape[-2] + 1
        self.legacy_padding = False
        self.identity = nn.Embedding(self.count, width, padding_idx=0)
        self.project = nn.Linear(facts.shape[-1], width, bias=False)
        self.register_buffer('facts', scale(F.pad(facts, (0, 0, 1, 0))), persistent=False)
        self.register_buffer('lookup', None, persistent=False)

    @torch.no_grad()
    def refresh_lookup(self):
        """Only the immutable rollout snapshot may cache projected entity rows."""
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise RuntimeError('Entity lookup requires a frozen inference snapshot')
        self.lookup = self.identity.weight + self.project(self.facts)
        if not self.legacy_padding:
            self.lookup[..., 0, :].zero_()

    def forward(self, ids, upgraded=None):
        ids = ids.long()
        table = self.lookup
        if table is None:
            empty = ids == 0
            table = self.identity.weight + self.project(self.facts)
        if upgraded is not None:
            ids = ids + self.count * upgraded.long()
            table = table.flatten(0, 1)
        # F.embedding on a composed table bypasses nn.Embedding.padding_idx.
        # Both base and upgraded rows for an empty slot must have zero gradient.
        result = F.embedding(ids, table)
        if self.lookup is not None:
            return result
        if self.legacy_padding:
            return torch.where(empty.unsqueeze(-1), result.detach(), result)
        return result.masked_fill(empty.unsqueeze(-1), 0)


class ObservationFeatures(nn.Module):
    """Encode entities by kind and preserve the positions used by indexed actions."""

    def __init__(self, native, *, attentive=False):
        super().__init__()
        self.layout = dict(native.OBS_LAYOUT)
        self.native_encoder = None
        self.in_features = native.OBS_SIZE
        self.cards = EntityFeatures(native.CARD_FACTS, 16)
        self.relics = EntityFeatures(native.RELIC_FACTS, 12)
        self.potions = EntityFeatures(native.POTION_FACTS, 8)
        self.rooms = nn.Embedding(len(native.ROOM_NAMES) + 1, 4, padding_idx=0)
        self.monsters = nn.Embedding(len(native.MONSTER_NAMES) + 1, 12, padding_idx=0)
        self.intents = nn.Embedding(len(native.INTENT_NAMES) + 1, 6, padding_idx=0)
        self.orbs = nn.Embedding(len(native.ORB_NAMES) + 1, 4, padding_idx=0)
        self.kinds = nn.Embedding(len(native.CHOICE_KINDS), 6, padding_idx=0)
        self.kind_id = {kind: native.CHOICE_KINDS.index(kind)
                        for kind in ('CARD', 'MATCH_CARD', 'RELIC', 'POTION', 'MAP_NODE', 'NEOW_OPTION')}
        self.neow_reward = nn.Embedding(32, 4, padding_idx=0)
        self.neow_drawback = nn.Embedding(16, 4, padding_idx=0)
        self.global_ids = nn.ModuleDict({
            '6': nn.Embedding(len(native.SCREEN_NAMES), 4, padding_idx=0),
            '9': nn.Embedding(len(native.EVENT_NAMES) + 1, 8, padding_idx=0),
            '15': nn.Embedding(len(native.ENCOUNTER_NAMES) + 1, 8, padding_idx=0),
            '26': nn.Embedding(64, 4, padding_idx=0),
            '30': nn.Embedding(8, 4, padding_idx=0),
            '31': nn.Embedding(4, 4, padding_idx=0),
        })
        self.character = nn.Embedding(len(native.CHARACTERS) + 1, 4, padding_idx=0)
        self.stance = nn.Embedding(len(native.STANCE_NAMES), 4)
        self.input_state = nn.Embedding(8, 4, padding_idx=0)
        self.orb_start, self.orb_end = native.CLASS_ORBS, native.CLASS_RETAIN
        # The class block stores ten hand retain flags and one retain count before Nightmare.
        self.nightmare_start = native.CLASS_RETAIN + self.layout['hand'][1] + 1
        self.nightmare_end = self.nightmare_start + 4 * 3
        self.pool_names = ('deck', 'draw', 'discard', 'exhaust')
        self.register_buffer('edge_bits', torch.tensor([1, 2, 4]), persistent=False)
        numbers = [i for i in range(self.layout['global'][2])
                   if str(i) not in self.global_ids and i != 8 and not 17 <= i < 22]
        self.register_buffer('global_numbers', torch.tensor(numbers), persistent=False)
        self.hand_project = nn.Linear(16 + self.layout['hand'][2] - 2, 16)
        self.choice_project = nn.Linear(16 + 12 + 8 + 4 + 6 + 4 + 4 + 5, 12)
        self.monster_project = nn.Linear(12 + 6 + self.layout['monsters'][2] - 2, 16)
        self.queries = nn.ModuleDict({
            kind: nn.Linear(8, width) for kind, width in (('hand', 16), ('choices', 12), ('monsters', 16))
        }) if attentive else None
        with torch.no_grad():
            self.out_features = self(torch.zeros(1, native.OBS_SIZE)).shape[-1]

    def block(self, obs, name):
        offset, rows, width = self.layout[name]
        return obs[:, offset:offset + rows * width].reshape(obs.shape[0], rows, width)

    @staticmethod
    def pool(features, present):
        return features.masked_fill(~present.unsqueeze(-1), 0).sum(dim=1) / (
            present.sum(dim=1, keepdim=True).clamp_min(1).sqrt()
        )

    def slots(self, kind, projection, features, present, context):
        inputs = torch.cat(features, dim=-1) if len(features) > 1 else features[0]
        slots = F.silu(projection(inputs)).masked_fill(~present.unsqueeze(-1), 0)
        indexed = slots.flatten(1)
        if self.queries is None:
            return indexed
        query = self.queries[kind](context).unsqueeze(1)
        relevance = (slots * query).sum(dim=-1) / (slots.shape[-1] ** 0.5)
        weights = relevance.masked_fill(~present, -1e8).softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * slots).sum(dim=1)
        return torch.cat((indexed, pooled), dim=-1)

    def card_and_choice_features(self, card_rows, choices, context):
        present = choices[:, :, 0] != 0
        cached_cpu = self.cards.lookup is not None and choices.device.type == 'cpu'
        # Small CPU combat batches often have no choices. Never fence CUDA
        # or skip the training graph when a minibatch happens to be empty.
        if cached_cpu and not present.any():
            rows = choices.shape[1] + int(self.queries is not None)
            empty = choices.new_zeros((len(choices), rows * self.choice_project.out_features))
            return empty, self.card_features(card_rows)
        # A rollout has 64 choice positions per game but only a few are live.
        # Compact lookups only. Keep the original projection and attention
        # shapes, since changing the matrix shape can perturb FP32 ties.
        compact = cached_cpu and len(choices) > 4
        if compact:
            active = present.nonzero(as_tuple=True)
            choices = choices[active].unsqueeze(0)
        kind, item = choices[:, :, 0], choices[:, :, 1]
        is_card = kind == self.kind_id['CARD']
        has_card = is_card | (kind == self.kind_id['MATCH_CARD'])
        has_relic = kind == self.kind_id['RELIC']
        has_potion = kind == self.kind_id['POTION']
        is_map = kind == self.kind_id['MAP_NODE']
        is_neow = kind == self.kind_id['NEOW_OPTION']
        if compact:
            hand, *others = self.card_features(card_rows)
            choice_cards = self.cards(item * has_card, choices[:, :, 2] * is_card)
        else:
            card_choices = torch.stack((item * has_card, choices[:, :, 2] * is_card), dim=-1)
            hand, choice_cards, *others = self.card_features([card_rows[0], card_choices, *card_rows[1:]])
        choice_numeric = torch.stack((
            item * ~(has_card | has_relic | has_potion | is_neow),
            choices[:, :, 2] * ~(is_card | is_map | is_neow),
            *choices[:, :, 3:].unbind(dim=-1),
        ), dim=-1)
        fields = (
            choice_cards, self.relics(item * has_relic), self.potions(item * has_potion),
            self.rooms((choices[:, :, 2] * is_map).long()), self.kinds(kind.long()),
            self.neow_reward((item * is_neow).long()),
            self.neow_drawback((choices[:, :, 2] * is_neow).long()), scale(choice_numeric),
        )
        if compact:
            full = choices.new_zeros((*present.shape, self.choice_project.in_features))
            full[active] = torch.cat(fields, dim=-1).squeeze(0)
            fields = (full,)
        features = self.slots('choices', self.choice_project, fields, present, context)
        return features, (hand, *others)

    def card_features(self, rows):
        ids, upgrades = torch.cat(rows, dim=1).unbind(dim=-1)
        return self.cards(ids, upgrades).split([r.shape[1] for r in rows], dim=1)

    def refresh_native_encoder(self, module):
        """Bind current frozen CPU embedding views, including replacement lookup buffers."""
        if self.training or self.queries is None or self.cards.lookup is None or self.cards.lookup.is_cuda:
            raise RuntimeError('Native features require a frozen structured-v2 CPU snapshot')
        tables = {name: getattr(self, name).weight.numpy() for name in (
            'rooms', 'monsters', 'intents', 'orbs', 'kinds', 'neow_reward', 'neow_drawback',
            'character', 'stance', 'input_state')}
        tables.update({key: layer.weight.numpy() for key, layer in self.global_ids.items()})
        tables.update(cards=self.cards.lookup.flatten(0, 1).numpy(), relics=self.relics.lookup.numpy(),
                      potions=self.potions.lookup.numpy())
        self.native_encoder = module.Encoder(tables)

    def _native_forward(self, obs):
        obs = obs.contiguous()
        choices_present, *arrays = self.native_encoder.pack(obs.numpy(), scale(obs).numpy())
        (base, context, nodes, hand, choices, foes, has_hand, has_choice, has_foe,
         relics, *piles, counts) = map(torch.from_numpy, arrays)
        denominators = counts.sqrt()
        choice_features = (self.slots('choices', self.choice_project, (choices,), has_choice, context)
                           if choices_present else obs.new_zeros((len(obs), (choices.shape[1] + 1) * 12)))
        return torch.cat((
            base, relics.sum(dim=1) / denominators[:, :1], nodes,
            self.slots('hand', self.hand_project, (hand,), has_hand, context),
            choice_features, self.slots('monsters', self.monster_project, (foes,), has_foe, context),
            *(pile.sum(dim=1) / denominators[:, i:i+1] for i, pile in enumerate(piles, 1)),
        ), dim=-1)

    def forward(self, obs):
        if self.native_encoder is not None:
            return self._native_forward(obs)
        global_state = self.block(obs, 'global').squeeze(1)
        player = self.block(obs, 'player').squeeze(1)
        cls = self.block(obs, 'class').squeeze(1)
        relics = self.block(obs, 'relics')
        hand = self.block(obs, 'hand')
        choices = self.block(obs, 'choices')
        monsters = self.block(obs, 'monsters')
        map_nodes = self.block(obs, 'map')
        orbs = cls[:, self.orb_start:self.orb_end].reshape(obs.shape[0], -1, 3)
        nightmares = cls[:, self.nightmare_start:self.nightmare_end].reshape(obs.shape[0], -1, 3)
        context = scale(torch.cat((global_state[:, :5], player[:, 2:5]), dim=-1)) if self.queries is not None else None

        card_rows = [hand[:, :, :2], nightmares[:, :, :2],
                     *(self.block(obs, name) for name in self.pool_names)]
        choice_features, (hand_cards, nightmare_cards, *pile_cards) = self.card_and_choice_features(
            card_rows, choices, context)
        monster_features = self.slots('monsters', self.monster_project, (
            self.monsters(monsters[:, :, 0].long()), self.intents(monsters[:, :, 7].long()),
            scale(torch.cat((monsters[:, :, 1:7], monsters[:, :, 8:]), dim=-1)),
        ), monsters[:, :, 0] != 0, context)
        relic_features = torch.cat((self.relics(relics[:, :, 0]), scale(relics[:, :, 1:])), dim=-1)
        edge_features = (map_nodes[:, :, 1:].long() & self.edge_bits) != 0
        return torch.cat((
            scale(global_state.index_select(1, self.global_numbers)), self.rooms(global_state[:, 8].long()),
            *(embedding(global_state[:, int(i)].long()) for i, embedding in self.global_ids.items()),
            self.potions(global_state[:, 17:22]).flatten(1),
            scale(player[:, :7]), self.input_state(player[:, 7].long()), scale(player[:, 8:]),
            self.character(cls[:, 0].long()), self.stance(cls[:, 1].long()), scale(cls[:, 2:3]),
            self.orbs(orbs[:, :, 0].long()).flatten(1), scale(orbs[:, :, 1:]).flatten(1),
            scale(cls[:, self.orb_end:self.nightmare_start]), nightmare_cards.flatten(1),
            scale(nightmares[:, :, 2]).flatten(1), scale(cls[:, self.nightmare_end:]),
            self.pool(relic_features, relics[:, :, 0] != 0),
            torch.cat((self.rooms(map_nodes[:, :, 0].long()), edge_features), dim=-1).flatten(1),
            self.slots('hand', self.hand_project, (hand_cards, scale(hand[:, :, 2:])), hand[:, :, 0] != 0, context),
            choice_features, monster_features,
            *(self.pool(cards, rows[:, :, 0] != 0)
              for cards, rows in zip(pile_cards, card_rows[2:], strict=True)),
        ), dim=-1)


def native_signature(native):
    tables = ('CARD_IDS', 'RELIC_NAMES', 'POTION_NAMES', 'MONSTER_NAMES', 'INTENT_NAMES', 'ROOM_NAMES',
              'EVENT_NAMES', 'ENCOUNTER_NAMES', 'CHOICE_KINDS', 'SCREEN_NAMES', 'CHARACTERS',
              'STANCE_NAMES', 'ORB_NAMES', 'PLAYER_STATUS_NAMES', 'MONSTER_STATUS_NAMES')
    schema = [native.OBS_VERSION, native.OBS_LAYOUT, native.N_ACTIONS, native.ACT_PLAY, native.ACT_CHOOSE,
              *(list(getattr(native, name)) for name in tables)]
    digest = sha256(json.dumps(schema, sort_keys=True).encode())
    for facts in (native.CARD_FACTS, native.RELIC_FACTS, native.POTION_FACTS):
        digest.update(facts.tobytes())
    return digest.hexdigest()


class ActorCriticFeatures(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.critic = deepcopy(actor)
        for layer in self.critic:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    def forward(self, features):
        return torch.cat((self.actor(features), self.critic(features)), dim=-1)


class RoutedHead(nn.Linear):
    def __init__(self, width, outputs, start):
        super().__init__(width, outputs)
        self.start = start

    def forward(self, features):
        return super().forward(features[..., self.start:self.start + self.in_features])


@torch.inference_mode()
def predict_head(policy, observations, *, value=False):
    """Evaluate one head on raw observations, skipping the other v2 trunk."""
    encoded = policy.encode(observations)
    head = policy.value_head if value else policy.policy_head
    if isinstance(head, RoutedHead):
        extractor, trunks = policy.shared
        inputs = torch.as_tensor(encoded, dtype=torch.float32, device=policy.device)
        trunk = trunks.critic if value else trunks.actor
        return F.linear(trunk(extractor(inputs)), head.weight, head.bias)
    return head(policy.features(encoded))


class HeadlessTrainer(PPOTrainer):
    def __init__(self, native, checkpoint, *, encoder=None, device='cpu', character=None, resume_training=False,
                 sts1_fixes=None):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.is_file() else None
        saved_encoder = state.get('observation_encoder', LEGACY) if state is not None else None
        self.encoder = encoder or saved_encoder or LEGACY
        saved_fixes = (state or {}).get('sts1_fixes', False)
        if state is not None and sts1_fixes is not None and sts1_fixes != saved_fixes:
            raise ValueError('STS1 feature settings differ from the checkpoint')
        self.sts1_fixes = saved_fixes if sts1_fixes is None else sts1_fixes
        if self.encoder in (STS1_V5, STS1_SHARED):
            if sts1_fixes is False or (state is not None and not saved_fixes):
                raise ValueError('This encoder requires the corrected STS1 contract')
            self.sts1_fixes = True
        if self.sts1_fixes and self.encoder not in (TACTICAL, STS1_V5, STS1_SHARED):
            raise ValueError('STS1 adjustments require V4 or V5')
        if self.encoder not in (*ENCODERS, TRANSFORMER, TACTICAL, STS1_V5, STS1_SHARED) or (state is not None and self.encoder != saved_encoder):
            raise ValueError(f'Checkpoint encoder {saved_encoder!r} does not match {self.encoder!r}: {checkpoint}')
        self.signature = native_signature(native) if self.encoder != LEGACY else None
        if self.encoder in (STS1_V5, STS1_SHARED):
            from spirerl.sts1 import contract_signature
            self.signature = contract_signature(native, self.signature)
        default_role = 'SHARED' if self.encoder == STS1_SHARED else 'IRONCLAD'
        self.character_name = character or (state or {}).get('character', default_role)
        if self.encoder == STS1_SHARED:
            if self.character_name == 'SILENT':
                self.character_name = 'THE_SILENT'
            if self.character_name not in (*CHARACTERS, 'SHARED'):
                raise ValueError('Unknown character for STS1 shared policy')
        self.observation_size = native.OBS_SIZE
        if state is not None and (
            (state.get('character', 'IRONCLAD') != self.character_name
             and not (self.encoder in (TRANSFORMER, STS1_SHARED) and state.get('character') == 'SHARED'))
            or state.get('observation_size') != self.observation_size
            or state.get('native_observation_signature') != self.signature
        ):
            raise ValueError(f'Checkpoint character or native observation schema does not match: {checkpoint}')
        transformer = self.encoder in (TRANSFORMER, TACTICAL, STS1_V5, STS1_SHARED)
        extractor = (ObservationFeatures(native, attentive=self.encoder == ATTENTIVE)
                     if not transformer and self.encoder != LEGACY else None)
        self.zero_entity_padding = transformer or extractor is not None and (
            state is None or resume_training or state.get('zero_entity_padding', False)
        )
        super().__init__(extractor.out_features if extractor else native.OBS_SIZE, native.N_ACTIONS, device=device,
                         lr=1e-4, gamma=0.995, batch_size=256, clip_range=0.15,
                         net_arch=tuple((state or {}).get('net_arch', (256, 256))),
                         activation=(state or {}).get('activation', 'tanh'))
        if transformer:
            from spirerl.transformer import EntityTransformer, PointerHead, MultiTaskValue, WIDTH, DEPTH
            self.net_arch = (WIDTH,) * DEPTH
            self.activation = 'gelu'
            self.ent_coef = 0.003
            self.batch_size = 64
            if self.encoder in (STS1_V5, STS1_SHARED):
                from spirerl.v5 import SpireEncoder, SpireValue
                from spirerl.tactical import TacticalHead
                shared = self.encoder == STS1_SHARED
                self.shared = SpireEncoder(native, self.character_name, shared=shared).to(self.device)
                self.policy_head = TacticalHead(native).to(self.device)
                self.value_head = SpireValue().to(self.device)
                self.batch_size, self.n_epochs = 128, 1 if shared else 3
            elif self.encoder == TACTICAL:
                from spirerl.tactical import TacticalEncoder, TacticalHead, ProgressValue
                self.shared = TacticalEncoder(native, sts1_fixes=self.sts1_fixes).to(self.device)
                self.policy_head = TacticalHead(native).to(self.device)
                self.value_head = ProgressValue().to(self.device)
                self.batch_size, self.n_epochs = 128, 3
            else:
                self.shared = EntityTransformer(native).to(self.device)
                self.policy_head = PointerHead(native).to(self.device)
                self.value_head = MultiTaskValue().to(self.device)
            self.optimizer = torch.optim.Adam(
                [*self.shared.parameters(), *self.policy_head.parameters(), *self.value_head.parameters()], lr=1e-4,
            )
        elif self.encoder == ATTENTIVE:
            width = self.policy_head.in_features
            self.shared = nn.Sequential(extractor.to(self.device), ActorCriticFeatures(self.shared))
            self.policy_head = RoutedHead(width, native.N_ACTIONS, 0).to(self.device)
            self.value_head = RoutedHead(width, 1, width).to(self.device)
            self.optimizer = torch.optim.Adam(
                [*self.shared.parameters(), *self.policy_head.parameters(), *self.value_head.parameters()], lr=1e-4,
            )
        elif extractor is not None:
            # Keep the existing PPO update and make the encoder trainable with the policy and critic.
            self.shared = nn.Sequential(extractor.to(self.device), *self.shared)
            self.optimizer.add_param_group({'params': extractor.parameters()})
        if state is not None:
            self.shared.load_state_dict(state['shared'])
            self.policy_head.load_state_dict(state['policy_head'])
            self.value_head.load_state_dict(state['value_head'])
            # A specialist inherits every learned tensor but starts its own optimizer.
            fork = (self.encoder == STS1_SHARED and state['character'] == 'SHARED'
                    and self.character_name != 'SHARED')
            if not fork:
                self.optimizer.load_state_dict(state['optimizer'])
                self.total_updates = state['total_updates']
            if extractor is not None:
                # Older checkpoints can have nonzero weights and Adam moments at ID 0.
                with torch.no_grad():
                    for entity in (extractor.cards, extractor.relics, extractor.potions):
                        # Preserve historical predictions when reproducing an old evaluation.
                        entity.legacy_padding = not self.zero_entity_padding
                        weight = entity.identity.weight
                        if self.zero_entity_padding:
                            weight[0].zero_()
                        for moment in self.optimizer.state.get(weight, {}).values():
                            if torch.is_tensor(moment) and moment.shape == weight.shape:
                                moment[0].zero_()

    def encode(self, observations, out=None):
        if self.encoder == LEGACY:
            encoded = np.arcsinh(observations, out=out)
            encoded /= 3.0
            return encoded
        if out is not None:
            np.copyto(out, observations)
            return out
        return observations

    def features(self, observations):
        return self.shared(torch.as_tensor(observations, dtype=torch.float32, device=self.device))

    def teach_online(self, observations, masks, actions, weights, rollout_logits, *,
                     epochs, learning_rate, anchor_weight=2.0):
        """Train only the policy head, anchoring to the legal distribution before PPO."""
        allowed = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        targets = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            features = self.features(self.encode(observations))
            prior = torch.as_tensor(rollout_logits, dtype=torch.float32, device=self.device)
            prior = prior.masked_fill(~allowed, -1e8).softmax(dim=-1)
        # Reuse the checkpointed Adam state. None gradients keep the encoder and
        # critic (including their optimizer moments) unchanged during this step.
        rates = [group['lr'] for group in self.optimizer.param_groups]
        try:
            self.set_lr(learning_rate)
            for _ in range(epochs):
                self.optimizer.zero_grad(set_to_none=True)
                logits = self.policy_head(features).masked_fill(~allowed, -1e8)
                log_probs = logits.log_softmax(dim=-1)
                nll = F.nll_loss(log_probs, targets, reduction='none')
                imitation = (nll * weights).sum() / weights.sum().clamp_min(1)
                kl = F.kl_div(log_probs, prior, reduction='batchmean')
                loss = imitation + anchor_weight * kl
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy_head.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
            return loss.item(), kl.item()
        finally:
            for group, rate in zip(self.optimizer.param_groups, rates, strict=True):
                group['lr'] = rate

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save({
            'shared': self.shared.state_dict(), 'policy_head': self.policy_head.state_dict(),
            'value_head': self.value_head.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'total_updates': self.total_updates, 'lr': self.get_lr(), 'ent_coef': self.ent_coef,
            'bc_coef': self.bc_coef, 'net_arch': self.net_arch, 'activation': self.activation,
            'character': self.character_name, 'observation_size': self.observation_size,
            'observation_encoder': self.encoder, 'native_observation_signature': self.signature,
            **({'sts1_fixes': True} if self.sts1_fixes else {}),
            'zero_entity_padding': self.zero_entity_padding,
        }, temporary)
        os.replace(temporary, path)
