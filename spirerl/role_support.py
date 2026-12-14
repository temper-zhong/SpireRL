"""Character support installed before importing the upstream training scripts.

Ironclad keeps its original 717-feature encoder and checkpoint compatibility.
Other characters start independent models with visible stance/orb/card features.
"""
from __future__ import annotations

import hashlib
import numpy as np

CHARACTERS = ('IRONCLAD', 'THE_SILENT', 'DEFECT', 'WATCHER')
BASE_SIZE = 717
EXTRA_SIZE = 4 + 10 * 8 + 3 + 32 + 32 + 10
ROLE_SIZE = BASE_SIZE + EXTRA_SIZE


def identity_vector(value, size=4):
    raw = hashlib.sha256(str(value).encode('utf-8')).digest()
    vector = np.frombuffer(raw[:size * 2], dtype='<u2').astype(np.float32) / 32767.5 - 1
    return vector / (np.linalg.norm(vector) + 1e-8)


def extras(gs):
    result = np.zeros(EXTRA_SIZE, dtype=np.float32)
    if gs is None:
        return result
    stance = str(getattr(gs, 'stance', 'Neutral'))
    stances = ('Neutral', 'Wrath', 'Calm', 'Divinity')
    if stance in stances:
        result[stances.index(stance)] = 1
    player = getattr(gs, 'player', None)
    for i, orb in enumerate(list(getattr(player, 'orbs', []) or [])[:10]):
        offset = 4 + i * 8
        kind = str(getattr(orb, 'orb_id', '') or '')
        kinds = ('Empty', 'Lightning', 'Frost', 'Dark', 'Plasma')
        result[offset] = 1
        if kind in kinds:
            result[offset + 1 + kinds.index(kind)] = 1
        result[offset + 6] = float(getattr(orb, 'passive_amount', 0) or 0) / 30
        result[offset + 7] = float(getattr(orb, 'evoke_amount', 0) or 0) / 60
    powers = list(getattr(player, 'powers', []) or [])
    amounts = {str(getattr(p, 'power_id', '') or ''): float(getattr(p, 'amount', 0) or 0) for p in powers}
    result[84:87] = [amounts.get('Focus', 0) / 10, amounts.get('Mantra', 0) / 10,
                     float(getattr(gs, 'max_orbs', 0) or 0) / 10]
    # Deck identity uses visible unordered counts; never the shuffled draw order.
    for card in list(getattr(gs, 'deck', []) or []):
        digest = hashlib.sha256(str(card.card_id).encode('utf-8')).digest()
        result[87 + digest[0] % 32] += 0.2
    for power in powers:
        digest = hashlib.sha256(str(power.power_id).encode('utf-8')).digest()
        result[119 + digest[0] % 32] += float(getattr(power, 'amount', 0) or 0) / 20
    for i, card in enumerate(list(getattr(gs, 'hand', []) or [])[:10]):
        result[151 + i] = float(getattr(card, 'magic_number', 0) or 0) / 20
    return np.nan_to_num(result)


def configure(character):
    if character not in CHARACTERS:
        raise ValueError(f'Unsupported character: {character}')
    if character == 'IRONCLAD':
        return BASE_SIZE
    from spirecomm.spire.game import Game
    from spirecomm.spire.card import Card
    import obs_encoder as encoder
    original_card = Card.from_json.__func__
    original_game = Game.from_json.__func__

    def card_from_json(cls, raw):
        card = original_card(cls, raw)
        for field in ('damage', 'block', 'magic_number', 'base_damage', 'base_block'):
            setattr(card, field, raw.get(field, 0))
        card.visible_numbers_available = 'damage' in raw
        return card

    def game_from_json(cls, raw, commands):
        game = original_game(cls, raw, commands)
        game.stance = raw.get('stance', 'Neutral')
        game.max_orbs = raw.get('max_orbs', 0)
        return game

    Card.from_json = classmethod(card_from_json)
    Game.from_json = classmethod(game_from_json)
    old_numbers = encoder._card_damage_block
    def numbers(card):
        if getattr(card, 'visible_numbers_available', False):
            return float(card.damage or 0), float(card.block or 0)
        return old_numbers(card)
    encoder._card_damage_block = numbers
    encoder._card_embed = identity_vector
    original_encode = encoder.encode_game_state
    encoder.OBS_SIZE = ROLE_SIZE
    def encode(game):
        obs = original_encode(game)
        obs[BASE_SIZE:] = extras(game)
        return obs
    encoder.encode_game_state = encode
    return ROLE_SIZE
