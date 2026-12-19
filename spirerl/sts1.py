"""Explicit STS1 sts_lightspeed schema-3 adaptation for a separate V4 experiment."""

import hashlib
import json

import numpy as np


# These are unconditional base/upgrade amounts before modifiers. Extracted
# CARD_FACTS has some presence flags instead of signed quantities. Keep the
# native array untouched so old checkpoints retain their original features.
AMOUNTS = {
    # BattleContext.cpp, DebuffPlayer<FOCUS>. Artifact may prevent the debuff.
    'Hyperbeam': ('self_Focus', (-3, -3)),
    'Reprogram': ('self_Focus', (-1, -2)),
    # Watcher.cpp, GainEnergy and DrawCards.
    'Miracle': ('energy', (1, 2)),
    'EmptyMind': ('draw', (2, 3)),
}


def card_facts(native):
    layout = native.OBS_LAYOUT
    offsets = (native.ACT_PLAY, native.ACT_POTION, native.ACT_DISCARD, native.ACT_END_TURN,
               native.ACT_CHOOSE, native.ACT_CONFIRM, native.N_ACTIONS)
    if (native.OBS_VERSION != 3 or layout['global'] != (0, 1, 32)
            or offsets != (0, 50, 75, 80, 81, 145, 146)
            or layout['choices'][1:] != (64, 6) or layout['hand'][1:] != (10, 6)
            or layout['monsters'][1] != 5 or native.ORB_NAMES[0] != 'EMPTY'
            or tuple(native.STANCE_NAMES) != ('NEUTRAL', 'CALM', 'WRATH', 'DIVINITY')
            or native.ROOM_NAMES.index('ELITE') != 3 or native.ROOM_NAMES.index('BOSS') != 6):
        raise ValueError('Unsupported STS1 observation, action or enum contract')
    facts = np.array(native.CARD_FACTS, dtype=np.float32, copy=True)
    if facts.shape != (2, len(native.CARD_IDS), len(native.CARD_FACT_NAMES)):
        raise ValueError('Unexpected STS1 card table')
    for card, (field, values) in AMOUNTS.items():
        facts[:, native.CARD_IDS.index(card), native.CARD_FACT_NAMES.index(field)] = values
    return facts


def isolated_offer(choices, legal, card, skip):
    """In REWARDS, SKIP leaves the entire screen. Only one offer may remain."""
    # choices[..., 3] is the zero-based reward group for CARD, not its upgrade flag.
    # The native list renumbers remaining groups from zero after each pickup.
    other = legal & ~(card | skip)
    multi = card & (choices[..., 3] != 0)
    return card.any(1) & skip.any(1) & ~(other | multi).any(1)


def contract_signature(native, base):
    """Also pin field names, offsets, and the effective table used by V5."""
    meta = [base, native.CARD_FACT_NAMES, native.POTION_FACT_NAMES, native.RELIC_FACT_NAMES,
            native.CLASS_ORBS, native.CLASS_RETAIN, native.ORB_W, native.MAX_ORBS,
            native.MONSTER_BASE, native.N_PLAYER_BASE, native.ACT_POTION, native.ACT_DISCARD,
            native.ACT_END_TURN, native.ACT_CONFIRM]
    digest = hashlib.sha256(json.dumps(meta).encode())
    digest.update(card_facts(native).tobytes())
    return digest.hexdigest()
