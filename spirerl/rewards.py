"""Reward functions for the native simulator's global observation block."""
from functools import partial

import numpy as np


def smoke_bomb_uses(native, before, actions):
    """Identify escape attempts before VecEnv replaces the inventory or resets a slot."""
    use = (actions >= native.ACT_POTION) & (actions < native.ACT_DISCARD) & (before[:, 7] == 1)
    if use.any():
        slots = (actions[use] - native.ACT_POTION) // native.OBS_LAYOUT['monsters'][1]
        use[use] = before[use, 17 + slots] == native.POTION_NAMES.index('Smoke Bomb') + 1
    return use


def baseline(before, after, terminated, won, *, escaped=False):
    hp_change = after[:, 0] - before[:, 0]
    return (
        0.5 * (after[:, 3] - before[:, 3])
        + 2.0 * (after[:, 4] - before[:, 4])
        + 0.025 * np.clip(hp_change, -100, 20)
        + 0.2 * ((before[:, 7] == 1) & (after[:, 7] == 0) & (after[:, 0] > 0) & np.logical_not(escaped))
        + np.where(terminated, np.where(won, 25.0, -6.0), 0.0)
        - 0.002
    )


def v2(before, after, terminated, won, *, elite_room, boss_room, escaped=False):
    """Port the existing real-game _compute_v2 formula to simulator observations."""
    hp, max_hp = after[:, 0], after[:, 1]
    hp_ratio = hp / np.maximum(1, max_hp)
    floor = after[:, 3]
    in_battle = after[:, 7] == 1
    fight_ended = (before[:, 7] == 1) & ~in_battle & ~terminated & np.logical_not(escaped)
    room = before[:, 8]
    combat_bonus = hp_ratio + 2.0 * (room == elite_room) + 5.0 * (room == boss_room)
    defeat = -5.0 - 5.0 * (1.0 - np.clip(floor / 50.0, 0.0, 1.0))
    return (
        0.5 * (floor > before[:, 3])
        - 0.02 * np.maximum(0, before[:, 0] - hp) * in_battle
        + combat_bonus * fight_ended
        + np.where(terminated, np.where(won, 50.0 + 50.0 * hp_ratio, defeat), 0.0)
    )


def get_reward(name, native):
    if name == 'baseline':
        return baseline
    if name == 'v2':
        # Observation IDs are one-based; ROOM_NAMES indexes raw enum values.
        return partial(v2, elite_room=native.ROOM_NAMES.index('ELITE') + 1,
                       boss_room=native.ROOM_NAMES.index('BOSS') + 1)
    raise ValueError(f'Unknown reward: {name}')
