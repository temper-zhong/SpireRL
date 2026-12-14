import unittest

import numpy as np

from headless_rewards import baseline, v2, smoke_bomb_uses
from types import SimpleNamespace


class HeadlessRewardsTests(unittest.TestCase):
    def test_smoke_bomb_preserves_hp_change_without_elite_bonus(self):
        native = SimpleNamespace(ACT_POTION=50, ACT_DISCARD=75, OBS_LAYOUT={'monsters': (0, 5, 52)},
                                 POTION_NAMES=['Other', 'Smoke Bomb'])
        before = np.zeros((4, 22), dtype=np.float32)
        before[:, :9] = [70, 80, 31, 6, 1, 0, 9, 1, 4]
        before[:, 17:19] = [1, 2]
        after = before.copy()
        after[:, [0, 7]] = [76, 0]
        escaped = smoke_bomb_uses(native, before, np.array([55, 50, 76, 0]))
        np.testing.assert_array_equal(escaped, [True, False, False, False])
        no = np.zeros(4, dtype=bool)
        np.testing.assert_allclose(baseline(before, after, no, no, escaped=escaped),
                                   [0.148, 0.348, 0.348, 0.348])
        np.testing.assert_allclose(v2(before, after, no, no, elite_room=4, boss_room=7, escaped=escaped),
                                   [0, 2.95, 2.95, 2.95])

    def test_v2_combat_floor_and_terminal_rewards(self):
        before = np.array([[50, 80, 0, 25, 1, 0, 0, 1, room] for room in (5, 4, 7, 5, 7, 5)])
        before[-1, 7] = 0
        after = before.copy()
        after[:, 0] = [40, 40, 40, 0, 40, 60]
        after[0, 3] += 1
        after[1:, 7] = 0
        terminal = np.array([False, False, False, True, True, False])
        won = np.array([False, False, False, False, True, False])
        np.testing.assert_allclose(v2(before, after, terminal, won, elite_room=4, boss_room=7),
                                   [0.3, 2.5, 5.5, -7.5, 75.0, 0.0])

    def test_baseline_rewards_and_nonterminal_cut(self):
        before = np.array([[50, 80, 0, 16, 1, 0, 0, 1, 7]] * 3)
        after = np.array([[80, 80, 0, 17, 2, 0, 0, 0, 8],
                          [0, 80, 0, 16, 1, 0, 0, 0, 7],
                          [50, 80, 0, 16, 1, 0, 0, 1, 7]])
        terminal = np.array([False, True, False])
        won = np.zeros(3, dtype=bool)
        np.testing.assert_allclose(baseline(before, after, terminal, won), [3.198, -7.252, -0.002])
