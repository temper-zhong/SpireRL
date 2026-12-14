import unittest
from types import SimpleNamespace

import numpy as np

from spirerl.multiselect import FIXED_DISCARD, GuardedEnv


CHOOSE, CONFIRM = 81, 145
NATIVE = SimpleNamespace(ACT_CHOOSE=CHOOSE, ACT_CONFIRM=CONFIRM, OBS_LAYOUT={'global': (0,), 'player': (32,)})


class DiscardScreen:
    def __init__(self, task, required):
        self.required = required
        self.task = task
        self.selected = set()
        self.obs = np.zeros((1, 40), dtype=np.float32)
        self.obs[0, 7] = 1
        self.obs[0, 26] = task
        self.obs[0, 39] = 2
        self.terminated = np.zeros(1, dtype=bool)
        self.truncated = np.zeros(1, dtype=bool)

    @property
    def mask(self):
        mask = np.zeros((1, 146), dtype=np.uint8)
        for slot in range(4):
            mask[0, CHOOSE + slot] = slot in self.selected or len(self.selected) < self.required
        mask[0, CONFIRM] = self.task != FIXED_DISCARD or len(self.selected) == self.required
        return mask

    def step(self, actions):
        action = int(actions[0])
        if not self.mask[0, action]:
            return 1
        if action == CONFIRM:
            self.obs[0, 39] = 1
        else:
            self.selected.symmetric_difference_update({action - CHOOSE})
        return 0


class FixedDiscardTests(unittest.TestCase):
    def play_five_clicks(self, env):
        for slot in (0, 0, 1, 1, 2):
            self.assertTrue(env.mask[0, CHOOSE + slot])
            self.assertEqual(env.step([CHOOSE + slot]), 0)

    def test_finishing_after_five_clicks_preserves_the_required_discard_count(self):
        screen = DiscardScreen(FIXED_DISCARD, 2)
        env = GuardedEnv(NATIVE, screen, fixed_discard_adjustment_limit=5)
        self.play_five_clicks(env)
        self.assertEqual(screen.selected, {2})
        self.assertFalse(env.mask[0, CHOOSE + 2])
        self.assertFalse(env.mask[0, CONFIRM])
        self.assertTrue(env.mask[0, CHOOSE + 3])
        self.assertEqual(env.step([CHOOSE + 3]), 0)
        self.assertEqual(np.flatnonzero(env.mask[0]).tolist(), [CONFIRM])
        self.assertEqual(env.step([CONFIRM]), 0)
        self.assertFalse(env.selections)

    def test_forces_confirmation_when_the_required_count_is_already_selected(self):
        env = GuardedEnv(NATIVE, DiscardScreen(FIXED_DISCARD, 1), fixed_discard_adjustment_limit=5)
        self.play_five_clicks(env)
        self.assertEqual(np.flatnonzero(env.mask[0]).tolist(), [CONFIRM])

    def test_does_not_change_the_gambling_chip_selection_budget(self):
        env = GuardedEnv(NATIVE, DiscardScreen(9, 2), fixed_discard_adjustment_limit=5)
        self.play_five_clicks(env)
        self.assertTrue(env.mask[0, CHOOSE + 2])
        self.assertTrue(env.mask[0, CHOOSE + 3])
        self.assertTrue(env.mask[0, CONFIRM])
