"""Prevent repeated selection cycles in sts_lightspeed combat multi-selects."""

from collections import Counter

import numpy as np


# Observation schema 3 uses the simulator's InputState and CardSelectTask enum values.
CARD_SELECT = 2
FIXED_DISCARD = 21
MULTI_TASKS = (6, 9, 13, 21, 22, 23, 28)  # Exhaust, Gamble, Meditate, Discard, Retain, Scry, Forethought
REPEAT_LIMIT = 2
MAX_SELECTION_CLICKS = 20


class Selection:
    def __init__(self):
        self.order = ()
        self.counts = Counter()
        self.clicks = 0
        self.finishing = False

    def restrict(self, mask, choose, confirm, click_limit):
        for slot in np.flatnonzero(mask[choose:confirm]):
            if self.counts[self.order, int(slot)] >= REPEAT_LIMIT:
                mask[choose + slot] = 0
        self.finishing |= self.clicks >= click_limit or not mask.any()

    def finish(self, mask, legal, choose, confirm):
        mask[:] = 0
        if legal[confirm]:
            mask[confirm] = 1
        else:
            mask[choose:confirm] = legal[choose:confirm]
            for slot in self.order:
                mask[choose + slot] = 0
        if not mask.any():
            raise RuntimeError('Multi-select has no legal way to select or confirm')

    def click(self, slot):
        self.counts[self.order, slot] += 1
        self.clicks += 1
        if slot in self.order:
            self.order = tuple(index for index in self.order if index != slot)
        else:
            self.order += (slot,)


class GuardedEnv:
    def __init__(self, native, env, *, fixed_discard_adjustment_limit=None):
        if fixed_discard_adjustment_limit is not None and (
            not isinstance(fixed_discard_adjustment_limit, int) or fixed_discard_adjustment_limit < 1
        ):
            raise ValueError('The fixed-discard adjustment limit must be a positive integer')
        self.env = env
        self.choose = native.ACT_CHOOSE
        self.confirm = native.ACT_CONFIRM
        self.global_offset = native.OBS_LAYOUT['global'][0]
        self.input_state = native.OBS_LAYOUT['player'][0] + 7
        self.discard_click_limit = fixed_discard_adjustment_limit or MAX_SELECTION_CLICKS
        self.selections = {}

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def mask(self):
        legal = self.env.mask
        obs = self.env.obs
        g = self.global_offset
        candidates = np.flatnonzero((obs[:, g + 7] != 0) & (obs[:, self.input_state] == CARD_SELECT))
        if not candidates.size:
            return legal

        mask = legal.copy()
        for slot in candidates:
            task = int(obs[slot, g + 26])
            if task not in MULTI_TASKS:
                continue
            selection = self.selections.get(slot)
            if selection is None:
                selection = self.selections[slot] = Selection()
            click_limit = self.discard_click_limit if task == FIXED_DISCARD else MAX_SELECTION_CLICKS
            selection.restrict(mask[slot], self.choose, self.confirm, click_limit)
            if selection.finishing:
                selection.finish(mask[slot], legal[slot], self.choose, self.confirm)
        return mask

    def step(self, actions, *, expected_invalid=0):
        invalid = self.env.step(actions)
        if invalid != expected_invalid or not self.selections:
            return invalid
        ended = self.env.terminated | self.env.truncated
        for slot, selection in list(self.selections.items()):
            action = int(actions[slot])
            if ended[slot] or action == self.confirm:
                del self.selections[slot]
            else:
                selection.click(action - self.choose)
        return invalid
