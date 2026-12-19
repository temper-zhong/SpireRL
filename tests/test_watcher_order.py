from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch

from headless import simulator
from spirerl.watcher_order import CardOrder, GreedyOrder, order_loss
from spirerl.watcher_turn import TurnTeacher


class WatcherOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.n = simulator()

    def opening(self):
        env = self.n.Env()
        env.reset(11, 0, False, 'WATCHER')
        for _ in range(15):
            if env.observe()[7] and env.mask()[:50].sum() >= 2:
                return env
            self.assertTrue(env.step(int(np.flatnonzero(env.mask())[0])))
        self.fail('Expected a playable Watcher opening hand')

    def test_training_branches_leave_root_untouched(self):
        native = self.opening()
        before, legal = native.observe(), native.mask()
        teacher = TurnTeacher(self.n)
        scores = teacher.label(native, before, legal)
        self.assertIsNotNone(scores)
        np.testing.assert_array_equal(np.isfinite(scores), legal[:50].astype(bool))
        for actions in teacher.groups(before, legal).values():
            self.assertEqual(len(set(scores[actions])), 1)
        np.testing.assert_array_equal(native.observe(), before)
        np.testing.assert_array_equal(native.mask(), legal)

    def test_only_watcher_card_target_pairs_can_change(self):
        model = CardOrder(self.n)
        obs = np.stack([self.opening().observe()] * 6)
        obs[1, self.n.OBS_LAYOUT['class'][0]] = self.n.CHARACTERS.index('DEFECT') + 1
        obs[2, self.n.OBS_LAYOUT['player'][0]+7] = 2
        env = SimpleNamespace(obs=obs)
        legal = np.zeros((6, self.n.N_ACTIONS), bool)
        legal[:, [0, 5, 50, 80, 81]] = True
        logits = np.zeros_like(legal, float)
        logits[:, 0] = 1.
        logits[3, 80] = logits[4, 50] = logits[5, 81] = 2.
        fake = torch.zeros(6, 50)
        fake[:, 5] = 1.
        fake[:, 7] = 2.  # higher but illegal
        with patch.object(model, 'forward', side_effect=lambda x: fake[:len(x)]):
            selected = GreedyOrder(model).choose_many(env, np.arange(6), logits, legal)
            np.testing.assert_array_equal(selected, [5, 0, 0, 80, 50, 81])

    def test_no_gradients_on_illegal_actions(self):
        env = self.opening()
        model = CardOrder(self.n)
        scores = model(torch.tensor(env.observe()[None]))
        scores.retain_grad()
        q = torch.tensor(TurnTeacher(self.n).label(env, env.observe(), env.mask())[None])
        loss = order_loss(scores, q, torch.tensor([True]))
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertFalse(scores.grad[~q.isfinite()].any())
        self.assertGreater(scores.grad.abs().sum().item(), 0.)

    def test_drop_in_order_preserves_reordered_active_slots(self):
        m = CardOrder(self.n).eval()
        env = self.opening()
        inputs = np.stack([env.observe()] * 4)
        slots = np.array([3, 1])
        mask = np.stack([env.mask()] * 2).astype(bool)
        logits = np.arange(self.n.N_ACTIONS, 0, -1)[None].repeat(2, 0)
        selected = GreedyOrder(m, scale=0.).choose_many(SimpleNamespace(obs=inputs), slots, logits, mask)
        np.testing.assert_array_equal(selected, mask.argmax(1))
