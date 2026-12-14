from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from headless_traversal import TraversalPolicy
from scripts.headless_search_fleet import SETTINGS, SearchTeacher


class ControlledPlanner(TraversalPolicy):
    """Exercise choose_many with deterministic easy decisions and searched roots."""

    def __init__(self, *args, **kwargs):
        self.stats = Counter()
        self.groups = []
        self.easy = set()
        self.actions = {}

    def _prepare(self, env, slot, logits, legal, roots, position):
        if position == 0:
            self.groups.append([])
        self.groups[-1].append(slot)
        if slot in self.easy:
            return 1
        roots.append((position, slot, [], 0))
        self.stats['searched_decisions'] += 1
        return 0

    def _search_many(self, roots, decisions):
        for position, slot, _, _ in roots:
            decisions[position] = self.actions.get(slot, 1)


class BatchedTeacherTests(unittest.TestCase):
    def teacher(self, size=None):
        native = SimpleNamespace(OBS_LAYOUT={'global': (0,), 'player': (8,)})
        trainer = SimpleNamespace(gamma=0.995, teach_online=Mock(return_value=(0.4, 0.015)))
        settings = dict(SETTINGS)
        if size is None:
            settings.pop('teacher_batch_size', None)
        else:
            settings['teacher_batch_size'] = size
        with patch('headless_traversal.TraversalPolicy', ControlledPlanner):
            return SearchTeacher(native, trainer, None, {}, settings)

    @staticmethod
    def tick(teacher, n=32, *, inactive=(), forced=(), version=0):
        obs = np.ones((n, 16), dtype=np.float32)
        obs[:, 0] = np.arange(n)
        obs[:, 1] = version
        obs[list(inactive), 7] = 0
        masks = np.tile([True, True, False], (n, 1))
        masks[list(forced), 1] = False
        logits = torch.tensor([[2., 1., 8.]]).repeat(n, 1)
        teacher(obs, masks, logits)
        return obs, masks, logits

    def test_each_group_size_keeps_32_opportunities_and_round_robin_order(self):
        for size in (None, 1, 2, 4, 8):
            with self.subTest(size=size):
                teacher = self.teacher(size)
                width = size or 1
                for step in range(1, 65):
                    self.tick(teacher)
                    self.assertEqual(len(teacher.examples), step // (2 * width) * width)
                self.assertEqual(teacher.planner.groups, [list(range(i, i + width)) for i in range(0, 32, width)])
                self.assertEqual(teacher.planner.stats['teacher_budget'], 32)
                self.assertEqual(teacher.planner.stats['teacher_attempts'], 32)
                self.assertEqual(teacher.planner.stats['teacher_batches'], 32 // width)

    def test_only_searched_slots_are_forced_and_distilled_in_wraparound_order(self):
        teacher = self.teacher(4)
        teacher.next_slot = 3
        teacher.planner.easy = {1, 3}
        teacher.planner.actions[2] = 0  # A genuine search can agree with the greedy policy.
        for _ in range(8):
            obs, masks, logits = self.tick(teacher, 6, inactive=[0], forced=[5])
        self.assertEqual(teacher.planner.groups, [[3, 4, 1, 2]])
        self.assertEqual(teacher.next_slot, 3)
        np.testing.assert_array_equal(masks[:, :2], [[1, 1], [1, 1], [1, 0], [1, 1], [0, 1], [1, 0]])
        obs.fill(0)
        masks.fill(False)
        logits.zero_()
        self.assertEqual(teacher.teach(), (2, 0.4))
        x, legal, actions, weights, prior = teacher.trainer.teach_online.call_args.args
        np.testing.assert_array_equal(x[:, 0], [4, 2])
        np.testing.assert_array_equal(legal, [[1, 1, 0], [1, 1, 0]])
        np.testing.assert_array_equal(actions, [1, 0])
        np.testing.assert_array_equal(weights, [2, 1])
        np.testing.assert_array_equal(prior, [[2, 1, 8], [2, 1, 8]])
        self.assertEqual(teacher.teach(), (0, None))

    def test_short_rollout_carries_only_budget_and_sparse_slots_are_never_repeated(self):
        teacher = self.teacher(4)
        for _ in range(5):
            self.tick(teacher)
        self.assertEqual(teacher.teach(), (0, None))
        for _ in range(3):
            self.tick(teacher, 5, inactive=[1, 2, 3], version=1)
        self.assertEqual(teacher.planner.groups, [[0, 4]])
        self.assertEqual([r[0][1] for r in teacher.examples], [1, 1])
        for _ in range(8):
            self.tick(teacher, 5, inactive=range(5))
        self.assertEqual(teacher.planner.stats['teacher_budget'], 8)
        self.assertEqual(teacher.planner.stats['teacher_attempts'], 2)
        self.assertEqual(teacher.planner.groups, [[0, 4]])

    def test_final_single_environment_uses_original_interval(self):
        teacher = self.teacher(8)
        for _ in range(6):
            self.tick(teacher)
        for _ in range(8):
            self.tick(teacher, 1)
        self.assertEqual(teacher.planner.groups, [[0]] * 4)
        self.assertEqual(teacher.planner.stats['teacher_budget'], 7)

    def test_rejects_illegal_teacher_actions_and_invalid_group_sizes(self):
        for action in (-1, 2, 3):
            teacher = self.teacher(2)
            teacher.planner.actions[0] = action
            with self.assertRaisesRegex(RuntimeError, 'illegal'):
                for _ in range(4):
                    self.tick(teacher)
        for size in (0, -1, True, 2.0, 3, 16):
            with self.assertRaisesRegex(ValueError, 'teacher_batch_size'):
                self.teacher(size)
