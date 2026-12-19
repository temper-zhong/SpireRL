from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dashboard.server import Reports, TrainingManager
from headless import TACTICAL, TRANSFORMER, make_trainer, simulator
from scripts.train_v4 import configuration
from spirerl.coaching import measure
from spirerl.outcomes import OutcomeTrace, auxiliary_loss, V4_TARGETS
from spirerl.policy import predict_head
from spirerl.tactical import ProgressValue
from spirerl.vector_outcomes import prefix


class ProgressTests(unittest.TestCase):
    def test_milestones_survive_rollout_cuts_without_repeated_updates(self):
        def segment(floors, terminal):
            obs = np.zeros((len(floors), 32), np.float32)
            obs[:, 3] = floors
            obs[:, 4] = 1
            settlement = np.zeros((len(floors), 5), np.float32)
            settlement[-1, 3] = terminal
            return prefix(obs, np.zeros(len(floors), int), settlement)

        trace = OutcomeTrace(milestones=True)
        early = segment([1, 2, 4], False)
        trace.append(early)
        np.testing.assert_array_equal(early.aux_targets[:, 6:], [[1, 1, -1], [1, -1, -1], [-1, -1, -1]])
        late = segment([5, 6], True)
        _, released = trace.append(late, dict(floor=6, act=1, won=False, truncated=False))
        np.testing.assert_array_equal(released[:, 6:], [[-1, -1, 0], [-1, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(trace.counts[6:], [5, 5, 5])
        self.assertEqual(len(trace.targets), 9)
        self.assertFalse(trace.pending)

    def test_sparse_heads_require_real_successes(self):
        critic = ProgressValue()
        x = torch.zeros((4, len(V4_TARGETS)), requires_grad=True)
        y = torch.zeros_like(x)
        y[3] = -1
        auxiliary_loss(x, y, critic.weights).backward()
        self.assertEqual(x.grad[:, :3].count_nonzero(), 0)
        self.assertGreater(x.grad[:, 6:].count_nonzero(), 0)
        self.assertEqual(x.grad[3].count_nonzero(), 0)
        critic.set_support(Counter(wins=1, act2=50, act3=2))
        torch.testing.assert_close(critic.weights[:3], torch.tensor([.0125, .08, .01]))


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = simulator()
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path = Path(cls.temp.name) / 'watcher.pt'
        torch.manual_seed(405)
        cls.trainer = make_trainer(cls.native, cls.path, encoder=TACTICAL, character='WATCHER')

    def test_resource_margins_end_turn_and_potion_prior(self):
        t, n = self.trainer, self.native
        obs = torch.zeros(2, n.OBS_SIZE)
        obs[:, :2] = torch.tensor([35., 70.])
        obs[:, 7] = 1
        obs[:, 17] = n.POTION_NAMES.index('Block Potion') + 1
        hand = t.shared.block(obs, 'hand')
        hand[:, 0, 0] = n.CARD_IDS.index('Strike_P') + 1
        hand[:, 1, 0] = n.CARD_IDS.index('Defend_P') + 1
        hand[:, :2, 3] = 1
        t.shared.block(obs, 'monsters')[1, 0, 8:10] = torch.tensor([18., 1.])
        scores, _ = t.shared.priorities(obs)
        self.assertGreater(scores[0, 0], scores[0, 5])
        self.assertGreater(scores[1, 5], scores[1, 0])
        self.assertGreater(scores[1, 50], scores[1, 75])
        self.assertTrue((scores[:, 0] > scores[:, 80]).all())

    def test_scry_never_undoes_and_skip_depends_on_deck(self):
        n, model = self.native, self.trainer.shared
        x = torch.zeros(3, n.OBS_SIZE)
        q = model.block(x, 'choices')
        q[:, 0, 0] = n.CHOICE_KINDS.index('CARD')
        q[:, 0, 1] = n.CARD_IDS.index('CutThroughFate') + 1
        q[:, 1, 0] = n.CHOICE_KINDS.index('SKIP')
        x[:2, 6] = n.SCREEN_NAMES.index('REWARDS')
        x[0, 22], x[1, 22] = 10, 35
        x[2, 7], x[2, 26], q[2, 0, 3] = 1, 23, 1
        model.block(x, 'player')[2, 0, 7] = 2
        scores = model.strategy(x)
        self.assertGreater(scores[0, 0], scores[0, 1])
        self.assertLess(scores[1, 0], scores[1, 1])
        self.assertLess(scores[2, 0], -9999)
        mask = np.ones((3, n.N_ACTIONS), bool)
        counts = measure(n, x.numpy(), mask, np.array([81, 82, 145]))
        self.assertEqual([counts[k] for k in ('take', 'skip', 'scry', 'unpick')], [1, 1, 1, 0])

    def test_action_penalty_excludes_thorns_and_forced_search_decisions(self):
        n, model = self.native, self.trainer.shared
        obs = torch.zeros(3, n.OBS_SIZE)
        model.block(obs, 'hand')[:, 0, 0] = n.CARD_IDS.index('Strike_P') + 1
        model.block(obs, 'monsters')[1, 0, n.MONSTER_BASE+n.MONSTER_STATUS_NAMES.index('THORNS')] = 1
        legal = torch.zeros(3, n.N_ACTIONS, dtype=torch.bool)
        legal[:, [0, 80]] = True
        legal[2, 0] = False
        logits = torch.zeros(3, n.N_ACTIONS, requires_grad=True)
        probs = logits.masked_fill(~legal, -1e8).softmax(1)
        model.action_loss(obs, model(obs), legal, probs).backward()
        self.assertGreater(logits.grad[0, 80], 0)
        self.assertEqual(logits.grad[1:].count_nonzero(), 0)

    def test_round_trip_keeps_v4_separate_and_packed_scoring_equal(self):
        n, t = self.native, self.trainer
        env = n.VecEnv(3, 0, threads=1, characters='WATCHER')
        env.reset([1, 2, 3])
        t.save(self.path)
        with self.assertRaises(ValueError):
            make_trainer(n, self.path, encoder=TRANSFORMER)
        restored = make_trainer(n, self.path, character='WATCHER')
        self.assertEqual(restored.encoder, TACTICAL)
        self.assertEqual(restored.n_epochs, 3)
        raw = predict_head(restored, env.obs)
        torch.testing.assert_close(raw, predict_head(t, env.obs))
        packed = t.policy_head(t.shared(torch.from_numpy(env.obs), capacity=144))
        torch.testing.assert_close(raw, packed, atol=1e-5, rtol=1e-5)


class DashboardTests(unittest.TestCase):
    def test_isolated_pause_and_recovery_of_only_committed_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = TrainingManager(root)
            reports = Reports(root, manager)
            v4 = root / 'reports/search_training_v4'
            lane = v4 / 'WATCHER'
            lane.mkdir(parents=True)
            (v4 / 'manifest.json').write_text(json.dumps(configuration()))
            (lane / 'commit.json').write_text(json.dumps(dict(counts=dict(games=33), updates=2)))
            (lane / 'progress.json').write_text(json.dumps(dict(phase='training', counts=dict(games=56))))
            old = reports.v4_training()['lanes'][0]
            self.assertEqual((old['phase'], old['counts']['games'], old['saved']), ('stopped', 33, 33))
            manager.control_v4('stop')
            self.assertTrue((v4 / 'stop').exists())
            for version in (2, 3):
                self.assertFalse((root / f'reports/search_training_v{version}/stop').exists())
            with patch('dashboard.server.is_lock_held', return_value=True):
                with self.assertRaises(RuntimeError):
                    manager.control_v4('start')
                self.assertEqual(reports.v4_training()['lanes'][0]['phase'], 'stopping')
            with self.assertRaises(ValueError):
                manager.control_v4('anything')
