from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dashboard.server import TrainingManager, Reports
from headless import STS1_V5, TACTICAL, make_trainer, simulator
from scripts.train_v5 import configuration
from scripts.v4_rotation import checkpoint, new_state, next_role
from spirerl.outcomes import V5_TARGETS, auxiliary_loss, outcome_labels, OutcomeTrace
from spirerl.practice import FailurePractice
from spirerl.traversal import TraversalPolicy
from spirerl.v5 import SpireEncoder
from spirerl.vector_outcomes import prefix
from supervisor import atomic_json


class V5Targets(unittest.TestCase):
    def setUp(self):
        # A map decision, two plays in turn 1, a turn 2 victory, map, then a boss death.
        self.obs = np.zeros((6, 11), np.float32)
        self.obs[:, :2] = (80, 80)
        self.obs[:, 4] = 1
        self.obs[:, 7] = [0, 1, 1, 1, 0, 1]
        self.obs[:, 8] = [5, 5, 5, 5, 5, 7]
        self.obs[:, 10] = [0, 1, 1, 2, 0, 1]
        self.obs[3:, 0] = 72
        self.s = np.zeros((6, 5), np.float32)
        self.s[:, 0] = [1, 1, .9, .9, .9, 0]
        self.s[:, 1] = [1, 1, 1, 0, 1, 1]
        self.s[-1, 3] = 1
        self.end = dict(floor=16, act=1, won=False, truncated=False)

    def test_turn_fight_and_boss_resolution(self):
        labels = outcome_labels(self.obs, self.s, self.end, spire=(10, 7))
        np.testing.assert_array_equal(labels[:, 9:], [
            [-1,-1,1,1], [0,0,-1,1], [0,0,-1,1], [1,1,-1,1], [-1,-1,0,1], [0,0,-1,-1]])
        x = torch.zeros_like(torch.tensor(labels), requires_grad=True)
        auxiliary_loss(x, torch.tensor(labels), torch.ones(len(V5_TARGETS))).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad[:, 9:].abs().sum(0) > 0).all())

    def test_unresolved_cut_and_escape_are_never_trained_as_losses(self):
        trace = OutcomeTrace(spire=(10,7))
        batch = prefix(self.obs[:3], np.zeros(3), self.s[:3])
        trace.append(batch)
        self.assertTrue((batch.aux_targets[:, 9:] == -1).all())
        self.s[3, 2] = 1
        _, delayed = trace.append(prefix(self.obs[3:], np.zeros(3), self.s[3:]), self.end)
        self.assertTrue((delayed[:, 11] == -1).all())
        self.assertEqual(trace.counts[9:].tolist(), [3,3,1,5])
        self.assertEqual(trace.delayed_counts[9:].tolist(), [2,2,0,3])
        self.s[-1, 3:] = [0,1]
        trunc = outcome_labels(self.obs, self.s, dict(self.end, truncated=True), spire=(10,7))
        self.assertTrue((trunc[-1,9:] == -1).all())

    def test_turn_boundary_and_pause_never_double_count(self):
        trace = OutcomeTrace(spire=(10,7))
        trace.append(prefix(self.obs[:4], np.zeros(4), self.s[:4]))
        trace.append(prefix(self.obs[4:], np.zeros(2), self.s[4:]), self.end)
        expected = outcome_labels(self.obs, self.s, self.end, spire=(10,7))
        np.testing.assert_array_equal(trace.counts, (expected >= 0).sum(0))


class V5Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = simulator()
        torch.set_num_threads(1)

    def test_watcher_does_not_double_visible_wrath_damage(self):
        n = self.n
        model = SpireEncoder(n, 'WATCHER')
        x = torch.zeros(2, n.OBS_SIZE)
        x[:, :2] = torch.tensor([30., 70.])
        x[:, 7] = 1
        model.block(x, 'class')[:, 0, 1] = n.STANCE_NAMES.index('WRATH')
        model.block(x, 'monsters')[:, 0, 8:10] = torch.tensor([11., 2.])
        h = model.block(x, 'hand')
        h[:, 0, 0] = n.CARD_IDS.index('Vigilance') + 1
        h[:, 0, 2] = 2
        h[0, 0, 3] = 1
        resource, _, end = model.resources(x, model.priorities(x)[1])
        self.assertEqual(resource[:, 3].tolist(), [0., 0.])
        self.assertLess(end[0].item(), end[1].item())
        self.assertAlmostEqual(resource[0, -1].item(), 1.1, places=5)

    def test_defect_distinguishes_last_slot_and_dualcast_lethal(self):
        n = self.n
        model = SpireEncoder(n, 'DEFECT')
        x = torch.zeros(2, n.OBS_SIZE)
        cls = model.block(x, 'class')[:, 0]
        cls[:, 2] = torch.tensor([1., 3.])
        cls[:, n.CLASS_ORBS:n.CLASS_ORBS+3] = torch.tensor([n.ORB_NAMES.index('LIGHTNING')+1, 3, 8])
        h = model.block(x, 'hand')
        h[:, 0, 0] = n.CARD_IDS.index('Consume') + 1
        h[:, 1, 0] = n.CARD_IDS.index('Dualcast') + 1
        h[:, :2, 3] = 1
        monsters = model.block(x, 'monsters')
        monsters[:, 0, 6] = 1
        monsters[:, 0, 1] = torch.tensor([16., 17.])
        _, moves, end = model.resources(x, model.priorities(x)[1])
        self.assertLess(moves[0, 0], moves[1, 0])
        self.assertGreater(moves[0, 5], moves[1, 5])
        self.assertLess(end[0].item(), end[1].item())

    def test_role_contract_and_independent_checkpoints(self):
        with TemporaryDirectory() as tmp:
            for role in ('WATCHER','DEFECT'):
                dest = Path(tmp) / (role + '.pt')
                t = make_trainer(self.n, dest, encoder=STS1_V5, character=role)
                self.assertEqual(t.total_updates, 0)
                self.assertTrue(t.shared.sts1_fixes)
                self.assertEqual(len(t.value_head.weights), 13)
                env = self.n.VecEnv(2, 0, final_act=False, characters=role)
                env.reset([4,5])
                for _ in range(8):
                    if env.obs[:, 7].all():
                        break
                    env.step(env.mask.argmax(1))
                x = torch.from_numpy(env.obs)
                scores = t.policy_head(t.shared(x))
                torch.testing.assert_close(scores, t.policy_head(t.shared(x, capacity=144)), atol=1e-5, rtol=1e-5)
                t.save(dest)
                restored = make_trainer(self.n, dest, character=role)
                torch.testing.assert_close(scores, restored.policy_head(restored.shared(x)))
                with self.assertRaises(ValueError):
                    make_trainer(self.n, dest, encoder=TACTICAL)
                with self.assertRaises(ValueError):
                    make_trainer(self.n, dest, character='DEFECT' if role == 'WATCHER' else 'WATCHER')
                with self.assertRaises(ValueError):
                    make_trainer(self.n, dest, sts1_fixes=False)

    def test_practice_only_replays_its_own_failed_training_runs(self):
        n = self.n
        cfg = configuration()
        role = 'WATCHER'
        first = cfg['training_seeds'][role]
        env = n.VecEnv(2, 0, final_act=False, record=True, characters=role)
        env.reset([first,first+1])
        for _ in range(600):
            env.step(env.mask.argmax(1))
            episodes = env.pop_episodes()
            if episodes:
                break
        self.assertTrue(episodes and episodes[0]['lost'])
        snapshot = env.obs.copy()
        p = FailurePractice(n, role, first, cfg['practice'])
        planner = TraversalPolicy(n, lambda o: np.zeros((len(o), n.N_ACTIONS)), candidates=3, rollout_steps=3)
        samples, meta = p.collect(planner, episodes, 1)
        self.assertGreater(meta['practice_search_steps'], 0)
        self.assertTrue(samples and all(m[a] for _,m,a,*_ in samples))
        np.testing.assert_array_equal(snapshot, env.obs)
        restored = FailurePractice(n, role, first, cfg['practice'], json.loads(json.dumps(p.snapshot())))
        self.assertEqual(p.snapshot(), restored.snapshot())
        with self.assertRaises(ValueError):
            p.remember([dict(episodes[0], seed=cfg['evaluation_seeds'][role][0])])
        with self.assertRaises(ValueError):
            p.remember([dict(episodes[0], character='DEFECT')])

    def test_budgets_and_version_isolation(self):
        c = configuration()
        self.assertEqual(c['target'], 50000)
        self.assertEqual(c['initialization'], 'random')
        self.assertEqual(c['encoder'], STS1_V5)
        s = new_state()
        counts = Counter()
        turns = []
        while (role := next_role(s, counts, c['target'], set())):
            turns.append(role)
            self.assertEqual(s['limits'][role] - counts[role], 2000)
            counts[role] = s['limits'][role]
            s['verified'] = True
        self.assertEqual(turns, ['DEFECT','WATCHER'] * 25)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = TrainingManager(root)
            manager.control_v4('stop')
            v5 = root / 'reports/search_training_v5'
            self.assertFalse((v5/'stop').exists())
            atomic_json(v5/'manifest.json', c)
            reports = Reports(root, manager)
            self.assertEqual(reports.v5_training()['encoder'], STS1_V5)
            self.assertTrue(reports.v4_training()['stop_requested'])
            self.assertFalse(reports.v5_training()['stop_requested'])
            with patch('dashboard.server.is_lock_held', side_effect=lambda path: path.name == 'rotation.lock'):
                with self.assertRaises(RuntimeError):
                    manager.control_v4('start')
            self.assertTrue(reports.v4_training()['stop_requested'])
            atomic_json(v5/'DEFECT/commit.json', dict(encoder=TACTICAL))
            with self.assertRaises(RuntimeError):
                checkpoint(v5, 'DEFECT', STS1_V5)
