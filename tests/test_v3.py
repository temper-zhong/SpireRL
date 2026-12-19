from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from external.AscensionAI.scripts.ppo_model import GameBuffer

from headless import ATTENTIVE, TRANSFORMER, make_trainer, simulator, update_ppo
from scripts.headless_search_fleet import CpuRolloutPolicy
from scripts.train_v3 import merge, PPO
from spirerl.accelerated import GraphActor, configure
from spirerl.outcomes import DelayedGraph, OutcomeTrace, auxiliary_loss, outcome_labels, train_delayed
from spirerl.pipeline import Pipeline
from spirerl.policy import predict_head
from spirerl.vector_outcomes import BudgetEnv


def chunk(combat, after, *, terminal=False, truncated=False, escaped=False, size=32):
    b = GameBuffer()
    n = len(combat)
    b.observations = np.zeros((n, size), np.float32)
    b.observations[:, 3] = 5
    b.observations[:, 4] = 1
    b.observations[:, 7] = combat
    b.observations[:, 0:2] = [45, 75]
    b.actions = np.zeros(n, np.int64)
    b.dones = np.zeros(n, bool)
    b.dones[-1] = True
    b.in_combat = np.array(combat, bool)
    b.settlement = np.zeros((n, 5), np.float32)
    b.settlement[:, 0] = .6
    b.settlement[:, 1] = after
    b.settlement[-1, 2:] = [escaped, terminal, truncated]
    return b


class OutcomeTests(unittest.TestCase):
    def test_actor_prefetch_is_bounded_and_stop_drains_the_last_batch(self):
        trainer = SimpleNamespace(total_updates=9, _gradient_graph=True)
        actor = SimpleNamespace(version=9)
        actor.sync = lambda t: setattr(actor, 'version', t.total_updates)
        started, release = Event(), Event()
        calls = []

        def collect(update, version):
            calls.append((update, version))
            if update == 10:
                started.set()
                self.assertTrue(release.wait(5))
            return SimpleNamespace(version=version, done=False)

        with Pipeline(None, actor, None, 128, 1) as pipeline:
            pipeline._collect = collect
            current = pipeline.next(trainer, lambda: False)
            self.assertEqual(current.version, 9)
            self.assertTrue(started.wait(5))
            trainer.total_updates += 1
            release.set()
            pending = pipeline.next(trainer, lambda: True)
            self.assertEqual(pending.version, 9)
            self.assertEqual(calls, [(9, 9), (10, 9)])
            self.assertIsNone(pipeline.future)

    def test_vector_budget_parks_slots_and_never_labels_a_reset(self):
        env = BudgetEnv.__new__(BudgetEnv)
        env.size = 2
        env.traces = [OutcomeTrace(), OutcomeTrace()]
        env.live = np.zeros(2, bool)
        env.lengths = np.zeros(2, np.int64)
        env.available = 3
        records = []
        env.history = SimpleNamespace(append=records.extend)
        actions = []
        env.guard = SimpleNamespace(seed=np.array([10, 11]), truncated=np.zeros(2, bool),
                                    mask=np.ones((2, 2), bool))

        def advance(a, expected_invalid):
            actions.append(a.tolist())
            return expected_invalid

        env.guard.step = advance
        for ends in ([True, False], [True, False], [False, True]):
            env.guard.terminated = np.array(ends)
            if len(actions) == 2:
                self.assertEqual(env.mask.tolist(), [[True, False], [True, True]])
            self.assertEqual(env.step(np.array([1, 1])), 0)
            env.guard.seed[env.guard.terminated] += 2
        self.assertTrue(env.done)
        self.assertEqual(records, [10, 11, 12])
        self.assertEqual(actions[-1], [-1, 1])
        b = chunk([0]*6, [0]*6)
        b.settlement[[0, 1, 5], 3] = 1
        b.dones[[0, 1, 2]] = True
        b.observations[:, 0] = np.arange(6)
        b.rewards = b.log_probs = b.values = np.zeros(6)
        b.action_masks = np.ones((6, 2), bool)
        games = [dict(slot=slot, steps=steps, floor=6, act=1, won=won, truncated=False)
                 for slot, steps, won in [(0, 1, True), (0, 1, False), (1, 3, True)]]
        self.assertEqual(len(env.label(b, games)[0]), 0)
        np.testing.assert_array_equal(b.observations[:, 0], [0, 1, 3, 4, 5])
        np.testing.assert_array_equal(b.aux_targets[:, 0], [1, 0, 1, 1, 1])
        np.testing.assert_array_equal(b.dones, [1, 1, 0, 0, 1])

    def test_cross_chunk_combat_and_delayed_run_targets_are_released_once(self):
        t = OutcomeTrace()
        a = chunk([0, 1, 1], [1, 1, 1])
        b = chunk([1, 0], [0, 0])
        c = chunk([1], [1], terminal=True)
        c.settlement[0, 0] = 0
        self.assertEqual(len(t.append(a)[0]), 0)
        self.assertTrue((a.aux_targets == -1).all())
        _, old = t.append(b)
        np.testing.assert_allclose(old, [[-1, -1, -1, 1, -1, .6]] * 2)
        _, old = t.append(c, dict(won=False, act=2, floor=17, truncated=False))
        np.testing.assert_allclose(old, [[0, 1, 0, -1, .24, -1]] * 5)
        np.testing.assert_allclose(c.aux_targets, [[0, 1, 0, 0, .24, 0]])
        np.testing.assert_array_equal(t.counts, [6, 6, 6, 4, 6, 4])
        self.assertFalse(t.pending)
        next_game = chunk([0], [0], terminal=True)
        _, old = t.append(next_game, dict(won=True, act=3, floor=50, truncated=False))
        self.assertEqual(len(old), 0)
        self.assertEqual(next_game.aux_targets[0, 0], 1)

    def test_truncation_smoke_bomb_and_already_reached_acts(self):
        b = chunk([1, 1], [1, 1], truncated=True)
        y = outcome_labels(b.observations, b.settlement, dict(act=1, truncated=True))
        self.assertTrue((y == -1).all())
        b = chunk([1, 1], [1, 0], escaped=True)
        self.assertTrue((outcome_labels(b.observations, b.settlement) == -1).all())
        b = chunk([1], [0], terminal=True)
        b.observations[0, 4] = 2
        y = outcome_labels(b.observations, b.settlement, dict(won=True, floor=50, act=3, truncated=False))
        np.testing.assert_allclose(y, [[1, -1, 1, 1, .9, .6]])
        with self.assertRaises(ValueError):
            outcome_labels(b.observations, b.settlement)

    def test_missing_labels_have_zero_gradient(self):
        p = torch.zeros((2, 6), requires_grad=True)
        y = torch.tensor([[1., 1., 0., 1., .7, .2], [-1.] * 6])
        auxiliary_loss(p, y).backward()
        self.assertEqual(p.grad[0].count_nonzero(), 6)
        self.assertEqual(p.grad[1].count_nonzero(), 0)


class TransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = simulator()
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(813)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'policy.pt'
        self.trainer = make_trainer(self.n, self.path, encoder=TRANSFORMER, character='SHARED')

    def test_fixed_packing_preserves_holes_targets_and_gradients(self):
        model = self.trainer.shared
        x = torch.zeros(3, self.n.OBS_SIZE)
        model.block(x, 'hand')[0, 9, 0] = 12
        model.block(x, 'monsters')[1, 4, 0] = 3
        model.block(x, 'map')[1, -1, :2] = torch.tensor([2, 16])
        model.block(x, 'exhaust')[1, -1, 0] = 4
        x[2, 20] = 1
        self.assertFalse(model.fits(x.numpy(), 5))
        self.assertTrue(model.fits(x.numpy(), 6))
        eager = model(x)
        packed = model(x, capacity=12)
        for a, b in zip(eager, packed, strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        def gradient(features):
            return torch.autograd.grad(features.state[:, 0].sum(), model.types)[0]
        torch.testing.assert_close(gradient(packed), gradient(eager), atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA required')
    def test_bf16_graph_snapshot_ppo_and_delayed_tail(self):
        t = make_trainer(self.n, self.path, encoder=TRANSFORMER, device='cuda')
        configure(t, batch_size=64, capacity=16)
        x = np.zeros((67, self.n.OBS_SIZE), np.float32)
        x[:, self.n.OBS_LAYOUT['hand'][0]] = np.arange(67) % 8 + 1
        actor = GraphActor(t, 4, x[:4])
        before = actor.features(x[:3])
        self.assertEqual(before.shape, (3, 147))
        padded = x[:1].copy()
        t.shared.block(torch.from_numpy(padded), 'map')[..., 0] = 1
        self.assertTrue(torch.isfinite(actor.features(padded)).all())
        self.assertEqual(actor.fallbacks, 1)
        t.delayed_graph = DelayedGraph(t)
        b = chunk([1]*67, [1]*67, size=self.n.OBS_SIZE)
        b.observations = x
        b.action_masks = np.zeros((67, 146), bool)
        b.action_masks[:, [0, 80]] = True
        b.values = np.zeros(67, np.float32)
        b.rewards = np.full(67, .01, np.float32)
        b.log_probs = np.full(67, -.693, np.float32)
        b.aux_targets = np.ones((67, 6), np.float32)
        for _ in range(2):
            stats = update_ppo(t, b, **PPO)
            self.assertEqual(stats['graph_batches'], 1)
            self.assertEqual(stats['optimizer_steps'], 2)
            self.assertGreater(stats['aux_loss'], 0.)
            previous = t.policy_head.score[-1].weight.detach().clone()
            b.aux_targets[64:] = 0
            # The graph accumulates both chunks into a single Adam step.
            # Compare to eager gradients, including the three-row tail.
            t.optimizer.zero_grad(set_to_none=True)
            reference = 0.
            for i in (0, 64):
                count = min(len(x)-i, 64)
                rows = torch.zeros((64, x.shape[1]), device=t.device)
                labels = torch.full((64, 6), -1., device=t.device)
                rows[:count].copy_(torch.from_numpy(x[i:i+count]))
                labels[:count].copy_(torch.from_numpy(b.aux_targets[i:i+count]))
                with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    features = t.shared(rows, capacity=16)
                    pred = t.value_head.auxiliary(features.state)
                part = auxiliary_loss(pred.float(), labels) * (count / len(x))
                reference += part.item()
                part.backward()
            params = t.delayed_graph.parameters
            torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm)
            gradients = [p.grad.clone() for p in params]
            loss = train_delayed(t, (x, b.aux_targets))
            self.assertAlmostEqual(loss, reference, places=5)
            for p, grad in zip(params, gradients, strict=True):
                torch.testing.assert_close(p.grad, grad, atol=1e-5, rtol=1e-3)
            torch.testing.assert_close(previous, t.policy_head.score[-1].weight, atol=0, rtol=0)
        torch.testing.assert_close(before, actor.features(x[:3]), atol=0, rtol=0)
        actor.sync(t)
        self.assertFalse(torch.equal(before, actor.features(x[:3])))

    def test_boss_edges_in_both_starting_maps(self):
        x = torch.zeros(2, self.n.OBS_SIZE)
        nodes = self.trainer.shared.block(x, 'map')
        nodes[:, -7:, 0] = 2
        nodes[0, -7:, 1] = torch.tensor([16, 8, 4, 2, 1, -(2**31), 2**30])
        nodes[1, -7:, 1] = 1
        with torch.no_grad():
            scores = predict_head(self.trainer, x.numpy())
        self.assertTrue(torch.isfinite(scores).all())
        torch.testing.assert_close(scores[0], scores[1])

    def test_equivariance_for_hands_targets_and_choices(self):
        trainer = self.trainer
        x = torch.zeros(2, self.n.OBS_SIZE)
        block = trainer.shared.block
        block(x, 'hand')[0, :2] = torch.tensor([[1, 0, 1, 1, 1, 0], [20, 1, 2, 1, 0, 0]])
        block(x, 'monsters')[0, :2, :2] = torch.tensor([[1, 3], [2, 41]])
        card = self.n.CHOICE_KINDS.index('CARD')
        block(x, 'choices')[0, :2, :2] = torch.tensor([[card, 45], [card, 88]])
        x[1] = x[0]
        for name in ('hand', 'monsters', 'choices'):
            group = block(x, name)
            group[1, :2] = group[0, :2].flip(0)
        with torch.no_grad():
            scores = predict_head(trainer, x.numpy())
        self.assertEqual(scores.shape, (2, 146))
        torch.testing.assert_close(scores[0, [0, 1, 5, 81, 82, 80]], scores[1, [6, 5, 0, 82, 81, 80]])
        self.assertNotAlmostEqual(float(scores[0, 0]), float(scores[0, 1]), places=6)
        self.assertEqual(float(scores[0, 5]), float(scores[0, 6]))

    def test_four_role_shared_updates_and_specialization(self):
        n, t = self.n, self.trainer
        batches = []
        for i in range(4):
            b = chunk([1, 1], [1, 0], terminal=True, size=n.OBS_SIZE)
            b.observations[:, n.OBS_LAYOUT['class'][0]] = i + 1
            b.observations[:, n.OBS_LAYOUT['hand'][0]] = i + 4
            b.action_masks = np.zeros((2, n.N_ACTIONS), bool)
            b.action_masks[:, [0, 80]] = True
            b.log_probs = np.full(2, -.69, np.float32)
            b.values = np.zeros(2, np.float32)
            b.rewards = np.array([0., -6.], np.float32)
            OutcomeTrace().append(b, dict(won=False, floor=5, act=1, truncated=False))
            batches.append(b)
        batch = merge(batches)
        self.assertEqual(batch.dones.sum(), 4)
        previous = t.value_head.auxiliary[-1].weight.detach().clone()
        stats = update_ppo(t, batch, **PPO)
        self.assertGreater(stats['aux_loss'], 0)
        self.assertFalse(torch.equal(t.value_head.auxiliary[-1].weight, previous))
        policy = t.policy_head.score[-1].weight.detach().clone()
        train_delayed(t, (batch.observations, batch.aux_targets))
        torch.testing.assert_close(t.policy_head.score[-1].weight, policy, atol=0, rtol=0)
        t.save(self.path)
        s = make_trainer(n, self.path, character='WATCHER', resume_training=True)
        self.assertEqual(s.total_updates, t.total_updates)
        self.assertEqual(s.character_name, 'WATCHER')
        reference = predict_head(t, batch.observations)
        torch.testing.assert_close(predict_head(CpuRolloutPolicy(s), batch.observations), reference)
        s.save(self.path)
        with self.assertRaisesRegex(ValueError, 'character'):
            make_trainer(n, self.path, character='DEFECT')
        with self.assertRaisesRegex(ValueError, 'encoder'):
            make_trainer(n, self.path, encoder=ATTENTIVE)
