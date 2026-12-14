from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from external.AscensionAI.scripts.ppo_model import GameBuffer, PPOTrainer
from headless import ATTENTIVE, make_trainer, rollout, simulator, training_environment
from headless_ppo import update_rollout
from scripts import headless_reward_ab as evaluation
from scripts.headless_search_fleet import CpuRolloutPolicy
from seed_history import SeedHistory


class UpdateTests(unittest.TestCase):
    def test_sparse_choices_match_full_encoder_for_mixed_batches(self):
        native = simulator()
        with TemporaryDirectory() as directory, torch.no_grad():
            trainer = make_trainer(native, Path(directory) / 'new.pt', encoder=ATTENTIVE)
            policy = CpuRolloutPolicy(trainer)
            start, count, width = native.OBS_LAYOUT['choices']
            observations = torch.zeros(32, native.OBS_SIZE)
            choices = observations[:, start:start + count * width].view(32, count, width)
            for i, kind in enumerate(('CARD', 'POTION', 'RELIC', 'MAP_NODE', 'NEOW_OPTION', 'MATCH_CARD')):
                choices[i * 3, -i - 1, :3] = torch.tensor([native.CHOICE_KINDS.index(kind), 1, 1])
                choices[i * 3, 0, 0] = native.CHOICE_KINDS.index('GOLD')
                choices[i * 3, 0, 1] = 1000 + i
            for size in (3, 5, 32):
                x = observations[:size]
                torch.testing.assert_close(policy.shared[0](x), trainer.shared[0](x), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA snapshot and transfer test')
    def test_snapshot_and_pinned_short_rollout_match_synchronous_copy(self):
        native = simulator()
        config = dict(character='DEFECT', ascension=0, act4_heart=False)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            trainer = make_trainer(native, path / 'new.pt', character='DEFECT', encoder=ATTENTIVE, device='cuda')
            policy = CpuRolloutPolicy(trainer)
            for i in range(2):
                with torch.no_grad():
                    trainer.shared[0].cards.identity.weight[1:].add_(0.01)
                    trainer.policy_head.bias.add_(0.05)
                policy.begin_sync(trainer)
                policy.finish_sync()
                for cpu, gpu in zip(policy._parameters(policy), policy._parameters(trainer), strict=True):
                    torch.testing.assert_close(cpu, gpu.cpu(), rtol=0, atol=0)
                cards = policy.shared[0].cards
                torch.testing.assert_close(cards.lookup, cards.identity.weight + cards.project(cards.facts))

            def collect(pinned):
                torch.manual_seed(77)
                with SeedHistory(path / str(pinned), 'test') as history:
                    env = training_environment(native, config, 3, 555555500, history)
                    return rollout(env, policy, 8, native.OBS_LAYOUT['global'][0],
                                   iter([False, False, True]).__next__, pin_observations=pinned)[0]

            plain, pinned = collect(False), collect(True)
            self.assertEqual(len(pinned), 9)
            self.assertTrue(torch.from_numpy(pinned.observations).is_pinned())
            for name in ('observations', 'actions', 'action_masks', 'rewards', 'log_probs', 'values', 'dones'):
                np.testing.assert_array_equal(getattr(plain, name), getattr(pinned, name))

    def test_nonfinite_input_cannot_reach_optimizer(self):
        batch = GameBuffer()
        for value in (0.0, float('nan')):
            batch.add([value], 0, 1, True, [True, False], -0.2, 0)
        trainer = PPOTrainer(1, 2)
        with self.assertRaisesRegex(RuntimeError, 'Non-finite PPO batch: observations'):
            update_rollout(trainer, batch)
        self.assertFalse(trainer.optimizer.state)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA graph test')
    def test_graph_replay_after_tail_and_independent_head_update(self):
        torch.manual_seed(73)
        rng = np.random.default_rng(73)
        ref = PPOTrainer(4, 3, device='cuda', net_arch=(16,), batch_size=8, n_epochs=2, target_kl=0)
        actual = deepcopy(ref)
        actual.cuda_graph_ppo = True
        for epoch, size in enumerate((16, 21, 16)):
            batch = GameBuffer()
            for i in range(size):
                batch.add(rng.normal(size=4), i % 2, i / 10, i == size - 1, [True, True, i % 2], -0.2, i / 7)
            for trainer in (ref, actual):
                trainer.optimizer.zero_grad(set_to_none=True)
                trainer.policy_head.bias.sum().backward()
                trainer.optimizer.step()
                if epoch == 2:
                    trainer.ent_coef = 0.02
            np.random.seed(99)
            expected = ref.update(batch)
            np.random.seed(99)
            observed = update_rollout(actual, batch)
            for k in expected:
                self.assertAlmostEqual(expected[k], observed[k], places=6)
            torch.testing.assert_close(actual.optimizer.state_dict(), ref.optimizer.state_dict())
            for module in ('shared', 'policy_head', 'value_head'):
                torch.testing.assert_close(getattr(actual, module).state_dict(), getattr(ref, module).state_dict())

    def test_metrics_weights_and_adam_match_reference_including_tail_and_early_stop(self):
        torch.manual_seed(13)
        rng = np.random.default_rng(13)
        batch = GameBuffer()
        for i in range(11):
            batch.add(rng.normal(size=4), i % 2, i / 10, i in (4, 10), [True, True, i % 2], -0.2, i / 7)
        for threshold in (0.0, 0.001):
            with self.subTest(threshold=threshold):
                ref = PPOTrainer(4, 3, net_arch=(8,), batch_size=5, n_epochs=3, target_kl=threshold)
                actual = deepcopy(ref)
                np.random.seed(99)
                expected = ref.update(batch)
                np.random.seed(99)
                stats = update_rollout(actual, batch)
                self.assertEqual(stats, expected)
                self.assertEqual(stats['early_stop'], int(bool(threshold)))
                self.assertEqual(actual.total_updates, ref.total_updates)
                torch.testing.assert_close(actual.optimizer.state_dict(), ref.optimizer.state_dict(), rtol=0, atol=0)
                for module in ('shared', 'policy_head', 'value_head'):
                    torch.testing.assert_close(getattr(actual, module).state_dict(),
                                               getattr(ref, module).state_dict(), rtol=0, atol=0)

    def test_illegal_action_fails_before_optimizer_step(self):
        batch = GameBuffer()
        for action in (0, 1):
            batch.add([1], action, 1, True, [True, False], -0.2, 0)
        trainer = PPOTrainer(1, 2)
        with self.assertRaisesRegex(RuntimeError, 'Illegal'):
            update_rollout(trainer, batch)
        self.assertEqual(trainer.total_updates, 0)
        self.assertFalse(trainer.optimizer.state)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.env = SimpleNamespace(reset=lambda seeds: None, obs=np.zeros((2, 40)), mask=np.ones((2, 2)),
                                   won=np.zeros(2, bool), final_obs=np.zeros((2, 40)),
                                   truncated=np.zeros(2, bool), terminated=np.zeros(2, bool))
        self.native = SimpleNamespace(VecEnv=lambda *a, **kw: self.env, ACT_CHOOSE=0, ACT_CONFIRM=1,
                                      OBS_LAYOUT={'global': (0,), 'player': (30,)})

    def evaluate(self, selector=None):
        config = dict(character='DEFECT', ascension=0, act4_heart=False)
        with patch.object(evaluation, 'predict_head', side_effect=lambda t, obs: torch.ones(len(obs), 2)):
            return evaluation.evaluate(self.native, config, SimpleNamespace(device='cpu'), [13, 48],
                                       multiselect_guard=True, select_action=selector)

    def test_finished_slot_never_moves_and_callbacks_keep_original_indices(self):
        seen = []
        steps = []

        def step(actions):
            steps.append(actions.tolist())
            self.env.terminated[:] = [len(steps) == 1, False]
            self.env.truncated[1] = len(steps) == 3
            return int((actions == -1).sum())

        self.env.step = step
        rows = self.evaluate(lambda env, slot, logits, mask: seen.append(slot) or slot)
        self.assertEqual(steps, [[0, 1], [-1, 1], [-1, 1]])
        self.assertEqual(seen, [0, 1, 1, 1])
        self.assertEqual([(r['seed'], r['steps'], r['truncated']) for r in rows], [(13, 1, False), (48, 3, True)])

    def test_active_rejection_cannot_hide_among_skipped_slots(self):
        def step(actions):
            self.env.terminated[0] = True
            return 2 if actions[0] == -1 else 0
        self.env.step = step
        with self.assertRaisesRegex(RuntimeError, 'rejected'):
            self.evaluate()
