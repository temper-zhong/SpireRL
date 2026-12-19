from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from external.AscensionAI.scripts.ppo_model import GameBuffer, PPOTrainer
from headless import update_ppo
from scripts.headless_ppo_ab import paired_floors, rollout_settings
from scripts.headless_search_fleet import arm_settings
from spirerl.ppo import split_advantages, update_rollout


class ExperimentTests(unittest.TestCase):
    def test_rollout_layout_keeps_decisions_and_teacher_budget_fixed(self):
        for name, length in [('control', 64), ('split', 64), ('long', 128), ('long_split', 128)]:
            config = rollout_settings(name, 'cpu')
            self.assertEqual(config['horizon'], length)
            self.assertEqual(config['num_envs'] * length, 2048)
            self.assertEqual(length // config['teacher_interval'], 32)

    def test_paired_floors_require_same_order_and_unique_seeds(self):
        rows = [dict(seed=1, floor=8), dict(seed=2, floor=30)]
        result = paired_floors(rows, [dict(r, floor=r['floor'] + 2) for r in rows])
        self.assertEqual(result, dict(mean=2, ci95=[2, 2]))
        with self.assertRaises(ValueError):
            paired_floors(rows, rows[::-1])
        with self.assertRaises(ValueError):
            paired_floors(rows * 2, rows * 2)

    def test_fleet_options_are_opt_in_and_validated(self):
        manifest = {'settings': {'device': 'cpu'}}
        self.assertEqual(arm_settings(manifest, 'DEFECT_A'), {'device': 'cpu'})
        for key, value in [('learning_rate', 0), ('strategic_lambda', 1.01), ('kl_lr_target', float('inf')),
                           ('strategic_lambda', True), ('learning_rate', '0.1')]:
            with self.assertRaisesRegex(ValueError, key):
                arm_settings({'settings': {'device': 'cpu', key: value}}, 'DEFECT_A')


class StrategicAdvantagesTests(unittest.TestCase):
    def test_intervening_values_cancel_and_combat_stops_at_boundary(self):
        # Route, fight, fight, reward, route. The fight sees V(reward) but
        # cannot use the reward screen's later outcome as its own TD residual.
        rewards = np.array([1., 2., 3., 4., 5.])
        values = np.array([10., 20., 30., 40., 50.])
        actual = split_advantages(rewards, values, [0, 0, 0, 0, 1], [0, 1, 1, 0, 0], .9, .5, .8)
        a4 = 5 - 50
        a3 = 4 + .9 * (50 + .8 * a4) - 40
        a2 = 3 + .9 * 40 - 30
        a1 = 2 + .9 * (30 + .5 * a2) - 20
        a0 = 1 + .9 * 2 + .9**2 * 3 + .9**3 * (40 + .8 * a3) - 10
        np.testing.assert_allclose(actual, [a0, a1, a2, a3, a4])

    def test_bootstrap_counted_once_and_no_cross_slot_or_reset_leakage(self):
        # Slot 1 cut mid-combat, then an entirely different combat, then another run.
        rewards = np.array([0., 1., 2. + .9 * 7., 100., 200., 3.])
        values = np.array([3., 4., 5., 41., 42., 43.])
        actual = split_advantages(rewards, values, [0, 0, 1, 0, 1, 1], [0, 1, 1, 1, 1, 0], .9, .5, .99)
        self.assertAlmostEqual(actual[0], .9 + .9**2 * (2. + .9 * 7.) - 3)
        self.assertAlmostEqual(actual[2], 2. + .9 * 7. - 5)
        self.assertEqual(actual[4], 200. - 42)
        self.assertEqual(actual[5], 3. - 43)

    def test_long_fight_preserves_discount_only_for_preceding_route(self):
        rewards = np.zeros(51, np.float32)
        rewards[-1] = 1.
        actual = split_advantages(rewards, np.zeros_like(rewards), [0]*50 + [1],
                                  [0] + [1]*50, .995, .95, .99)
        self.assertAlmostEqual(actual[0], .995**50, places=5)
        self.assertAlmostEqual(actual[1], (.995 * .95)**49, places=5)

    def test_bad_config_or_missing_boundary_is_rejected(self):
        for flags, done, lam in (([1], [1, 1], .5), ([1, 1], [1, 0], .5), ([1, 1], [0, 1], 1.1)):
            with self.assertRaises(ValueError):
                split_advantages(np.zeros(2), np.zeros(2), done, flags, .995, .95, lam)


class LearningRateTests(unittest.TestCase):
    @staticmethod
    def sample(device='cpu'):
        torch.manual_seed(42)
        trainer = PPOTrainer(2, 2, net_arch=(8,), batch_size=4, n_epochs=3, target_kl=0, device=device)
        batch = GameBuffer()
        for i in range(9):
            batch.add([i / 10, 1], 0, 1., i in (3, 8), [True, i % 2 == 1], 0., 0.)
        batch.in_combat = np.array([0, 1, 1, 0, 0, 1, 1, 1, 1], dtype=bool)
        return trainer, batch

    def test_damping_stays_local_to_one_update(self):
        trainer, batch = self.sample()
        base = trainer.get_lr()
        rates = []
        trainer.optimizer.register_step_pre_hook(lambda *args: rates.append(trainer.get_lr()))
        stats = update_ppo(trainer, batch, strategic_lambda=.99, kl_lr_target=.002)
        self.assertGreater(stats['peak_choice_kl'], .002)
        self.assertEqual(rates[:3], [base]*3)
        self.assertLess(rates[3], base)
        self.assertEqual(sorted(rates, reverse=True), rates)
        self.assertAlmostEqual(stats['min_lr_scale'], rates[-1] / base)
        self.assertEqual(trainer.get_lr(), base)
        self.assertEqual(stats['lr'], base)
        self.assertEqual(trainer.total_updates, 1)

    def test_rate_restored_if_optimizer_fails(self):
        trainer, batch = self.sample()
        base = trainer.get_lr()
        with patch.object(trainer.optimizer, 'step', side_effect=[None]*3 + [RuntimeError('test')]):
            with self.assertRaisesRegex(RuntimeError, 'test'):
                update_rollout(trainer, batch, kl_lr_target=.001)
        self.assertEqual(trainer.get_lr(), base)

    def test_forced_moves_do_not_dilute_kl_or_trigger_damping(self):
        trainer, batch = self.sample()
        batch.action_masks = [[True, False]] * len(batch)
        stats = update_rollout(trainer, batch, kl_lr_target=.01)
        self.assertEqual(stats['peak_choice_kl'], 0)
        self.assertEqual(stats['min_lr_scale'], 1.)

    def test_early_stop_and_invalid_settings(self):
        trainer, batch = self.sample()
        for target in (0, float('nan'), -1):
            with self.assertRaises(ValueError):
                update_ppo(trainer, batch, kl_lr_target=target)
        trainer.target_kl = .03
        stats = update_ppo(trainer, batch, kl_lr_target=.01)
        self.assertEqual(stats['early_stop'], 1)
        self.assertEqual(stats['min_lr_scale'], 1.)
        trainer.bc_obs_t = torch.ones(1, 2)
        with self.assertRaisesRegex(ValueError, 'plain PPO'):
            update_ppo(trainer, batch, strategic_lambda=.99)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA graphs')
    def test_graph_switches_between_damped_and_original_metrics(self):
        ref, batch = self.sample('cuda')
        actual = deepcopy(ref)
        actual.cuda_graph_ppo = True
        for target in (None, .01, .01, None):
            for trainer in (ref, actual):
                np.random.seed(35)
                update_rollout(trainer, batch, strategic_lambda=.99, kl_lr_target=target)
            torch.testing.assert_close(actual.optimizer.state_dict(), ref.optimizer.state_dict())
