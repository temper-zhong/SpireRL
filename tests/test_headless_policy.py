import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from headless import ATTENTIVE, LEGACY, STRUCTURED, make_trainer, rollout, save_checkpoint, simulator, training_environment, update_ppo
from spirerl.policy import ObservationFeatures, predict_head
from scripts.headless_search_fleet import CpuRolloutPolicy, arm_settings, opening_totals, publish_progress
from seed_history import SeedHistory


class SearchRecoveryTests(unittest.TestCase):
    def test_progress_lock_is_recoverable_without_hiding_other_io_failures(self):
        with patch('scripts.headless_search_fleet.atomic_json', side_effect=[PermissionError(), None, OSError()]):
            self.assertFalse(publish_progress('progress.json', {}))
            self.assertTrue(publish_progress('progress.json', {}))
            with self.assertRaises(OSError):
                publish_progress('progress.json', {})

    def test_opening_migration_ignores_uncommitted_records(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            with SeedHistory(dest / 'sessions/000000/episodes', 'example') as log:
                log.append_records([{'act': 2, 'won': False, 'truncated': False, 'start_thin': True},
                                    {'act': 3, 'won': True, 'truncated': False}])
            commit = {'counts': {'games': 1}, 'journals': {'000000': {'episodes': 1}}}
            groups = opening_totals(dest, commit)
            self.assertEqual(groups['thin']['act2'], 1)
            self.assertEqual(groups['standard']['games'], 0)


class HeadlessPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = simulator()
        except RuntimeError as error:
            if isinstance(error.__cause__, ImportError):
                raise unittest.SkipTest(str(error)) from error
            raise
        torch.set_num_threads(1)

    def test_card_ids_have_independent_features_and_upgraded_facts(self):
        encoder = ObservationFeatures(self.native)
        cards = encoder.cards
        ids = torch.tensor([322, 323])
        upgrades = torch.zeros_like(ids)
        cards(ids, upgrades).sum().backward()
        changed_ids = cards.identity.weight.grad.ne(0).any(dim=1).nonzero().reshape(-1)
        torch.testing.assert_close(changed_ids, ids)

        facts = np.asarray(self.native.CARD_FACTS)
        card, fact = np.argwhere(facts[0] != facts[1])[0]
        card, fact = int(card), int(fact)
        with torch.no_grad():
            cards.identity.weight.zero_()
            cards.project.weight.zero_()
            cards.project.weight[0, fact] = 1
        features = cards(torch.tensor([0, card + 1, card + 1]), torch.tensor([1, 0, 1]))
        self.assertEqual(features[0].abs().sum().item(), 0)
        expected = torch.asinh(torch.tensor(facts[:, card, fact])) / 3
        torch.testing.assert_close(features[1:, 0], expected)

    def test_old_padding_is_preserved_for_replay_and_cleared_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.pt'
            trainer = make_trainer(self.native, path, encoder=ATTENTIVE)
            cards = trainer.shared[0].cards
            cards.identity.weight.sum().backward()
            trainer.optimizer.step()
            trainer.save(path)
            state = torch.load(path, weights_only=True)
            state.pop('zero_entity_padding')
            torch.save(state, path)
            replay = make_trainer(self.native, path)
            ids = torch.tensor([0, 0])
            upgrades = torch.tensor([0, 1])
            self.assertGreater(replay.shared[0].cards(ids, upgrades).abs().sum().item(), 0)
            resumed = make_trainer(self.native, path, resume_training=True)
            cards = resumed.shared[0].cards
            for entity in (cards, resumed.shared[0].relics, resumed.shared[0].potions):
                out = entity(ids, upgrades if entity is cards else None)
                self.assertEqual(out.abs().sum().item(), 0)
                out.sum().backward()
                self.assertEqual(entity.identity.weight.grad[0].abs().sum().item(), 0)
            resumed.optimizer.step()
            self.assertEqual(cards.identity.weight[0].abs().sum().item(), 0)

    def test_online_teacher_uses_pre_ppo_distribution_and_keeps_adam_across_resume(self):
        n = self.native
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.pt'
            trainer = make_trainer(n, path, encoder=ATTENTIVE)
            obs = np.zeros((2, n.OBS_SIZE), dtype=np.float32)
            masks = np.zeros((2, n.N_ACTIONS), dtype=bool)
            masks[:, :2] = True
            prior = np.zeros_like(masks, dtype=np.float32)
            prior[:, 0] = 6
            with torch.no_grad():
                trainer.policy_head.weight.zero_()
                trainer.policy_head.bias.zero_()
            # Simulate stale gradients from the preceding PPO minibatch.
            trainer.value_head.bias.sum().backward()
            initial_value = trainer.value_head.bias.detach().clone()
            for step in (1, 2):
                old_lr = trainer.get_lr()
                loss, kl = trainer.teach_online(obs, masks, [1, 1], [1, 1], prior,
                                                epochs=1, learning_rate=2e-4, anchor_weight=4)
                self.assertTrue(np.isfinite(loss))
                self.assertGreater(kl, 0.5)
                self.assertGreater(trainer.policy_head.bias[0].item(), 0)
                torch.testing.assert_close(trainer.value_head.bias, initial_value)
                self.assertEqual(trainer.get_lr(), old_lr)
                trainer.save(path)
                trainer = make_trainer(n, path, resume_training=True)
                self.assertEqual(trainer.optimizer.state[trainer.policy_head.bias]['step'].item(), step)

    def test_single_env_budget_avoids_one_transition_update(self):
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
            from headless_reward_ab import train_branch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'character': 'DEFECT', 'ascension': 0, 'act4_heart': False}
            args = (self.native, config, root / 'start.pt', root / 'policy.pt', 'baseline', 50000000)
            with self.assertRaises(ValueError):
                train_branch(*args, num_envs=1, decision_budget=1)
            updates = []
            trainer, metrics = train_branch(*args, num_envs=1, decision_budget=129,
                                            on_update=lambda stats: updates.append(stats['decisions']))
            self.assertEqual(updates, [127, 129])
            self.assertEqual(metrics['untrained_decisions'], 0)
            self.assertEqual(trainer.total_updates, 2)
            _, stop = train_branch(*args, num_envs=1, games=1, stop_requested=iter([False, True, True]).__next__)
            self.assertEqual(stop['untrained_decisions'], 1)
            self.assertEqual(stop['decisions'], 1)
            self.assertEqual(stop['end_updates'], 0)

    def test_action_slots_keep_order_and_deck_pool_is_unordered(self):
        encoder = ObservationFeatures(self.native)
        observations = torch.zeros(3, self.native.OBS_SIZE)
        deck, _, deck_width = self.native.OBS_LAYOUT['deck']
        hand, _, hand_width = self.native.OBS_LAYOUT['hand']
        choices, _, _ = self.native.OBS_LAYOUT['choices']
        gold = self.native.CHOICE_KINDS.index('GOLD')
        observations[:, choices:choices + 6] = torch.tensor([gold, 2000, 0, 0, 0, 1])
        observations[:, [deck, deck + deck_width]] = torch.tensor([[322., 323.], [323., 322.], [322., 323.]])
        observations[:, [hand, hand + hand_width]] = torch.tensor([[322., 323.], [322., 323.], [323., 322.]])
        with torch.no_grad():
            features = encoder(observations)
        torch.testing.assert_close(features[0], features[1])
        self.assertFalse(torch.equal(features[0], features[2]))

    def test_rollout_updates_embeddings_and_keeps_checkpoints_compatible(self):
        config = {'ascension': 0, 'act4_heart': False, 'character': 'DEFECT'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'structured.pt'
            trainer = make_trainer(self.native, checkpoint, encoder=STRUCTURED, character='DEFECT')
            cards = trainer.shared[0].cards.identity.weight
            before = cards.detach().clone()
            with SeedHistory(root / 'seeds', 'test') as history:
                environment = training_environment(self.native, config, 2, 60_000_000, history)
                observation = environment.obs.copy()
                batch, _ = rollout(environment, trainer, 32, self.native.OBS_LAYOUT['global'][0], lambda: False)
            np.testing.assert_array_equal(batch.observations[0], observation[0])
            combat = batch.observations[:, self.native.OBS_LAYOUT['global'][0] + 7] == 1
            np.testing.assert_array_equal(batch.in_combat, combat)
            stats = update_ppo(trainer, batch)
            self.assertEqual(stats['invalid_action_count'], 0)
            self.assertFalse(torch.equal(before, cards))
            save_checkpoint(trainer, checkpoint)

            restored = make_trainer(self.native, checkpoint, character='DEFECT')
            self.assertEqual(restored.total_updates, 1)
            torch.testing.assert_close(restored.features(observation), trainer.features(observation))
            self.assertEqual(len(restored.optimizer.state), len(trainer.optimizer.state))
            with self.assertRaisesRegex(ValueError, 'encoder'):
                make_trainer(self.native, checkpoint, encoder=LEGACY)
            with self.assertRaisesRegex(ValueError, 'character'):
                make_trainer(self.native, checkpoint, character='WATCHER')

            legacy_path = root / 'legacy.pt'
            legacy = make_trainer(self.native, legacy_path, encoder=LEGACY, character='DEFECT')
            save_checkpoint(legacy, legacy_path)
            # Pre-versioned checkpoints have the same tensors, without the encoder metadata.
            data = torch.load(legacy_path, weights_only=True)
            for field in ('observation_encoder', 'native_observation_signature'):
                del data[field]
            torch.save(data, legacy_path)
            old = make_trainer(self.native, legacy_path)
            self.assertEqual(old.encoder, LEGACY)
            np.testing.assert_array_equal(old.encode(observation), np.arcsinh(observation) / 3.0)

    def test_attention_and_separate_actor_critic_survive_a_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'attention.pt'
            trainer = make_trainer(self.native, path, encoder=ATTENTIVE, character='DEFECT')
            env = self.native.Env()
            env.reset(725, 0, False, 'DEFECT')
            obs = env.observe()[None, :]
            features = trainer.features(obs)
            logits = trainer.policy_head(features)
            values = trainer.value_head(features)
            self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(values).all())
            self.assertEqual(logits.shape, (1, self.native.N_ACTIONS))
            routing = trainer.shared[1]
            actor_gradient, critic_gradient = torch.autograd.grad(
                logits.sum(), (routing.actor[0].weight, routing.critic[0].weight),
            )
            self.assertGreater(actor_gradient.abs().sum().item(), 0)
            self.assertEqual(critic_gradient.abs().sum().item(), 0)
            save_checkpoint(trainer, path)
            restored = make_trainer(self.native, path, character='DEFECT')
            self.assertEqual(restored.encoder, ATTENTIVE)
            torch.testing.assert_close(restored.policy_head(restored.features(obs)), logits)

    def test_cpu_rollout_copy_uses_one_snapshot_until_synced(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(self.native, Path(directory) / 'attention.pt', encoder=ATTENTIVE)
            predictor = CpuRolloutPolicy(trainer)
            observation = np.zeros((1, self.native.OBS_SIZE), dtype=np.float32)
            with torch.no_grad():
                before = predictor.policy_head(predictor.features(observation))
                trainer.policy_head.bias.add_(0.25)
                torch.testing.assert_close(predictor.policy_head(predictor.features(observation)), before)
                predictor.sync(trainer)
                torch.testing.assert_close(predictor.policy_head(predictor.features(observation)),
                                           trainer.policy_head(trainer.features(observation)))
                torch.testing.assert_close(predictor.value_head(predictor.features(observation)),
                                           trainer.value_head(trainer.features(observation)))

    def test_arm_device_override_preserves_the_default_for_other_arms(self):
        manifest = {'settings': {'device': 'cpu', 'num_envs': 32}, 'arm_devices': {'DEFECT_A': 'cuda'}}
        self.assertEqual(arm_settings(manifest, 'DEFECT_A'), {'device': 'cuda', 'num_envs': 32})
        self.assertEqual(arm_settings(manifest, 'IRONCLAD_A'), {'device': 'cpu', 'num_envs': 32})

    def test_cached_entity_projection_and_routing_follow_snapshot(self):
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            trainer = make_trainer(self.native, Path(directory) / 'model.pt', encoder=ATTENTIVE)
            cpu = CpuRolloutPolicy(trainer)
            obs = np.zeros((2, self.native.OBS_SIZE), dtype=np.float32)
            hand = self.native.OBS_LAYOUT['hand'][0]
            obs[:, hand:hand + 2] = [[1, 0], [2, 1]]
            before = predict_head(cpu, obs)
            trainer.shared[0].cards.identity.weight.add_(0.5)
            torch.testing.assert_close(predict_head(cpu, obs), before)
            cpu.sync(trainer)
            self.assertFalse(torch.equal(before, predict_head(cpu, obs)))
            for choices in (False, True):
                if choices:
                    offset = self.native.OBS_LAYOUT['choices'][0]
                    obs[0, offset:offset + 3] = [self.native.CHOICE_KINDS.index('CARD'), 2, 1]
                features = trainer.features(obs)
                torch.testing.assert_close(predict_head(cpu, obs), trainer.policy_head(features))
                torch.testing.assert_close(predict_head(cpu, obs, value=True), trainer.value_head(features))
            self.assertFalse(any('lookup' in key for key in cpu.shared.state_dict()))

    def test_native_evaluation_sentinel_leaves_inactive_slot_untouched(self):
        env = self.native.VecEnv(2, 0, threads=1, max_steps=2, final_act=False, record=False, characters='DEFECT')
        env.reset([101, 102])
        start = env.obs[0].copy()
        legal = env.mask[0].copy()
        for _ in range(3):
            self.assertEqual(env.step(np.array([-1, env.mask[1].argmax()], dtype=np.int32)), 1)
            self.assertFalse(env.terminated[0] or env.truncated[0])
            np.testing.assert_array_equal(env.obs[0], start)
            np.testing.assert_array_equal(env.mask[0], legal)
        self.assertEqual(env.step(np.array([-1, -1], dtype=np.int32)), 2)
