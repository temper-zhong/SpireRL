import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from headless import ATTENTIVE, make_trainer, simulator
from headless_policy import predict_head
from scripts.headless_search_fleet import CpuRolloutPolicy, feature_backend


class FeatureBackendTests(unittest.TestCase):
    def test_optional_extension_can_be_absent(self):
        original_path = list(sys.path)
        with patch.dict(sys.modules, {'sts_features': None}):
            self.assertIsNone(feature_backend(False))
            self.assertIsNone(feature_backend('auto'))
            with self.assertRaisesRegex(RuntimeError, 'build_headless'):
                feature_backend(True)
        self.assertEqual(sys.path, original_path)


class NativeFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = simulator()
        except RuntimeError as error:
            if isinstance(error.__cause__, ImportError):
                raise unittest.SkipTest(str(error)) from error
            raise
        if feature_backend('auto') is None:
            raise unittest.SkipTest('Build sts_features to test native CPU inference')
        torch.set_num_threads(1)

    def setUp(self):
        with TemporaryDirectory() as directory:
            self.trainer = make_trainer(self.native, Path(directory) / 'new.pt', encoder=ATTENTIVE, device='cpu')
        self.reference = CpuRolloutPolicy(self.trainer, native_features=False)
        self.compiled = CpuRolloutPolicy(self.trainer, native_features=True)
        self.assertIsNotNone(self.compiled.backend)

    @torch.inference_mode()
    def assert_same_inference(self, obs):
        frozen = obs.copy()
        x = torch.from_numpy(obs)
        reference = self.reference.shared[0](x)
        actual = self.compiled.shared[0](x)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        hidden = self.reference.features(obs)
        torch.testing.assert_close(self.compiled.features(obs), hidden, rtol=0, atol=0)
        for value in (False, True):
            expected = predict_head(self.reference, obs, value=value)
            torch.testing.assert_close(predict_head(self.compiled, obs, value=value), expected, rtol=0, atol=0)
        np.testing.assert_array_equal(obs, frozen)
        return actual

    def test_four_characters_at_rollout_and_search_batch_sizes(self):
        characters = ['IRONCLAD', 'THE_SILENT', 'DEFECT', 'WATCHER'] * 8
        env = self.native.VecEnv(32, 0, threads=1, max_steps=5000, final_act=False,
                                 record=False, characters=characters)
        env.reset(list(range(18080, 18112)))
        rng = np.random.default_rng(628)
        for step in range(24):
            if step in (0, 7, 23):
                for size in (1, 3, 4, 5, 12, 32):
                    with self.subTest(step=step, size=size):
                        self.assert_same_inference(env.obs[:size])
            actions = [rng.choice(np.flatnonzero(mask)) for mask in env.mask]
            self.assertEqual(env.step(np.asarray(actions, dtype=np.int32)), 0)

    def test_upgrades_and_choices_match_across_weight_refresh(self):
        n = self.native
        obs = np.zeros((8, n.OBS_SIZE), dtype=np.float32)
        hand, _, width = n.OBS_LAYOUT['hand']
        obs[:, hand:hand + 3] = [1, 0, 1]
        obs[:, hand + width:hand + width + 3] = [1, 1, 0]
        # The final map row can encode edges outside the three visible bits.
        offset, _, _ = n.OBS_LAYOUT['map']
        obs[:, offset + 1] = [0, 1, 5, 7, 8, 16, 2**30, -(2**31)]
        self.assert_same_inference(obs)
        start, count, width = n.OBS_LAYOUT['choices']
        choices = obs[:, start:start + count * width].reshape(len(obs), count, width)
        for i, kind in enumerate(('CARD', 'MATCH_CARD', 'RELIC', 'POTION', 'MAP_NODE', 'NEOW_OPTION', 'GOLD')):
            item = 2000 if kind == 'GOLD' else 1
            choices[i, -1-i] = [n.CHOICE_KINDS.index(kind), item, 1, -1, 3, 2]
        previous = self.assert_same_inference(obs)
        with torch.no_grad():
            self.trainer.shared[0].cards.identity.weight[1].add_(0.25)
            self.trainer.shared[0].relics.identity.weight[1].sub_(0.125)
            self.trainer.shared[0].potions.identity.weight[1].mul_(2)
        # Both snapshots remain immutable until the synchronization boundary.
        torch.testing.assert_close(self.assert_same_inference(obs), previous, rtol=0, atol=0)
        self.reference.sync(self.trainer)
        self.compiled.begin_sync(self.trainer)
        self.compiled.finish_sync()
        self.assertFalse(torch.equal(previous, self.assert_same_inference(obs)))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA snapshot test')
    @torch.no_grad()
    def test_pinned_weight_refresh_rebinds_native_lookup_tables(self):
        with TemporaryDirectory() as directory:
            learner = make_trainer(self.native, Path(directory) / 'new.pt', encoder=ATTENTIVE, device='cuda')
        compiled = CpuRolloutPolicy(learner, native_features=True)
        reference = CpuRolloutPolicy(learner, native_features=False)
        obs = np.zeros((4, self.native.OBS_SIZE), dtype=np.float32)
        hand = self.native.OBS_LAYOUT['hand'][0]
        obs[:, hand:hand+2] = [1, 1]
        prior = predict_head(compiled, obs)
        for _ in range(2):
            learner.shared[0].cards.identity.weight[1].add_(0.5)
            compiled.begin_sync(learner)
            reference.sync(learner)
            compiled.finish_sync()
            actual = predict_head(compiled, obs)
            self.assertFalse(torch.equal(prior, actual))
            torch.testing.assert_close(actual, predict_head(reference, obs), rtol=0, atol=0)
            prior = actual

    def test_invalid_ids_cannot_index_the_embedding_tables(self):
        n = self.native
        for block, field, value in (('hand', 0, self.trainer.shared[0].cards.count),
                                    ('hand', 1, 2), ('relics', 0, -1), ('monsters', 7, float('nan')),
                                    ('choices', 0, len(n.CHOICE_KINDS)), ('class', 0, 1.5)):
            with self.subTest(block=block, field=field, value=value):
                obs = np.zeros((1, n.OBS_SIZE), dtype=np.float32)
                obs[0, n.OBS_LAYOUT[block][0] + field] = value
                with self.assertRaises(IndexError):
                    predict_head(self.compiled, obs)
