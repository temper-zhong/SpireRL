from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from headless import ROOT, STS1_SHARED, make_trainer, simulator

if not (ROOT / 'external/spirenet-v2.2/py/spire/__init__.py').is_file():
    raise unittest.SkipTest('Optional SpireNet v2.2 sources are absent')

import spire
from scripts.train_spirenet_sts1 import compare, digest, restore
from spirerl.spirenet import CONFIG, Frames, Kind, Model, TerminalReason, collect, learner_for, sample
from supervisor import atomic_json
from _spirenet_v22.rollout import GAEConfig, gae


class SpireNetSTS1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = simulator()
        cls.frames = Frames(cls.n)
        torch.set_num_threads(1)

    def test_cli_not_shadowed(self):
        self.assertEqual(Path(spire.__file__).resolve(), ROOT / 'spire.py')

    def test_reward_and_gae_cross_storage_cut_only_within_episode(self):
        segments = []
        store = self.frames.store(segments.append)
        counts = [0, 0]
        for seed, outcome in [(10, TerminalReason.WIN), (11, TerminalReason.DEATH)]:
            store.begin_episode(0, [1], seed_id=seed)
            row = np.zeros(9)
            row[1] = 80
            obs = self.frames.facts(row, counts, Kind.MAP, 2)
            for i in range(258):
                store.add_step(0, obs, None, 0, -.69, 0., 0)
            store.end_episode(0, self.frames.facts(row, counts, Kind.TERMINAL, 0, reason=outcome))
        self.assertEqual([len(s) for s in segments], [256, 2, 256, 2])
        self.assertTrue(all(s.win_mask.all() for s in segments))
        for s in segments:
            self.assertTrue((s.win == (s.meta.seed_id == 10)).all())
        adv, _ = gae(segments, GAEConfig(gamma=1., macro_micro=True, lam_macro=.99,
                                         lam_micro=.99, stitch_segments=True))
        self.assertAlmostEqual(adv[255], .99**2, places=6)
        self.assertAlmostEqual(adv[257], 1., places=6)
        self.assertAlmostEqual(adv[-3], -.1 * .99**2, places=6)
        self.assertAlmostEqual(adv[-1], -.1, places=6)

    def test_kill_bonuses_exclude_escape_and_death(self):
        before = np.zeros((5, 22), dtype=np.float32)
        before[:, 7] = 1
        before[:, 8] = [4, 7, 4, 7, 5]
        before[2, 17] = self.n.POTION_NAMES.index('Smoke Bomb') + 1
        after = np.zeros((5, 9))
        after[1, 7] = 1
        result = self.frames.kills(before, after, np.array([0, 0, self.n.ACT_POTION, 0, 0]),
                                   np.arange(5) == 3, np.arange(5) == 1)
        np.testing.assert_array_equal(result, [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0]])

    def test_actor_and_upstream_update_on_native_games(self):
        torch.manual_seed(101)
        with TemporaryDirectory() as tmp:
            t = make_trainer(self.n, Path(tmp) / 'new.pt', encoder=STS1_SHARED, character='WATCHER')
            learner = learner_for(t, minibatch=256, micro_batch=32)
            env = self.n.VecEnv(4, 0, characters='WATCHER')
            env.reset([100, 101, 102, 103])
            legal = np.zeros((4, self.n.N_ACTIONS), bool)
            legal[:, 84] = True
            actions, logp, _ = sample(t, env.obs, legal, torch.full((4,), .03))
            np.testing.assert_array_equal(actions, [84] * 4)
            np.testing.assert_allclose(logp, 0., atol=1e-6)
            segments, games = collect(self.n, t, 'WATCHER', 300, 3, 2, 0, learner.cfg)
            self.assertEqual(len(games), 3)
            self.assertEqual({g['seed'] for g in games}, {s.meta.seed_id for s in segments})
            self.assertTrue(all(s.win_mask.all() for s in segments))
            old = learner.ema.policy_head.gate.weight.clone()
            metrics = learner.update(segments)
            self.assertEqual(metrics['illegal_chosen'], 0)
            self.assertEqual(metrics['nonfinite_skipped'], 0)
            self.assertLess(metrics['first_minibatch_kl'], 1e-5)
            self.assertEqual(metrics['samples'], sum(g['steps'] for g in games))
            self.assertFalse(torch.equal(learner.ema.policy_head.gate.weight, old))
            self.assertTrue(torch.equal(t.policy_head.gate.weight, old))
            Model(t).load_state_dict(learner.ema.state_dict())
            self.assertTrue(torch.equal(t.policy_head.gate.weight, learner.ema.policy_head.gate.weight))
            folder = Path(tmp)
            base = 300_000_300
            atomic_json(folder / 'manifest.json', dict(settings=dict(seed=300, slots=2),
                                                       upstream_config=digest(CONFIG)))
            learner.save(folder / 'WATCHER/learner.pt', extra=dict(
                role='WATCHER', parent='initial', first_seed=base, sts1_signature=t.signature, games=3))
            resumed = learner_for(t, minibatch=256, micro_batch=32)
            self.assertEqual(restore(resumed, folder, 'WATCHER', 'initial', t.signature, base, 2), 3)
            self.assertEqual(resumed.version, learner.version)
            self.assertEqual(resumed.ema_steps, learner.ema_steps)
            self.assertTrue(resumed.opt.state)
            self.assertTrue(torch.equal(learner.ema.policy_head.gate.weight, resumed.ema.policy_head.gate.weight))
            with self.assertRaises(ValueError):
                restore(resumed, folder, 'WATCHER', 'initial', t.signature, base, 3)

    def test_comparison_rejects_mismatched_panels(self):
        def row(seed):
            return dict(seed=seed, act=1, floor=5, win=False)

        with self.assertRaises(ValueError):
            compare(dict(rows=[row(1)]), dict(rows=[row(2)]))


if __name__ == '__main__':
    unittest.main()
