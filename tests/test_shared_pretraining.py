import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from headless import STS1_SHARED, STS1_V5, make_trainer, simulator
from scripts.pretrain_shared import NATIVE, ROLES, checked_commit, configuration, lane, train
from scripts.train_v3 import digest


class SharedPretraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = simulator()
        torch.set_num_threads(1)

    def test_all_roles_share_all_learned_tensors_and_fork_a_fresh_optimizer(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'shared.pt'
            t = make_trainer(self.n, path, encoder=STS1_SHARED)
            self.assertEqual(t.character_name, 'SHARED')
            records = []
            for role in ROLES:
                env = self.n.Env()
                env.reset(137, 0, False, role)
                records.append(env.observe())
            x = np.stack(records)
            features = t.features(x)
            logits = t.policy_head(features)
            loss = logits[:, 80].sum() + t.value_head(features).sum()
            loss.backward()
            gradients = t.shared.role.weight.grad
            for name in NATIVE.values():
                self.assertGreater(gradients[self.n.CHARACTERS.index(name) + 1].norm().item(), 0)
            t.optimizer.step()
            t.total_updates = 9
            t.save(path)
            resume = make_trainer(self.n, path, resume_training=True)
            self.assertEqual(resume.total_updates, 9)
            self.assertTrue(resume.optimizer.state)
            before = digest(path)
            with torch.no_grad():
                expected = t.policy_head(t.features(x))
                for i, role in enumerate(ROLES):
                    f = make_trainer(self.n, path, character=role, resume_training=True)
                    self.assertFalse(f.optimizer.state)
                    self.assertEqual(f.total_updates, 0)
                    for a, b in zip(
                        (t.shared, t.policy_head, t.value_head),
                        (f.shared, f.policy_head, f.value_head),
                        strict=True,
                    ):
                        for k, v in a.state_dict().items():
                            self.assertTrue(torch.equal(v, b.state_dict()[k]))
                    actual = f.policy_head(f.features(x[i : i + 1]))[0]
                    torch.testing.assert_close(actual, expected[i], atol=2e-5, rtol=2e-5)
                f.save(Path(tmp) / 'one.pt')
            self.assertEqual(digest(path), before)
            with self.assertRaises(ValueError):
                make_trainer(self.n, Path(tmp) / 'one.pt', character=ROLES[0])
            with self.assertRaises(ValueError):
                make_trainer(self.n, path, encoder=STS1_V5, character='WATCHER')
            with self.assertRaises(ValueError):
                make_trainer(self.n, path, character='UNKNOWN')

    def test_partial_rollouts_resume_every_role(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(5, 'cpu', 1)
            cfg.update(num_envs=2, horizon=3, batch_size=8)
            with patch('scripts.pretrain_shared.evaluate_all', return_value={'per_role': 0}) as p:
                train(root, cfg, 'test', max_updates=1)
                c = checked_commit(root)
                self.assertEqual(c['updates'], 1)
                train(root, cfg, 'test2', max_updates=1)
                p.assert_called_once()
            latest = checked_commit(root)
            self.assertEqual(latest['updates'], 2)
            self.assertNotEqual(c['sha256'], latest['sha256'])
            self.assertEqual(latest['sha256'], digest(root / 'shared.pt'))
            first_model = make_trainer(self.n, root / 'initial.pt')
            self.assertEqual(first_model.total_updates, 0)
            current = make_trainer(self.n, root / 'shared.pt')
            for name in NATIVE.values():
                idx = self.n.CHARACTERS.index(name) + 1
                self.assertFalse(
                    torch.equal(first_model.shared.role.weight[idx], current.shared.role.weight[idx])
                )
            for r in ROLES:
                env, t = lane(self.n, cfg, r, 5, latest['lanes'][r])
                self.assertEqual(t['decisions'], 12)
                self.assertEqual(t['starts'], 2)
                self.assertTrue(env.live.all())
                self.assertEqual(env.snapshot(), latest['lanes'][r]['environment'])
            first, second = [json.loads(p.read_bytes()) for p in sorted((root / 'rounds').glob('*.json'))]
            self.assertEqual(sum(len(x['starts']) for x in first['lanes'].values()), 8)
            self.assertTrue(all(not x['starts'] for x in second['lanes'].values()))
            (root / latest['checkpoint']).write_bytes(b'bad')
            with self.assertRaises(RuntimeError):
                checked_commit(root)

    def test_equal_budgets_and_independent_streams(self):
        cfg = configuration()
        self.assertEqual(cfg['target'], 4 * cfg['per_role'])
        self.assertEqual(len(ROLES), 4)
        self.assertEqual(cfg['stages'][-1], cfg['per_role'])
        self.assertEqual(configuration(3)['stages'], [3])
        heldout = set()
        for r in ROLES:
            seeds = set(cfg['evaluation_seeds'][r])
            self.assertTrue(heldout.isdisjoint(seeds))
            self.assertLess(max(seeds), min(cfg['training_seeds'].values()))
            heldout.update(seeds)
        with self.assertRaises(ValueError):
            configuration(0)
