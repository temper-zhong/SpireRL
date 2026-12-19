from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from headless import simulator, make_trainer, TACTICAL
from scripts.audit_v4_sts1 import block, paired, replay
from scripts.headless_reward_ab import evaluate
from scripts import train_v4
from spirerl import sts1


class NativeSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = simulator()

    def play(self, role, seed, card):
        # Extra-card starts are used only to reach single-card fixtures.
        n = self.native
        env = n.VecEnv(1, 0, threads=1, final_act=False, characters=role, start_share=1., start_max=6)
        env.reset([seed])
        for _ in range(8):
            if env.obs[0, 7]:
                break
            self.assertEqual(env.step([int(np.flatnonzero(env.mask[0])[0])]), 0)
        before = env.obs[0].copy()
        self.assertTrue(before[7])
        hand = block(n, before, 'hand')
        slots = np.flatnonzero((hand[:, 0] == n.CARD_IDS.index(card)+1) & (hand[:, 1] == 0))
        move = n.ACT_PLAY + int(slots[0]) * n.OBS_LAYOUT['monsters'][1]
        self.assertTrue(env.mask[0, move])
        copy = env.env(0)
        self.assertTrue(copy.step(move))
        np.testing.assert_array_equal(env.obs[0], before)
        self.assertEqual(env.step([move]), 0)
        np.testing.assert_array_equal(copy.observe(), env.obs[0])
        return before, env.obs[0].copy()

    def test_focus_matches_real_actions(self):
        n = self.native
        facts = sts1.card_facts(n)
        col = n.N_PLAYER_BASE + n.PLAYER_STATUS_NAMES.index('FOCUS')
        for seed, card, amount in [(4, 'Reprogram', -1), (63, 'Hyperbeam', -3), (46, 'Defragment', 1)]:
            with self.subTest(card=card):
                x, y = self.play('DEFECT', seed, card)
                delta = block(n, y, 'player')[0, col] - block(n, x, 'player')[0, col]
                self.assertEqual(delta, amount)
                self.assertEqual(facts[0, n.CARD_IDS.index(card), n.CARD_FACT_NAMES.index('self_Focus')], delta)
        # EMPTY is an orb enum value. Observation 1 is an open slot, not a charged orb.
        x, y = self.play('DEFECT', 1, 'Dualcast')
        self.assertEqual(block(n, x, 'class')[0, n.CLASS_ORBS], n.ORB_NAMES.index('LIGHTNING') + 1)
        self.assertEqual(block(n, y, 'class')[0, n.CLASS_ORBS], n.ORB_NAMES.index('EMPTY') + 1)
        self.assertEqual(block(n, x, 'monsters')[0, 1] - block(n, y, 'monsters')[0, 1], 16)

    def test_watcher_energy_draw_and_visible_damage(self):
        n = self.native
        facts = sts1.card_facts(n)
        x, y = self.play('WATCHER', 0, 'Miracle')
        gain = block(n, y, 'player')[0, 3] - block(n, x, 'player')[0, 3]
        self.assertEqual(gain, 1)
        self.assertEqual(facts[0, n.CARD_IDS.index('Miracle'), n.CARD_FACT_NAMES.index('energy')], gain)
        x, y = self.play('WATCHER', 124, 'EmptyMind')
        drawn = block(n, x, 'player')[0, 6] - block(n, y, 'player')[0, 6]
        self.assertEqual(drawn, 2)
        self.assertEqual(facts[0, n.CARD_IDS.index('EmptyMind'), n.CARD_FACT_NAMES.index('draw')], drawn)
        x, y = self.play('WATCHER', 4, 'Eruption')
        self.assertEqual(block(n, y, 'class')[0, 1], n.STANCE_NAMES.index('WRATH'))
        self.assertEqual(block(n, x, 'monsters')[0, 8], 11)
        self.assertEqual(block(n, y, 'monsters')[0, 8], 22)

    def test_only_unambiguous_card_skip_decisions_are_regularized(self):
        rows = torch.zeros(4, 64, 6)
        legal = torch.zeros(4, 64, dtype=torch.bool)
        legal[:, :2] = True
        legal[1:3, 2] = True
        card, skip = torch.zeros_like(legal), torch.zeros_like(legal)
        card[:, 0], skip[:, 1] = True, True
        card[2, 2] = True
        rows[2, 2, 3] = 1
        skip[3, 1] = False
        self.assertEqual(sts1.isolated_offer(rows, legal, card, skip).tolist(), [True, False, False, False])

    def test_evaluation_logging_preserves_trajectories_and_replays(self):
        n = self.native
        config = dict(ascension=0, act4_heart=False, character='WATCHER')
        seeds = [0, 1, 5]
        trainer = SimpleNamespace(device='cpu')
        recorded = []
        with patch('scripts.headless_reward_ab.predict_head',
                   side_effect=lambda t, x: torch.zeros(len(x), n.N_ACTIONS)):
            old = evaluate(n, config, trainer, seeds, multiselect_guard=True)
            new = evaluate(n, config, trainer, seeds, multiselect_guard=True, on_episode=recorded.append)
        self.assertEqual(old, new)
        logs = sorted(recorded, key=lambda item: item['slot'])
        report = replay(n, 'WATCHER', seeds, [e['actions'] for e in logs], rows=old)
        self.assertEqual(report['verified_ends'], len(seeds))
        self.assertEqual(report['decisions'], sum(e['steps'] for e in old))
        self.assertEqual(report['verified_exit'], 1)

    def test_fixed_checkpoint_cannot_be_reinterpreted_as_original(self):
        n = self.native
        original = n.CARD_FACTS.copy()
        with TemporaryDirectory() as folder:
            p = Path(folder)/'test.pt'
            t = make_trainer(n, p, encoder=TACTICAL, character='DEFECT', sts1_fixes=True)
            t.save(p)
            loaded = make_trainer(n, p, character='DEFECT')
            self.assertTrue(loaded.shared.sts1_fixes)
            focus = n.CARD_FACT_NAMES.index('self_Focus')
            card = n.CARD_IDS.index('Hyperbeam') + 1
            self.assertLess(loaded.shared.cards.facts[0, card, focus].item(), 0)
            self.assertEqual(loaded.shared.ratings[0, card, 3].item(), 0)
            with self.assertRaisesRegex(ValueError, 'STS1'):
                make_trainer(n, p, character='DEFECT', sts1_fixes=False)
            np.testing.assert_array_equal(n.CARD_FACTS, original)

    def test_revision_two_requires_an_isolated_manifest(self):
        with patch('sys.argv', ['train_v4.py', '--sts1-fixes']):
            with self.assertRaisesRegex(ValueError, 'separate'):
                train_v4.main()
        with TemporaryDirectory() as tmp, patch.object(train_v4, 'ROOT', Path(tmp)), \
                patch.object(train_v4, 'supervise') as run:
            args = ['train_v4.py', '--output', tmp]
            with patch('sys.argv', args + ['--sts1-fixes']):
                train_v4.main()
            config = run.call_args.args[1]
            self.assertTrue(config['sts1_fixes'])
            self.assertEqual(config['revision'], 2)
            with patch('sys.argv', args), self.assertRaisesRegex(ValueError, 'Different experiment'):
                train_v4.main()

    def test_reward_label_gradients_ignore_leave_when_gold_remains(self):
        n = self.native
        with TemporaryDirectory() as tmp:
            t = make_trainer(n, Path(tmp)/'trial.pt', encoder=TACTICAL, character='DEFECT', sts1_fixes=True)
        model = t.shared
        obs = torch.zeros(2, n.OBS_SIZE)
        obs[:, 6] = n.SCREEN_NAMES.index('REWARDS')
        choices = model.block(obs, 'choices')
        choices[:, 0, 0] = n.CHOICE_KINDS.index('CARD')
        choices[:, 0, 1] = n.CARD_IDS.index('Glacier') + 1
        choices[:, 1, 0] = n.CHOICE_KINDS.index('SKIP')
        choices[1, 2, 0] = n.CHOICE_KINDS.index('GOLD')
        mask = torch.zeros(2, n.N_ACTIONS, dtype=torch.bool)
        mask[:, 81:83] = True
        mask[1, 83] = True
        logits = torch.zeros(2, n.N_ACTIONS, requires_grad=True)
        probs = logits.masked_fill(~mask, -1e8).softmax(1)
        model.action_loss(obs, model(obs), mask, probs).backward()
        self.assertGreater(logits.grad[0, 82].item(), 0)
        self.assertEqual(logits.grad[1].count_nonzero(), 0)

    def test_paired_scores_use_seed_and_reject_different_panels(self):
        a = dict(attempted=0, rows=[dict(seed=1, floor=5), dict(seed=2, floor=10)])
        b = dict(attempted=1, rows=[dict(seed=2, floor=11), dict(seed=1, floor=6)])
        self.assertEqual(paired(a, b)['bootstrap95'], [1., 1.])
        b['rows'][0]['seed'] = 3
        with self.assertRaises(ValueError):
            paired(a, b)
