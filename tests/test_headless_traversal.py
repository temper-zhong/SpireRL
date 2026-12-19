import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from headless import simulator
from spirerl.rewards import baseline
from spirerl.traversal import TraversalPolicy


class Battle:
    def __init__(self, obs, legal, native):
        self.state = obs.copy()
        self.legal = legal.copy()
        self.native = native
        self.done = False
        self.lost = False
        self.won = False

    def clone(self):
        return Battle(self.state, self.legal, self.native)

    def observe(self):
        return self.state.copy()

    def mask(self):
        return self.legal

    def step(self, action):
        if not self.legal[action]:
            return False
        g = self.native.OBS_LAYOUT['global'][0]
        monsters = self.native.OBS_LAYOUT['monsters'][0]
        if action == 0:  # Defend
            self.lost = self.done = True
            self.state[g] = 0
        elif action == 5:  # Strike
            self.state[monsters + 1] -= 6
        elif action == 10:  # Upgraded Strike that ends this fight
            self.state[monsters + 1] = 0
            self.state[monsters + 4] = 1
            self.state[g + 7] = 0
        return True


class TraversalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = simulator()
        except RuntimeError as error:
            if not isinstance(error.__cause__, ImportError):
                raise
            raise unittest.SkipTest(str(error)) from error

    def setUp(self):
        n = self.native
        self.predict = Mock(side_effect=AssertionError('This case should finish without a rollout prediction'))
        self.policy = TraversalPolicy(n, self.predict)
        self.obs = np.zeros(n.OBS_SIZE, dtype=np.float32)
        g = n.OBS_LAYOUT['global'][0]
        self.obs[g:g + 2] = (70, 80)
        self.obs[g + 7] = 1
        self.obs[n.OBS_LAYOUT['player'][0] + 7] = 1
        self.monsters = n.OBS_LAYOUT['monsters'][0]
        self.obs[self.monsters:self.monsters + 3] = (1, 9, 9)
        self.obs[self.monsters + 7] = n.INTENT_NAMES.index('DEFEND') + 1
        hand, _, width = n.OBS_LAYOUT['hand']
        defend = n.CARD_IDS.index('Defend_R') + 1
        strike = n.CARD_IDS.index('Strike_R') + 1
        for slot, card in enumerate(((defend, 0, 1), (strike, 0, 1), (strike, 1, 1))):
            self.obs[hand + slot * width:hand + slot * width + 3] = card
        self.legal = np.zeros(n.N_ACTIONS, dtype=bool)
        self.legal[[0, 5, 10, n.ACT_END_TURN]] = True
        self.logits = np.zeros(n.N_ACTIONS, dtype=np.float32)
        self.logits[0] = 3

    def choose(self):
        battle = Battle(self.obs, self.legal, self.native)
        env = SimpleNamespace(obs=battle.state[None, :], env=lambda slot: battle)
        result = self.policy(env, 0, self.logits, self.legal)
        np.testing.assert_array_equal(battle.state, self.obs)
        return result

    def test_quiet_turn_picks_direct_damage_without_rolling_the_fight(self):
        self.assertEqual(self.choose(), 10)
        self.assertEqual(self.policy.stats['simple_decisions'], 1)
        self.assertEqual(self.policy.stats['searched_decisions'], 0)
        self.assertEqual(self.policy.stats['simulated_steps'], 2)
        self.predict.assert_not_called()

    def test_hidden_intent_searches_and_stops_each_decided_branch(self):
        self.obs[self.monsters + 7] = self.native.INTENT_NAMES.index('NONE') + 1
        self.legal[[5, self.native.ACT_END_TURN]] = False
        self.assertEqual(self.choose(), 10)
        self.assertEqual(self.policy.stats['searched_decisions'], 1)
        self.assertEqual(self.policy.stats['simulated_steps'], 2)
        self.predict.assert_not_called()

    def test_search_respects_its_horizon_and_candidate_cap(self):
        self.obs[self.monsters + 7] = self.native.INTENT_NAMES.index('ATTACK') + 1
        self.obs[self.monsters + 8:self.monsters + 10] = (25, 1)
        rollout_logits = self.logits.copy()
        rollout_logits[5] = 4
        self.predict.side_effect = lambda obs: np.repeat(rollout_logits[None, :], len(obs), axis=0)
        self.policy = TraversalPolicy(self.native, self.predict, candidates=2, rollout_steps=2)
        self.assertEqual(self.choose(), 5)
        self.assertEqual(self.policy.stats['branches'], 2)
        self.assertEqual(self.policy.stats['simulated_steps'], 3)

    def test_uncovered_attack_with_only_defend_does_not_search(self):
        self.obs[self.monsters + 7] = self.native.INTENT_NAMES.index('ATTACK') + 1
        self.obs[self.monsters + 8:self.monsters + 10] = (25, 1)
        self.legal[[5, 10]] = False
        self.logits[self.native.ACT_END_TURN] = 4
        self.assertEqual(self.choose(), 0)
        self.assertEqual(self.policy.stats['simple_decisions'], 1)
        self.assertEqual(self.policy.stats['simulated_steps'], 0)

    def test_multiple_searches_share_depth_but_preserve_critic_batch_shapes(self):
        self.obs[self.monsters + 7] = self.native.INTENT_NAMES.index('NONE') + 1
        other = self.obs.copy()
        other[0] = 15
        battles = [Battle(row, self.legal, self.native) for row in (self.obs, other)]
        env = SimpleNamespace(obs=np.stack((self.obs, other)), env=battles.__getitem__)
        outputs = self.logits.copy()
        outputs[5] = 4
        predict = Mock(side_effect=lambda obs: np.tile(outputs, (len(obs), 1)))
        critic = Mock(side_effect=lambda obs: obs[:, 0] - obs[:, self.monsters + 1])

        def planner():
            return TraversalPolicy(self.native, predict, candidates=3, rollout_steps=2, predict_values=critic,
                                   value_weight=0.5, reward=baseline)

        solo = planner()
        expected = [solo(env, i, self.logits, self.legal) for i in (1, 0)]
        self.assertEqual((predict.call_count, critic.call_count), (2, 2))
        leaf_batches = [call.args[0] for call in critic.call_args_list]
        predict.reset_mock()
        critic.reset_mock()
        combined = planner()
        self.assertEqual(combined.choose_many(env, [1, 0], [self.logits] * 2, [self.legal] * 2), expected)
        self.assertEqual(combined.stats, solo.stats)
        self.assertEqual((predict.call_count, critic.call_count), (1, 2))
        for previous, call in zip(leaf_batches, critic.call_args_list, strict=True):
            np.testing.assert_array_equal(call.args[0], previous)
        critic.reset_mock()
        combined.batch_leaves = True
        self.assertEqual(combined.choose_many(env, [1, 0], [self.logits] * 2, [self.legal] * 2), expected)
        self.assertEqual(critic.call_count, 1)
        np.testing.assert_array_equal(critic.call_args.args[0], np.concatenate(leaf_batches))

    def test_value_head_scores_live_leaves_without_overriding_terminal_loss(self):
        n = self.native
        g = n.OBS_LAYOUT['global'][0]
        critic = Mock(return_value=np.array([3.0, 1.0]))
        policy = TraversalPolicy(n, self.predict, predict_values=critic, reward=Mock(), value_weight=1.0)

        def leaf(hp, *, lost=False):
            obs = self.obs[None].copy()
            obs[0, g] = hp
            return SimpleNamespace(obs=obs, env=SimpleNamespace(done=lost, lost=lost), escaped=False,
                                   potions_used=0, reward_sum=0.0, discount=0.9)

        scores = policy._scores([leaf(20), leaf(70), leaf(0, lost=True)], 9)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertEqual(len(critic.call_args.args[0]), 2)


if __name__ == '__main__':
    unittest.main()
