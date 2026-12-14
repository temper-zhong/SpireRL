import copy
from pathlib import Path
import sys
import unittest

import numpy as np

from headless import simulator
from spirerl.live import LiveBridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_headless_live import game_seed
from spirerl.game_seeds import configure_evaluation
import json
import tempfile
from types import SimpleNamespace


def card(name, identity, *, targeted=False):
    return {'name': name, 'id': identity, 'has_target': targeted, 'is_playable': True, 'cost': 1, 'upgrades': 0}


def packet(screen='NONE', commands=(), **fields):
    return {'available_commands': list(commands), 'game_state': {
        'class': 'DEFECT', 'floor': 3, 'act': 1, 'current_hp': 65, 'max_hp': 75, 'gold': 85,
        'screen_type': screen, 'room_type': 'MonsterRoom', 'room_phase': 'COMPLETE', 'screen_state': {},
        **fields,
    }}


class LiveBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = simulator()
        except RuntimeError as error:
            if not isinstance(error.__cause__, ImportError):
                raise
            raise unittest.SkipTest(str(error)) from error

    def test_live_numeric_seed_is_encoded_as_the_games_base35_token(self):
        self.assertEqual(game_seed(22_000_000), 'EN46F')
        self.assertEqual(game_seed(0), '0')
        with self.assertRaises(ValueError):
            game_seed(-1)

    def test_old_live_entry_converts_start_and_verifies_echo(self):
        class Start:
            def execute(self, messages):
                messages.append(self.seed)

        class Game:
            @classmethod
            def from_json(cls, raw, commands):
                return raw['seed']

        actions = SimpleNamespace(StartGameAction=Start)
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'evaluation.json'
            configure_evaluation(actions, Game, report)
            action = actions.StartGameAction()
            action.seed = '20000000'
            commands = []
            action.execute(commands)
            self.assertEqual(commands, ['DBGIK'])
            self.assertEqual(action.seed, '20000000')
            self.assertEqual(Game.from_json({'seed': 20000000}, []), 20000000)
            with self.assertRaises(RuntimeError):
                Game.from_json({'seed': 128678593750}, [])
            self.assertEqual(json.loads(report.read_bytes()), [
                {'seed': 20000000, 'game_seed': 'DBGIK', 'received': 20000000}])

    def test_card_reward_during_combat_exposes_real_choices_and_only_legal_skip(self):
        n = self.native
        bridge = LiveBridge(n)
        cards = [card('Warcry', 'Warcry'), card('Exhume', 'Exhume'), card('Intimidate', 'Intimidate')]
        for skip in (True, False):
            message = packet('CARD_REWARD', ['choose', 'potion'] + (['skip'] if skip else []),
                             room_phase='COMBAT', combat_state={'hand': cards, 'turn': 2},
                             choice_list=['exhume', 'warcry', 'intimidate'], screen_state={'cards': cards},
                             potions=[{'id': 'Fire Potion', 'can_discard': True}])
            frame = bridge.projection(message)
            self.assertIsNone(frame.forced)
            self.assertEqual(frame.observation[n.OBS_LAYOUT['player'][0] + 7], 2)
            self.assertEqual(frame.observation[n.OBS_LAYOUT['global'][0] + 26], 3)
            expected = {n.ACT_CHOOSE + i: f'choose {j}' for i, j in enumerate((1, 0, 2))}
            if skip:
                expected[n.ACT_CHOOSE + 3] = 'skip'
            self.assertEqual(frame.commands, expected)

    def test_combat_uses_actual_slot_indices_and_hides_draw_order_and_seed(self):
        n = self.native
        bridge = LiveBridge(n)
        strike = card('Strike', 'Strike_B', targeted=True)
        defend = card('Defend', 'Defend_B')
        dead = {'id': 'Sentry', 'max_hp': 42, 'current_hp': 0, 'is_gone': True}
        live = {'id': 'Sentry', 'max_hp': 39, 'current_hp': 12, 'intent': 'ATTACK',
                'move_adjusted_damage': 9, 'move_hits': 1, 'move_id': 4}
        message = packet(commands=('play', 'end', 'potion'), seed=22000000, room_phase='COMBAT',
                         potions=[{'id': 'Fire Potion', 'requires_target': True, 'can_use': True, 'can_discard': True}],
                         combat_state={'player': {'energy': 2}, 'hand': [strike, defend], 'turn': 2,
                                       'draw_pile': [defend, strike], 'monsters': [dead, live]})
        frame = bridge.projection(message)
        self.assertEqual(frame.commands, {
            1: 'play 1 1', 5: 'play 2', n.ACT_POTION + 1: 'potion use 0 1', n.ACT_DISCARD: 'potion discard 0',
            n.ACT_END_TURN: 'end',
        })
        self.assertEqual(frame.mask.shape, (n.N_ACTIONS,))
        changed = copy.deepcopy(message)
        changed['game_state']['seed'] = 123
        changed['game_state']['combat_state']['draw_pile'].reverse()
        changed['game_state']['combat_state']['monsters'][1]['move_id'] = 7
        np.testing.assert_array_equal(frame.observation, bridge.projection(changed).observation)

    def test_map_and_shop_retain_real_commands_and_exit_after_leaving(self):
        n = self.native
        bridge = LiveBridge(n)
        screen = {'current_node': {'x': 2, 'y': 1}, 'next_nodes': [{'x': 4, 'y': 2, 'symbol': 'E'}]}
        map_frame = bridge.projection(packet('MAP', ['choose'], screen_state=screen, choice_list=['x=4']))
        self.assertEqual(map_frame.commands, {n.ACT_CHOOSE + 4: 'choose 0'})
        bridge.sent('choose 0')
        shop = bridge.projection(packet('SHOP_SCREEN', ['leave'], screen_state={}))
        self.assertEqual(shop.commands, {n.ACT_CHOOSE + 14: 'leave'})
        bridge.sent('leave')
        room = bridge.projection(packet('SHOP_ROOM', ['choose', 'proceed'], choice_list=['shop']))
        self.assertEqual(room.forced, 'proceed')
        g = n.OBS_LAYOUT['global'][0]
        self.assertEqual(tuple(room.observation[g + 10:g + 12]), (4, 2))

    def test_neow_and_card_reward_buttons_are_projected_in_order(self):
        n = self.native
        bridge = LiveBridge(n)
        neow = bridge.projection(packet('EVENT', ['choose'], room_type='NeowRoom',
                                       choice_list=['Lose all Gold Obtain a random rare Relic'],
                                       screen_state={'event_name': 'Neow', 'options': [
                                           {'label': 'Lose all Gold Obtain a random rare Relic', 'choice_index': 0},
                                       ]}))
        c = n.OBS_LAYOUT['choices'][0]
        self.assertEqual(tuple(neow.observation[c:c + 3]), (n.CHOICE_KINDS.index('NEOW_OPTION'), 14, 4))
        reward = bridge.projection(packet('CARD_REWARD', ['choose', 'skip'], choice_list=['Defend', 'Strike'],
                                         screen_state={'cards': [card('Strike', 'Strike_B'), card('Defend', 'Defend_B')]}))
        self.assertEqual(reward.commands, {n.ACT_CHOOSE: 'choose 1', n.ACT_CHOOSE + 1: 'choose 0',
                                           n.ACT_CHOOSE + 2: 'skip'})
