import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import fleet
import spire
import supervisor
from spirerl import role_support

ROOT = Path(__file__).resolve().parents[1]


class ParallelCharacterTests(unittest.TestCase):
    def test_shared_scripts_only_match_their_own_worker(self):
        roots = fleet.worker_roots()
        for script in ('agent_entry.py', 'supervisor.py'):
            for root in roots.values():
                command = ['python', (ROOT / script).as_posix(), '--worker-root', root.as_posix()]
                matches = [path for path in roots.values() if supervisor.matches_worker(command, script, path)]
                self.assertEqual(matches, [root])
                self.assertTrue(supervisor.matches_worker(['python', str(root / script)], script, root))
                self.assertFalse(supervisor.matches_worker(command[:-1], script, root))

    def test_live_workers_use_project_interpreter_and_declared_directories(self):
        for root in fleet.worker_roots().values():
            self.assertEqual(fleet.worker_directory(root), root)
            self.assertEqual(spire.python_executable(root), ROOT / '.venv/Scripts/python.exe')
        with self.assertRaises(fleet.argparse.ArgumentTypeError):
            fleet.worker_directory(ROOT.parent)

    def test_roles_have_disjoint_paths_and_manifest_cannot_escape_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'fleet.json').write_text(json.dumps({'workers': {
                'IRONCLAD': '.', 'THE_SILENT': 'characters/silent',
                'DEFECT': 'characters/defect', 'WATCHER': 'characters/watcher'}}))
            roots = fleet.worker_roots(root)
            self.assertEqual(len(set(roots.values())), 4)
            (root / 'fleet.json').write_text(json.dumps({'workers': {'WATCHER': '../outside'}}))
            with self.assertRaises(ValueError):
                fleet.worker_roots(root)

    def test_stance_orbs_and_magic_change_observation_without_seed_leakage(self):
        game = types.SimpleNamespace(stance='Neutral', player=types.SimpleNamespace(orbs=[], powers=[]),
                                     max_orbs=3, deck=[], hand=[], seed=1, draw_pile=[])
        first = role_support.extras(game)
        game.seed = 999
        game.draw_pile = ['hidden', 'shuffled']
        np.testing.assert_array_equal(first, role_support.extras(game))
        game.stance = 'Wrath'
        second = role_support.extras(game)
        self.assertFalse(np.array_equal(first, second))
        game.player.orbs = [types.SimpleNamespace(orb_id='Frost', passive_amount=2, evoke_amount=5)]
        third = role_support.extras(game)
        self.assertFalse(np.array_equal(second, third))
        game.hand = [types.SimpleNamespace(magic_number=3)]
        self.assertFalse(np.array_equal(third, role_support.extras(game)))

    def test_unknown_cards_have_stable_distinct_identity(self):
        first = role_support.identity_vector('Eruption')
        np.testing.assert_array_equal(first, role_support.identity_vector('Eruption'))
        self.assertFalse(np.array_equal(first, role_support.identity_vector('Zap')))

    def test_parser_encoder_and_checkpoint_guard_for_each_character(self):
        # Each worker has its own module globals, exactly as these child processes.
        code = r'''
from pathlib import Path
import sys, tempfile, os
root = Path.cwd()
sys.path[:0] = [str(root/'external/AscensionAI/scripts'), str(root/'external/AscensionAI/external/spirecomm')]
from spirerl.role_support import configure, ROLE_SIZE
character = sys.argv[1]
expected = 717 if character == 'IRONCLAD' else ROLE_SIZE
assert configure(character) == expected
from spirecomm.spire.character import PlayerClass
assert PlayerClass[character].name == character
from spirecomm.spire.card import Card
from spirecomm.spire.game import Game
import obs_encoder, numpy as np
card = {'id':'Eruption','name':'Eruption','type':'ATTACK','rarity':'BASIC','upgrades':0,
        'has_target':True,'cost':2,'uuid':'card-1','damage':9,'block':0,'magic_number':2,'is_playable':True}
raw = {'class':character,'current_hp':70,'max_hp':70,'floor':1,'act':1,'gold':99,
       'seed':123,'ascension_level':0,'relics':[],'deck':[card],'map':[], 'potions':[],
       'screen_type':'NONE','screen_state':{},'room_phase':'COMBAT','room_type':'MonsterRoom',
       'stance':'Wrath','max_orbs':3,
       'combat_state':{'player':{'max_hp':70,'current_hp':70,'block':0,'energy':3,'powers':[],
                       'orbs':[{'id':'Lightning','name':'Lightning','evoke_amount':8,'passive_amount':3}]},
                       'monsters':[],'hand':[card],'draw_pile':[],'discard_pile':[],'exhaust_pile':[]}}
game=Game.from_json(raw,['play','end','state'])
obs=obs_encoder.encode_game_state(game)
assert obs.shape == (expected,) and np.isfinite(obs).all()
assert obs_encoder.encode_game_state(None).shape == (expected,)
if character != 'IRONCLAD':
    assert game.stance == 'Wrath' and game.hand[0].damage == 9
    assert np.isclose(obs[717+151], .1)
from ppo_model import PPOTrainer
import torch
torch.set_num_threads(1)
os.environ['SPIRE_CHARACTER']=character
trainer=PPOTrainer(expected,134,net_arch=(256,256))
with tempfile.TemporaryDirectory() as tmp:
    file=str(Path(tmp)/'policy.pt')
    trainer.save(file)
    trainer.load(file)
    os.environ['SPIRE_CHARACTER']='WATCHER' if character != 'WATCHER' else 'DEFECT'
    try: trainer.load(file)
    except ValueError: pass
    else: raise AssertionError('Cross-character checkpoint was accepted')
print(character, 'PASS', expected)
'''
        for character in role_support.CHARACTERS:
            with self.subTest(character=character):
                result = subprocess.run([sys.executable, '-X', 'utf8', '-c', code, character],
                                        cwd=ROOT, capture_output=True, text=True, timeout=45)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
