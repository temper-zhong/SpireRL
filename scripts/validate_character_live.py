"""Validate visible-state encoding and masks from one character's live recording."""
import argparse
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
args = parser.parse_args()
root = args.root.resolve()
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root / 'external/AscensionAI/scripts'),
                str(root / 'external/AscensionAI/external/spirecomm')]
config = json.loads((root / 'project.json').read_text(encoding='utf-8'))
character = config['initial_experiment']['character']
from spirerl.role_support import configure
configure(character)
from spirecomm.spire.game import Game
from obs_encoder import encode_game_state
from sts_gym_env import compute_action_mask
import numpy as np

state = json.loads((root / 'artifacts/continuous_state.json').read_text(encoding='utf-8'))
protocol = root / 'data' / state['run_id'] / 'protocol.jsonl'
validated = 0
stances = set()
orbs = set()
for line in protocol.read_text(encoding='utf-8').splitlines():
    try:
        event = json.loads(line)
        if event['direction'] != 'from_game':
            continue
        message = json.loads(event['line'])
    except (ValueError, KeyError):
        continue
    if not isinstance(message, dict) or not message.get('in_game') or not message.get('game_state'):
        continue
    raw = message['game_state']
    assert raw['class'] == character, 'Different character appeared in this worker recording'
    game = Game.from_json(raw, message.get('available_commands', []))
    obs = encode_game_state(game)
    assert obs.shape == (config.get('observation_size', 717),)
    assert np.isfinite(obs).all()
    mask = compute_action_mask(game)
    assert mask.shape == (134,) and mask.any()
    if character != 'IRONCLAD':
        assert 'stance' in raw and 'max_orbs' in raw
        for card in raw.get('combat_state', {}).get('hand', []):
            assert all(key in card for key in ('damage', 'block', 'magic_number'))
    stances.add(raw.get('stance', 'legacy'))
    for orb in raw.get('combat_state', {}).get('player', {}).get('orbs', []):
        orbs.add(orb.get('id'))
    validated += 1
assert validated >= 5, 'Not enough actual game states to validate'
checkpoint = root / 'checkpoints/policy.pt'
info = None
if checkpoint.exists():
    from supervisor import checkpoint_info
    info = checkpoint_info(checkpoint, config.get('observation_size', 717), character)
print(json.dumps({'character': character, 'validated_real_states': validated,
                  'observation_size': config.get('observation_size', 717),
                  'stances_seen': sorted(stances), 'orbs_seen': sorted(orbs, key=str),
                  'checkpoint': info, 'passed': True}, ensure_ascii=False))
