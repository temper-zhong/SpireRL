"""CommunicationMod child process: seed control, protocol recording, BC/PPO.

stdout is exclusively the game protocol. Health/debug information goes to files.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'external' / 'AscensionAI'


class Recorder:
    def __init__(self, run_id, mode, max_bytes=8 * 1024 * 1024, backups=2):
        self.directory = ROOT / 'data' / run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'protocol.jsonl'
        self.events = self.path.open('a', encoding='utf-8', buffering=1)
        self.max_bytes, self.backups = max_bytes, backups
        self.bytes_written = self.path.stat().st_size
        self.lock = threading.RLock()
        self.health = {'run_id': run_id, 'mode': mode, 'messages_received': 0,
                       'commands_sent': 0, 'started_at': time.time()}
        self.last_flush = 0.0

    def record(self, direction, line):
        with self.lock:
            self._record(direction, line)

    def _record(self, direction, line):
        event = json.dumps({'time': time.time(), 'direction': direction, 'line': line}, ensure_ascii=False) + '\n'
        try:
            if self.bytes_written >= self.max_bytes:
                self.events.close()
                for index in range(self.backups, 0, -1):
                    source = self.path if index == 1 else self.directory / f'protocol.{index - 1}.jsonl'
                    if source.exists():
                        source.replace(self.directory / f'protocol.{index}.jsonl')
                self.events = self.path.open('a', encoding='utf-8', buffering=1)
                self.bytes_written = 0
            if self.events.closed:
                self.events = self.path.open('a', encoding='utf-8', buffering=1)
            self.events.write(event)
            self.bytes_written += len(event.encode('utf-8'))
        except OSError:
            self.health['recording_errors'] = self.health.get('recording_errors', 0) + 1
        if direction == 'from_game':
            self.health['messages_received'] += 1
            try:
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise ValueError('Non-object protocol message')
                game = message.get('game_state', {})
                if not isinstance(game, dict):
                    game = {}
                self.health.update({'in_game': message.get('in_game'), 'error': message.get('error'),
                                    'character': game.get('class'), 'stance': game.get('stance'),
                                    'floor': game.get('floor'), 'act': game.get('act'),
                                    'hp': game.get('current_hp'), 'screen': game.get('screen_type'),
                                    'available_commands': message.get('available_commands')})
                meaningful = {'game_state': game, 'in_game': message.get('in_game'),
                              'commands': message.get('available_commands')}
                self.health['state_digest'] = hashlib.sha256(
                    json.dumps(meaningful, sort_keys=True).encode('utf-8')).hexdigest()
            except (ValueError, TypeError):
                pass
        elif direction == 'to_game':
            self.health['commands_sent'] += 1
            self.health['last_command'] = line
        if time.time() - self.last_flush >= 0.5:
            self.health['updated_at'] = time.time()
            try:
                from supervisor import atomic_json
                atomic_json(ROOT / 'artifacts' / 'health.json', self.health)
                self.last_flush = time.time()
            except OSError:
                self.health['recording_errors'] = self.health.get('recording_errors', 0) + 1


class RecordedStream:
    def __init__(self, stream, recorder, direction):
        self.stream, self.recorder, self.direction = stream, recorder, direction
        self.parts = []

    def _record(self, text):
        for piece in text.splitlines(keepends=True):
            self.parts.append(piece)
            if piece.endswith('\n'):
                try:
                    self.recorder.record(self.direction, ''.join(self.parts).rstrip('\r\n'))
                except Exception:
                    # Telemetry must never drop a command or an incoming game state.
                    pass
                self.parts.clear()

    def read(self, size=-1):
        value = self.stream.read(size)
        self._record(value)
        return value

    def readline(self, *args):
        value = self.stream.readline(*args)
        self._record(value)
        return value

    def write(self, text):
        self._record(text)
        return self.stream.write(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'baseline', 'evaluate'], required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--bc-games', type=int, default=2)
    parser.add_argument('--ppo-games', type=int, default=2)
    parser.add_argument('--games', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.bc_games, args.ppo_games, args.games) < 1:
        raise ValueError('Game counts must be positive; zero is unlimited in the upstream trainer')
    recorder = Recorder(args.run_id, args.mode)
    sys.stdin = RecordedStream(sys.stdin, recorder, 'from_game')
    sys.stdout = RecordedStream(sys.stdout, recorder, 'to_game')
    sys.path[:0] = [str(UPSTREAM / 'scripts'), str(UPSTREAM),
                    str(UPSTREAM / 'external' / 'spirecomm')]
    os.chdir(UPSTREAM)
    random.seed(20261209)
    import numpy as np
    np.random.seed(20261209)
    import torch
    torch.manual_seed(20261209)
    torch.set_num_threads(1)
    config = json.loads((ROOT / 'project.json').read_text(encoding='utf-8'))
    character = config['initial_experiment']['character']
    os.environ['SPIRE_CHARACTER'] = character
    from role_support import configure
    configure(character)
    import spirecomm.communication.action as actions
    from spirecomm.spire.character import PlayerClass
    original_start = actions.StartGameAction
    class CharacterStart(original_start):
        def __init__(self, *positional, **keywords):
            if positional:
                positional = (PlayerClass[character], *positional[1:])
                keywords.pop('player_class', None)
            else:
                keywords['player_class'] = PlayerClass[character]
            super().__init__(*positional, **keywords)
    actions.StartGameAction = CharacterStart

    seed_scope = nullcontext()
    if args.mode == 'train':
        # Seed the actual START commands, not the observation. Evaluation uses a
        # disjoint fixed seed file. The seed is never an encoder feature.
        sys.path.append(str(ROOT.parents[1]))
        from seed_history import SeedHistory

        seed_scope = SeedHistory(ROOT / 'data/seed_history/live', args.run_id)
        original_start = actions.StartGameAction
        seed_start = config['initial_experiment']['training_seed_start']
        cursor_path = ROOT / 'artifacts' / 'training_seed_cursor.json'
        seed_lock = threading.Lock()
        class SeededStart(original_start):
            def execute(self, coordinator):
                from supervisor import atomic_json
                with seed_lock:
                    if self.seed is None:
                        index = json.loads(cursor_path.read_text()).get('next_index', 0) if cursor_path.exists() else 0
                        self.seed = str(seed_start + index)
                        atomic_json(cursor_path, {'next_index': index + 1})
                    seed_scope.append([str(self.seed)])
                    super().execute(coordinator)
        actions.StartGameAction = SeededStart
        script = UPSTREAM / 'scripts' / 'train_bc_ppo.py'
        sys.argv = [str(script), '--bc-games', str(args.bc_games), '--ppo-games', str(args.ppo_games),
                    '--bc-epochs', '10', '--games-per-update', '1', '--save-every', '1',
                    '--save', str(ROOT / 'checkpoints' / 'policy.pt'),
                    '--demo-save', str(ROOT / 'data' / 'bc_demonstrations.npz'),
                    '--bc-checkpoint', str(ROOT / 'checkpoints' / 'bc_progress.npz')]
        if args.resume:
            sys.argv += ['--resume', str(ROOT / 'checkpoints' / 'policy.pt')]
    else:
        sys.path.append(str(ROOT.parents[1]))
        from game_seeds import configure_evaluation
        from spirecomm.spire.game import Game
        configure_evaluation(actions, Game, recorder.directory / 'evaluation_seeds.json')
        script = UPSTREAM / 'scripts' / 'eval_model.py'
        sys.argv = [str(script), '--games', str(args.games), '--seed-file', str(ROOT / 'seeds' / 'eval_100.txt'),
                    '--run-tag', args.run_id, '--net-arch', '256,256', '--activation', 'tanh',
                    '--log-file', str(ROOT / 'logs' / f'{args.run_id}.log')]
        sys.argv += (['--policy', 'heuristic'] if args.mode == 'baseline' else
                     ['--model', str(ROOT / 'checkpoints' / 'policy.pt')])
    with seed_scope:
        runpy.run_path(str(script), run_name='__main__')
    recorder.health['process_completed'] = True
    recorder.last_flush = 0
    recorder.record('to_log', 'agent process finished')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        (ROOT / 'logs').mkdir(exist_ok=True)
        with (ROOT / 'logs' / 'agent_failure.log').open('a', encoding='utf-8') as handle:
            handle.write(traceback.format_exc() + '\n')
        raise
