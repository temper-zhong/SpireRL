"""Persistent, single-instance supervision of finite resumable PPO batches.

Only this project's processes and generated continuous_* logs are managed.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {} if default is None else default


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


class ProjectLock:
    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    def __enter__(self):
        import msvcrt
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('a+b')
        if self.path.stat().st_size == 0:
            self.handle.write(b'0')
            self.handle.flush()
        self.handle.seek(0)
        try:
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.handle.close()
            self.handle = None
            raise RuntimeError('Another supervisor already owns this project')
        return self

    def __exit__(self, *unused):
        import msvcrt
        if self.handle:
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            self.handle.close()


def matches_worker(command, script, root):
    root = Path(root).resolve()
    arguments = [os.path.normcase(os.path.normpath(arg)) for arg in command]
    if '--worker-root' not in arguments:
        return os.path.normcase(str(root / script)) in arguments
    index = arguments.index('--worker-root')
    return (index > 0 and arguments[index - 1] == os.path.normcase(str(ROOT / script))
            and index + 1 < len(arguments) and arguments[index + 1] == os.path.normcase(str(root)))


def supervisor_status(root=ROOT):
    import psutil
    root = Path(root)
    state = read_json(root / 'artifacts' / 'continuous_state.json')
    alive = False
    try:
        process = psutil.Process(int(state.get('pid', -1)))
        alive = (matches_worker(process.cmdline(), 'supervisor.py', root)
                 and abs(process.create_time() - state['process_created_at']) < 1)
    except (psutil.Error, ValueError, KeyError, TypeError):
        pass
    return {**state, 'alive': alive,
            'heartbeat_age_seconds': round(time.time() - state.get('heartbeat_at', time.time()))}


def request_stop(root=ROOT):
    atomic_json(Path(root) / 'artifacts' / 'continuous.stop', {'requested_at': time.time()})


def start_background(batch_games=10, root=ROOT):
    root = Path(root)
    previous = supervisor_status(root)
    if previous['alive']:
        return {**previous, 'already_running': True}
    stop_file = root / 'artifacts' / 'continuous.stop'
    if stop_file.exists():
        stop_file.unlink()
    (root / 'logs').mkdir(exist_ok=True)
    from spire import python_executable
    python = python_executable(root)
    with (root / 'logs' / 'supervisor_bootstrap.log').open('a', encoding='utf-8') as log:
        process = subprocess.Popen([str(python), str(ROOT / 'supervisor.py'), '--worker-root', str(root.resolve()),
                                    '--batch-games', str(batch_games)], cwd=root,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
    for _ in range(100):
        current = supervisor_status(root)
        if current['alive']:
            return current
        if process.poll() is not None:
            raise RuntimeError('Supervisor exited during startup; inspect logs/supervisor_bootstrap.log')
        time.sleep(0.1)
    raise RuntimeError('Supervisor did not publish a startup state within 10 seconds')


def restart_reason(health, run_id, now, started_at, last_progress_at,
                   startup_grace=120, heartbeat_timeout=120, stall_timeout=180):
    if now - started_at < startup_grace:
        return None
    if health.get('run_id') != run_id:
        return 'No heartbeat from the expected agent'
    if now - health.get('updated_at', 0) > heartbeat_timeout:
        return 'Agent heartbeat stopped'
    if now - last_progress_at > stall_timeout:
        return 'Game state stopped changing'
    return None


def checkpoint_info(path, expected_obs=717, expected_character=None):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    assert tuple(checkpoint.get('net_arch', ())) == (256, 256), 'Unexpected network architecture'
    assert checkpoint['shared']['0.weight'].shape[1] == expected_obs, 'Unexpected observation size'
    assert checkpoint['policy_head']['weight'].shape[0] == 134, 'Unexpected action size'
    if expected_character:
        assert checkpoint.get('character', 'IRONCLAD') == expected_character, 'Unexpected checkpoint character'
    for group in ('shared', 'policy_head', 'value_head'):
        assert all(torch.isfinite(value).all() for value in checkpoint[group].values()), 'Non-finite weights'
    return {'total_updates': int(checkpoint.get('total_updates', 0)), 'bytes': Path(path).stat().st_size}


def prune_files(paths, keep, root):
    root = Path(root).resolve()
    ordered = sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for path in ordered[keep:]:
        path.resolve().relative_to(root)
        if path.is_file():
            path.unlink()


class Supervisor:
    def __init__(self, batch_games=10, root=ROOT):
        import psutil
        self.root = Path(root)
        self.batch_games = batch_games
        self.stop_file = self.root / 'artifacts' / 'continuous.stop'
        self.state_path = self.root / 'artifacts' / 'continuous_state.json'
        self.state = {'enabled': True, 'pid': os.getpid(),
                      'process_created_at': psutil.Process().create_time(),
                      'started_at': time.time(), 'phase': 'starting', 'batch_games': batch_games,
                      'batch_count': 0, 'restart_count': 0, 'checkpoint': str(self.root / 'checkpoints/policy.pt')}
        self.last_checkpoint_stamp = None
        self.initial_updates = None
        config = read_json(self.root / 'project.json')
        self.expected_obs = config.get('observation_size', 717)
        self.bootstrap_games = config.get('bootstrap_games', 2)
        self.state['character'] = config.get('initial_experiment', {}).get('character', 'IRONCLAD')
        (self.root / 'logs').mkdir(exist_ok=True)
        self.logger = logging.getLogger('spire_supervisor')
        self.logger.setLevel(logging.INFO)
        handler = RotatingFileHandler(self.root / 'logs' / 'continuous.log',
                                      maxBytes=4 * 1024 * 1024, backupCount=3, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        self.logger.addHandler(handler)

    def publish(self, phase=None, **values):
        if phase:
            self.state['phase'] = phase
        self.state.update(values, heartbeat_at=time.time())
        atomic_json(self.state_path, self.state)

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop_file.exists():
                return False
            time.sleep(min(1, max(0, end - time.monotonic())))
        return not self.stop_file.exists()

    def inspect_checkpoint(self, recover=False):
        checkpoint = self.root / 'checkpoints' / 'policy.pt'
        backups_exist = any((self.root / 'checkpoints/continuous').glob('update_*.pt')) or any(
            (self.root / 'checkpoints' / name).exists()
            for name in ('policy_bc.pt', 'policy_initial_before_continuous.pt'))
        if not checkpoint.exists() and not self.last_checkpoint_stamp and not backups_exist:
            self.state.update(total_updates=0, updates_this_session=0, learning_phase='demonstrations')
            return {'total_updates': 0, 'bytes': 0}
        try:
            info = checkpoint_info(checkpoint, self.expected_obs, self.state['character'])
        except Exception:
            if not recover:
                raise
            directory = self.root / 'checkpoints' / 'continuous'
            candidates = sorted(directory.glob('update_*.pt'), reverse=True)
            candidates += [self.root / 'checkpoints' / 'policy_initial_before_continuous.pt',
                           self.root / 'checkpoints' / 'policy_bc.pt']
            for candidate in candidates:
                try:
                    info = checkpoint_info(candidate, self.expected_obs, self.state['character'])
                except Exception:
                    continue
                temporary = checkpoint.with_suffix('.recovery.tmp')
                shutil.copy2(candidate, temporary)
                temporary.replace(checkpoint)
                self.logger.warning('Recovered checkpoint from %s', candidate)
                self.state['recovered_from'] = str(candidate)
                break
            else:
                raise RuntimeError('No readable checkpoint is available for resuming')
        if self.initial_updates is None:
            self.initial_updates = info['total_updates']
            original = self.root / 'checkpoints' / 'policy_initial_before_continuous.pt'
            if not original.exists():
                shutil.copy2(checkpoint, original)
        self.state.update(total_updates=info['total_updates'],
                          updates_this_session=max(0, info['total_updates'] - self.initial_updates), learning_phase='ppo')
        stamp = checkpoint.stat().st_mtime_ns
        if stamp != self.last_checkpoint_stamp:
            directory = self.root / 'checkpoints' / 'continuous'
            directory.mkdir(exist_ok=True)
            snapshot = directory / f"update_{info['total_updates']:012d}.pt"
            temporary = snapshot.with_suffix('.tmp')
            shutil.copy2(checkpoint, temporary)
            temporary.replace(snapshot)
            prune_files(list(directory.glob('update_*.pt')), 20, self.root)
            self.last_checkpoint_stamp = stamp
            self.logger.info('Checkpoint saved: updates=%s', info['total_updates'])
        return info

    def housekeeping(self):
        # Only rotate fixed upstream logs BETWEEN batches, when the agent is closed.
        archive = self.root / 'logs' / 'continuous_archive'
        archive.mkdir(exist_ok=True)
        upstream = self.root / 'external' / 'AscensionAI' / 'logs'
        for name in ('train_bc_ppo_debug.log', 'env_debug.log', 'screen_debug.log', 'bug_debug.log'):
            path = upstream / name
            if path.exists() and path.stat().st_size > 16 * 1024 * 1024:
                path.resolve().relative_to(self.root.resolve())
                path.replace(archive / f'{time.time_ns()}_{name}')
        prune_files(list(archive.glob('*.log')), 8, self.root)
        prune_files(list((self.root / 'logs').glob('continuous_*_game.log')), 10, self.root)
        # Never remove the original pilot recordings or arbitrary directory contents.
        recordings = sorted((self.root / 'data').glob('continuous_*'),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        for directory in recordings[10:]:
            directory.resolve().relative_to((self.root / 'data').resolve())
            for path in directory.glob('protocol*.jsonl'):
                if path.is_file():
                    path.unlink()
            if not any(directory.iterdir()):
                directory.rmdir()

    def run(self):
        import spire
        with ProjectLock(self.root / 'artifacts' / 'continuous.lock'):
            self.publish()
            self.logger.info('Continuous training started; batches=%s', self.batch_games)
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            failures = 0
            try:
                while not self.stop_file.exists():
                    try:
                        if shutil.disk_usage(self.root).free < 2 * 1024**3:
                            self.publish('waiting_for_disk', last_error='Less than 2 GB free on the project drive')
                            self.wait(60)
                            continue
                        self.inspect_checkpoint(recover=True)
                        active = read_json(self.root / 'artifacts' / 'active_run.json')
                        games = spire.owned_processes(self.root)
                        if games and active.get('mode') != 'train':
                            self.publish('waiting_for_other_mode')
                            self.wait(10)
                            continue
                        if not games:
                            self.housekeeping()
                            self.publish('launching')
                            if self.stop_file.exists():
                                break
                            active = spire.launch(argparse.Namespace(
                                mode='train', resume=(self.root / 'checkpoints/policy.pt').exists(),
                                bc_games=self.bootstrap_games, ppo_games=self.batch_games,
                                games=2, managed=True, run_prefix='continuous'), root=self.root)
                            self.state['batch_count'] += 1
                        run_id = active['run_id']
                        started = time.time()
                        last_signature = None
                        last_progress = started
                        last_update = self.state.get('total_updates', 0)
                        last_episode_end = started
                        self.publish('training', run_id=run_id, last_error=None)
                        reason = 'Game process exited'
                        while not self.stop_file.exists() and spire.owned_processes(self.root):
                            health = read_json(self.root / 'artifacts' / 'health.json')
                            if health.get('run_id') == run_id:
                                signature = health.get('state_digest') or (
                                    health.get('floor'), health.get('hp'), health.get('screen'), health.get('last_command'))
                                if signature != last_signature:
                                    last_signature, last_progress = signature, time.time()
                                if health.get('process_completed'):
                                    reason = 'Batch completed'
                                    break
                            checkpoint = self.root / 'checkpoints' / 'policy.pt'
                            if checkpoint.exists() and checkpoint.stat().st_mtime_ns != self.last_checkpoint_stamp:
                                info = self.inspect_checkpoint()
                                if info['total_updates'] != last_update:
                                    last_update, last_episode_end = info['total_updates'], time.time()
                                    failures = 0
                            issue = restart_reason(health, run_id, time.time(), started, last_progress)
                            if issue:
                                reason = issue
                                break
                            if time.time() - last_episode_end > 45 * 60:
                                reason = 'No completed episode for 45 minutes'
                                break
                            self.publish('training', floor=health.get('floor'), hp=health.get('hp'),
                                         messages_received=health.get('messages_received'))
                            self.wait(5)
                        spire.stop(request_supervisor=False, root=self.root)
                        self.inspect_checkpoint(recover=True)
                        self.logger.info('Batch ended: %s', reason)
                        self.state['restart_count'] += 1
                        failures = 0 if reason == 'Batch completed' else failures + 1
                        self.publish('restarting', last_restart_reason=reason)
                        self.wait(min(300, 5 * 2**min(failures, 6)))
                    except Exception as error:
                        self.logger.exception('Training supervision iteration failed')
                        spire.stop(request_supervisor=False, root=self.root)
                        failures += 1
                        self.publish('retrying', last_error=str(error))
                        self.wait(min(300, 5 * 2**min(failures, 6)))
            finally:
                spire.stop(request_supervisor=False, root=self.root)
                self.publish('stopped', enabled=False, stopped_at=time.time())
                self.logger.info('Continuous training stopped')
                if os.name == 'nt':
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    from fleet import worker_directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-root', type=worker_directory, default=ROOT)
    parser.add_argument('--batch-games', type=int, default=10)
    args = parser.parse_args()
    if args.batch_games < 1:
        parser.error('batch-games must be positive')
    Supervisor(args.batch_games, root=args.worker_root).run()
