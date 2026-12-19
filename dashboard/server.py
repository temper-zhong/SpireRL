"""Local dashboard for training reports and per-branch training control. Uses the Python standard library."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import urlopen
import webbrowser

if sys.platform == 'win32':
    import msvcrt

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parent
sys.path.insert(0, str(ROOT))
from seed_history import read_records

V6_BASE = Path('reports/spirenet_sts1_20261218/WATCHER/ema.pt')
V6_HOLDOUT = Path('reports/watcher_order_holdout_20261218')
V6_RUNS = Path('reports/search_training_v6')


@lru_cache(maxsize=32)
def checkpoint_digest(path, mtime_ns, size):
    """Only hash a checkpoint again when the file changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_matches(path, expected):
    try:
        stat = path.stat()
        return checkpoint_digest(path, stat.st_mtime_ns, stat.st_size) == expected
    except OSError:
        return False


ROLES = {'IRONCLAD': '铁甲战士', 'THE_SILENT': '静默猎手', 'DEFECT': '故障机器人', 'WATCHER': '观者'}
DIAGNOSTICS = ('approx_kl', 'clip_fraction', 'vf_loss', 'pg_loss', 'normalized_entropy',
               'entropy', 'explained_variance', 'early_stop', 'lr', 'total_reward', 'final_floor',
               'steps_per_second', 'mean_floor_100', 'act2_rate_100', 'win_rate_100', 'invalid_action_count',
               'mean_advantage', 'std_advantage', 'reward_mean', 'reward_std')
REWARD_COLUMNS = 'reward_mode reward_terminal reward_floor reward_combat reward_elite reward_boss reward_damage'.split()


def numeric(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def is_lock_held(path: Path) -> bool:
    if sys.platform != 'win32' or not path.is_file():
        return False
    try:
        with path.open('r+b') as handle:
            if path.stat().st_size == 0:
                return False
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return False
    except OSError:
        return False


def read_last_error(log_path: Path, code: int) -> str:
    try:
        lines = [line.strip() for line in log_path.read_text(encoding='utf-8', errors='replace').splitlines() if line.strip()]
        if lines:
            return f'训练进程异常退出 (exit {code})：{lines[-1]}'
    except OSError:
        pass
    return f'训练进程异常退出 (exit {code})'


class TrainingManager:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.processes = {}
        self.errors = {}
        self.search_process = None
        self.v4_process = None
        self.v5_process = None
        self.v6_process = None
        self.v6_output = None

    def v6_active(self):
        if self.v6_process is not None and self.v6_process.poll() is None:
            return self.v6_output
        # A dashboard restart must not lose a job that still owns the lock.
        return next((p.parent for p in (self.root / V6_RUNS).glob('*/run.lock') if is_lock_held(p)), None)

    def control_v6(self, action):
        if action not in ('start', 'stop'):
            raise ValueError('未知 V6 训练操作')
        with self.lock:
            active = self.v6_active()
            if action == 'stop':
                if active is not None:
                    if not active.is_dir():
                        raise RuntimeError('V6 正在启动，请稍后再停止')
                    (active / 'stop').touch()
                return {'ok': True}
            if active is not None:
                raise RuntimeError('V6 已有训练任务')
            if (any(p is not None and p.poll() is None for p in (self.v4_process, self.v5_process))
                    or is_lock_held(self.root / 'artifacts/rotation.lock')
                    or is_lock_held(self.root / 'artifacts/v4_gpu.lock')):
                raise RuntimeError('已有训练任务占用 GPU，请等待释放')
            python = self.root / '.venv-cuda/Scripts/python.exe'
            if not python.is_file() or not (self.root / V6_BASE).is_file():
                raise RuntimeError('缺少 CUDA Python 环境或观者基础权重')
            root = self.root / V6_RUNS
            root.mkdir(parents=True, exist_ok=True)
            output = root / time.strftime('%Y%m%d-%H%M%S')
            # Draw a new training block below the fixed evaluation seeds.
            seed = 5_310_000_000 + (time.time_ns() % 150_000) * 512
            command = [str(python), '-B', '-X', 'utf8', '-u', 'scripts/train_watcher_order.py',
                       '--output', str(output), '--parent', str(self.root / V6_BASE),
                       '--train-seed', str(seed), '--games', '512', '--epochs', '24',
                       '--eval-seed', '5400000000', '--eval-games', '512']
            with output.with_suffix('.log').open('x', encoding='utf-8') as log:
                self.v6_process = subprocess.Popen(
                    command, cwd=self.root, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self.v6_output = output
            return {'ok': True}

    def control_v4(self, action):
        return self._control_rotation('v4', action)

    def control_v5(self, action):
        return self._control_rotation('v5', action)

    def _control_rotation(self, version, action):
        label = version.upper()
        if action not in ('start', 'stop'):
            raise ValueError(f'未知 {label} 训练操作')
        directory = self.root / 'reports' / ('search_training_' + version)
        other = 'v4' if version == 'v5' else 'v5'
        with self.lock:
            directory.mkdir(parents=True, exist_ok=True)
            stop = directory / 'stop'
            process = getattr(self, version + '_process')
            running = ((process is not None and process.poll() is None) or is_lock_held(directory / 'coordinator.lock'))
            if action == 'stop':
                stop.touch()
            elif stop.exists() and (running or any(is_lock_held(directory / r / 'worker.lock')
                                                   for r in ('WATCHER', 'DEFECT'))):
                raise RuntimeError(f'{label} 正在保存检查点，请等待暂停完成')
            elif not running:
                peer = getattr(self, other + '_process')
                if (self.v6_active() is not None or (peer is not None and peer.poll() is None)
                        or is_lock_held(self.root / 'artifacts/rotation.lock')
                        or is_lock_held(self.root / 'reports' / ('search_training_' + other) / 'coordinator.lock')):
                    raise RuntimeError('已有轮训任务，请先暂停并等待保存完成')
                python = self.root / '.venv-cuda' / 'Scripts' / 'python.exe'
                if not python.is_file():
                    raise RuntimeError(f'没有找到 {label} 的 CUDA Python 环境')
                stop.unlink(missing_ok=True)
                env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
                with (directory / 'coordinator.log').open('a', encoding='utf-8') as log:
                    process = subprocess.Popen(
                        [str(python), '-B', '-X', 'utf8', '-u', str(self.root / f'scripts/train_{version}.py')],
                        cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    setattr(self, version + '_process', process)
            return {'ok': True}

    def control_search(self, action):
        if action not in ('start', 'stop'):
            raise ValueError('未知训练操作')
        directory = self.root / 'reports' / 'search_training_v2'
        if not (directory / 'manifest.json').is_file():
            raise ValueError('尚未创建新模型训练实验')
        with self.lock:
            stop = directory / 'stop'
            running = (self.search_process is not None and self.search_process.poll() is None
                       or is_lock_held(directory / 'coordinator.lock'))
            if action == 'stop':
                stop.touch()
            elif running and stop.exists():
                raise RuntimeError('正在保存各路模型，请等待暂停完成再继续')
            elif not running:
                stop.unlink(missing_ok=True)
                with (directory / 'coordinator.log').open('a', encoding='utf-8') as log:
                    self.search_process = subprocess.Popen(
                        [sys.executable, '-B', '-X', 'utf8', '-u', str(self.root / 'scripts/headless_search_fleet.py')],
                        cwd=self.root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            return {'ok': True}

    @staticmethod
    def is_controllable(manifest: dict, name: str) -> bool:
        spec = manifest.get('arms', {}).get(name)
        return bool('milestone_games' in manifest and isinstance(spec, dict) and 'snapshot' in spec)

    def _reap_locked(self, key):
        entry = self.processes.get(key)
        if not entry:
            return None
        code = entry['process'].poll()
        if code is None:
            return entry
        self.processes.pop(key, None)
        if code != 0 and not entry['stop_requested']:
            self.errors[key] = read_last_error(entry['log_path'], code)
        return None

    def arm_status(self, directory: Path, name: str, manifest: dict | None = None) -> dict:
        key = (directory.resolve(), name)
        controllable = self.is_controllable(manifest, name) if manifest else False
        stop_file = (directory / name / 'stop').exists()
        with self.lock:
            entry = self._reap_locked(key)
            if entry is not None:
                return {
                    'controllable': controllable, 'running': True,
                    'stopping': entry['stop_requested'] or stop_file,
                    'started_at': entry['started_at'], 'launch_error': None,
                }
            if is_lock_held(directory / name / 'worker.lock'):
                return {
                    'controllable': controllable, 'running': True,
                    'stopping': stop_file, 'started_at': None, 'launch_error': None,
                }
            return {
                'controllable': controllable, 'running': False, 'stopping': False,
                'started_at': None, 'launch_error': self.errors.get(key),
            }

    def _spawn_worker(self, directory: Path, arm_name: str, log_path: Path):
        script = self.root / 'scripts' / 'headless_continuous_fleet.py'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        with log_path.open('a', encoding='utf-8') as log:
            return subprocess.Popen(
                [sys.executable, '-X', 'utf8', '-u', str(script),
                 '--directory', str(directory), '--worker', arm_name, '--continuous'],
                cwd=self.root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=flags,
            )

    def control(self, reports: Reports, group_kind: str, arm_name: str, action: str) -> dict:
        if action not in ('start', 'stop'):
            raise ValueError('无效的操作类型')
        if group_kind not in ('main', 'lr'):
            raise ValueError('无效的实验组类型')
        directory = reports.group_directory(group_kind)
        if not directory:
            raise ValueError('尚未找到对应的训练实验目录')
        manifest = reports.read(directory / 'manifest.json')
        if arm_name not in manifest.get('arms', {}):
            raise ValueError(f'未找到训练分支：{arm_name}')
        if not self.is_controllable(manifest, arm_name):
            raise ValueError('该实验分支当前配置不支持从看板启动续训')

        key = (directory.resolve(), arm_name)
        arm_dir = directory / arm_name
        stop_path = arm_dir / 'stop'

        if action == 'start':
            if (directory / 'stop').exists():
                raise RuntimeError('实验目录存在全局 stop 文件，请先移除后再启动单个分支')
            with self.lock:
                entry = self._reap_locked(key)
                if entry is not None:
                    if not entry['stop_requested'] and not stop_path.exists():
                        return {'ok': True, 'status': 'already_running', 'group': group_kind, 'arm': arm_name}
                    raise RuntimeError('该分支正在停止中，请稍候再试')
                if is_lock_held(arm_dir / 'worker.lock'):
                    if not stop_path.exists():
                        return {'ok': True, 'status': 'already_running', 'group': group_kind, 'arm': arm_name}
                    raise RuntimeError('该分支正在停止中，请稍候再试')
                stop_path.unlink(missing_ok=True)
                self.errors.pop(key, None)
                log_path = arm_dir / 'worker.log'
                started_at = time.time()
                proc = self._spawn_worker(directory, arm_name, log_path)
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    code = proc.poll()
                    if code is not None:
                        if code == 0:
                            return {'ok': True, 'status': 'stopped', 'group': group_kind, 'arm': arm_name}
                        message = read_last_error(log_path, code)
                        self.errors[key] = message
                        raise RuntimeError(message)
                    time.sleep(0.05)
                self.processes[key] = {
                    'process': proc, 'started_at': started_at,
                    'stop_requested': False, 'log_path': log_path,
                }
                return {'ok': True, 'status': 'starting', 'group': group_kind, 'arm': arm_name, 'pid': proc.pid}

        with self.lock:
            entry = self._reap_locked(key)
            running = entry is not None or is_lock_held(arm_dir / 'worker.lock')
            if not running:
                return {'ok': True, 'status': 'already_stopped', 'group': group_kind, 'arm': arm_name}
            arm_dir.mkdir(parents=True, exist_ok=True)
            stop_path.write_text(json.dumps({'requested_at': time.time()}), encoding='utf-8')
            if entry is not None:
                entry['stop_requested'] = True
            proc = entry['process'] if entry is not None else None

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                break
            if proc is None and not is_lock_held(arm_dir / 'worker.lock'):
                break
            time.sleep(0.1)

        status = self.arm_status(directory, arm_name, manifest)
        return {
            'ok': True,
            'status': 'stopping' if status['running'] else 'stopped',
            'group': group_kind,
            'arm': arm_name,
        }


class Reports:
    def __init__(self, root, trainer: TrainingManager | None = None):
        self.root = root
        self.trainer = trainer
        self.files = {}
        self.samples = {}
        self.lock = threading.Lock()
        self.journals = {}
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix='milestone-reader')

    def read(self, path, loader=json.load):
        """Keep the last readable version if a writer is replacing a report."""
        key = (path, loader)
        saved = self.files.get(key)
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if not saved or saved[0] != stamp:
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    saved = stamp, loader(stream)
                self.files[key] = saved
        except (OSError, ValueError, csv.Error):
            pass
        return saved[1] if saved else {}

    def latest(self, pattern):
        candidates = sorted((self.root / 'reports').glob(pattern), reverse=True)
        return next((p for p in candidates if self.read(p / 'manifest.json').get('arms')), None)

    def group_directory(self, kind):
        if kind == 'main':
            return self.latest('headless_continuous_*')
        if kind == 'lr':
            lr = self.latest('headless_lr_ab_*')
            if not lr:
                return None
            extensions = [d for d in lr.glob('to_*_games') if self.read(d / 'manifest.json').get('arms')]
            return max(extensions, default=lr, key=lambda d: (d / 'manifest.json').stat().st_mtime_ns)
        return None

    def speed(self, key, row, now):
        stamp, steps, games = (row.get(k) for k in ('heartbeat_at', 'decisions', 'attempted'))
        if row.get('phase') != 'training' or None in (stamp, steps, games) or now - stamp > 120:
            self.samples.pop(key, None)
            return {}
        past = self.samples.setdefault(key, [])
        if past and (stamp < past[-1][0] or steps < past[-1][1] or games < past[-1][2]):
            past.clear()
        if not past or past[-1][0] != stamp:
            past.append((stamp, steps, games))
        while len(past) > 1 and stamp - past[0][0] > 120:
            past.pop(0)
        seconds = stamp - past[0][0]
        if seconds < 4:
            return {}
        return {'steps_s': (steps - past[0][1]) / seconds, 'games_min': (games - past[0][2]) * 60 / seconds}

    def history(self, directory):
        stages = []
        for path in sorted((directory / 'milestones').glob('[0-9][0-9][0-9][0-9][0-9][0-9].json')):
            marker = self.read(path)
            if marker.get('phase') != 'complete':
                continue
            n = marker['milestone']
            base = path.parent
            findings = self.read(base / f'{n:06}_findings_training.json').get('arms', {})
            paired = self.read(base / f'{n:06}_findings_evaluation.json')
            evaluation = self.read(base / f'{n:06}_evaluation' / 'summary.json').get('arm_metrics', {})
            rows = {}
            pending = False
            for name, arm in marker['arms'].items():
                counts = arm['counts']
                results = arm['new_results']
                stats = findings.get(name, {}).get('all')
                if not stats and arm.get('histories'):
                    journals = tuple((entry['episode_history'], entry['attempted']) for entry in arm['histories'])
                    cache_key = (directory, journals)
                    job, started = self.journals.get(cache_key, (None, 0))
                    if job is None or (job.done() and job.exception() and time.monotonic() - started > 60):
                        job = self.reader.submit(episode_metrics, directory, journals)
                        self.journals[cache_key] = (job, time.monotonic())
                    if not job.done():
                        pending = True
                    elif not job.exception():
                        stats = job.result()
                segment = {'games': results['attempted'], 'wins': results['wins'], 'truncated': results['truncated']}
                diff = paired.get(name, {})
                rows[name] = {'attempted': counts['attempted'], 'training': {**segment, **(stats or {})},
                              'eval': diff.get('after') or normal_eval(evaluation.get(name)),
                              'before': diff.get('before'), 'floor_change': diff.get('paired_floor_change')}
            stages.append({'index': n, 'time': marker.get('completed_at'), 'arms': rows, 'pending': pending})
        return stages

    def group(self, directory, kind, now, parent=None):
        manifest = self.read(directory / 'manifest.json')
        summary = self.read(directory / 'summary.json')
        arms = []
        for name, spec in manifest['arms'].items():
            spec = spec if isinstance(spec, dict) else {'character': 'DEFECT', 'learning_rate': spec}
            summary_row = summary.get('arms', {}).get(name) or {}
            progress_row = self.read(directory / name / 'progress.json')
            use_progress = bool(progress_row) and (
                not summary_row
                or (progress_row.get('heartbeat_at') or 0) >= (summary_row.get('heartbeat_at') or 0)
            )
            row = progress_row if use_progress else summary_row
            row = {k: row[k] for k in ('phase', 'attempted', 'completed', 'wins', 'truncated', 'decisions',
                    'end_updates', 'saved_attempted', 'heartbeat_at', 'completed_milestones', 'target_attempted',
                    'checkpoint', 'error', 'fixed_discard_adjustment_limit') if k in row}
            role = spec.get('character', 'DEFECT')
            label = 'LR ' + name[3:] if name.startswith('lr_') else ROLES.get(role, role) + ' ' + spec.get('arm', name)
            phase = row.get('phase', 'starting')
            ctrl = (self.trainer.arm_status(directory, name, manifest) if self.trainer else {
                'controllable': TrainingManager.is_controllable(manifest, name),
                'running': False, 'stopping': False, 'started_at': None, 'launch_error': None,
            })
            if ctrl['stopping']:
                phase = 'stopping'
            elif ctrl['running']:
                if (phase not in ('training', 'retrying', 'evaluating')
                        or (ctrl['started_at'] and (row.get('heartbeat_at') or 0) < ctrl['started_at'])
                        or now - (row.get('heartbeat_at') or 0) > 120):
                    phase = 'launching'
            elif ctrl.get('launch_error'):
                phase = 'failed'
                row['error'] = ctrl['launch_error']
            elif not use_progress and summary.get('phase') == 'stopped' and phase != 'complete':
                phase = 'stopped'
            elif phase in ('training', 'retrying', 'evaluating') and now - (row.get('heartbeat_at') or 0) > 120:
                phase = 'stale'
            row['phase'] = phase
            row.update(id=name, name=label, role=role, group=kind, phase=phase,
                       reward=spec.get('reward', manifest.get('reward')),
                       target=manifest.get('final_attempt_targets', {}).get(name),
                       can_train=ctrl['controllable'],
                       training_active=ctrl['running'] and not ctrl['stopping'],
                       training_stopping=ctrl['stopping'],
                       **self.speed((directory, name), row, now))
            arms.append(row)
        stages = self.history(directory)
        final_eval = {}
        reference = None
        if kind == 'lr':
            source = parent or directory
            early = self.read(source / 'summary.json').get('arms', {})
            panels = sorted(directory.glob('final_evaluation_*/summary.json'),
                            key=lambda p: int(p.parent.name.split('_')[-1]) if p.parent.name.split('_')[-1].isdigit() else 0)
            final = next((v for p in reversed(panels) if (v := self.read(p)).get('phase') == 'complete'), {})
            historical = final.get('historical_1e-4', {})
            if historical:
                last = max(historical, key=int)
                reference = {'lr': 0.0001, 'attempted': int(last),
                             'eval': normal_eval(historical[last].get('evaluation'))}
            for arm in arms:
                name = arm['id']
                result = final.get('arms', {}).get(name, {})
                before = normal_eval(result.get('early_evaluation') or early.get(name, {}).get('evaluation'))
                after = normal_eval(result.get('final_evaluation'))
                final_eval[name] = {'early': before, 'final': after,
                                    'early_attempted': early.get(name, {}).get('attempted'),
                                    'final_attempted': result.get('training', {}).get('attempted'),
                                    'change': result.get('paired_final_minus_early', {}).get('mean_floor')}
        return {'kind': kind, 'source': directory.relative_to(self.root).as_posix(), 'arms': arms, 'reference': reference,
                'stages': stages, 'evals': final_eval, 'audit_error': summary.get('audit_error'),
                'heartbeat': summary.get('heartbeat_at'), 'phase': summary.get('phase')}

    def diagnostics(self, lr):
        families = []
        if lr:
            families.append(('lr', '学习率实验 · 等步数阶段', [(a, 'LR ' + a.removeprefix('lr_'), lr / a / 'training.csv')
                            for a in self.read(lr / 'manifest.json')['arms']]))
        workers = self.read(self.root / 'fleet.json').get('workers', {})
        for key, label, rel in [('live', '四角色实况训练', 'external/AscensionAI/logs/training_stats.csv'),
                                ('daily', '旧编码无头训练', 'logs/headless_training.csv'),
                                ('structured', '结构化观测无头训练', 'logs/headless_structured_training.csv'),
                                ('attentive', '注意力编码无头训练', 'logs/headless_attentive_training.csv')]:
            families.append((key, label, [(r, ROLES.get(r, r), self.root / d / rel) for r, d in workers.items()]))
        ab = self.root / 'slay-the-spire-ai-ab'
        families.append(('ab', '实况奖励对照', [(d.name, d.name, d / 'external/AscensionAI/logs/training_stats.csv')
                                             for d in sorted(ab.glob('*')) if d.is_dir()]))
        result = []
        for key, label, files in families:
            series = []
            for name, title, path in files:
                if key == 'live' and not path.is_file():
                    path = self.root / workers[name] / 'reports/training_stats.csv'
                data = self.read(path, diagnostic_csv)
                if data:
                    series.append({'id': name, 'name': title, 'data': data, 'source': path.relative_to(self.root).as_posix()})
            if series:
                result.append({'id': key, 'name': label, 'series': series})
        return result

    def _transformer_training(self, now):
        directory = self.root / 'reports' / 'search_training_v3'
        manifest = self.read(directory / 'manifest.json')
        if not manifest:
            return None
        lanes = []
        running = is_lock_held(directory / 'coordinator.lock')
        for role in manifest['roles']:
            folder = directory / role
            row = self.read(folder / 'progress.json')
            phase = row.get('phase', 'starting')
            if phase not in ('failed', 'stopped', 'complete'):
                active = is_lock_held(folder / 'worker.lock')
                if (directory / 'stop').exists() or (folder / 'stop').exists():
                    phase = 'stopping' if active else 'stopped'
                elif not running and not active:
                    phase = 'stopped'
                elif row and now - row.get('heartbeat_at', 0) > 300:
                    phase = 'stale'
            lanes.append({**row, 'name': ROLES[role], 'phase': phase})
        return {'lanes': lanes, 'target': manifest['target'], 'shared_games': manifest['shared_games']}

    def v4_training(self):
        return self._rotation_training('v4')

    def v5_training(self):
        return self._rotation_training('v5')

    def v6_training(self):
        with self.lock:
            active = None
            error = None
            if self.trainer:
                with self.trainer.lock:
                    active = self.trainer.v6_active()
                    process = self.trainer.v6_process
                    if process is not None and process.poll() and not active:
                        error = read_last_error(self.trainer.v6_output.with_suffix('.log'), process.returncode)
            folders = sorted((self.root / V6_RUNS).glob('*/manifest.json'), reverse=True)
            runs = [self._v6_report(p.parent) for p in folders]
            original = self.root / V6_HOLDOUT
            if (original / 'manifest.json').is_file():
                runs.append(self._v6_report(original))
            if active and not any(r['id'] == active.name for r in runs):
                runs.insert(0, self._v6_report(active))
            return dict(time=time.time(), runs=runs, error=error, running=active.name if active else None,
                        can_stop=bool(active and active.is_dir()), stop_requested=bool(active and (active / 'stop').exists()))

    def _v6_report(self, directory):
        original = directory == self.root / V6_HOLDOUT
        order = Path('reports/spirenet_watcher_20261218/watcher_order.pt') if original else (
            directory / 'order.pt').relative_to(self.root)
        config = self.read(directory / 'manifest.json')
        progress = self.read(directory / 'progress.json')
        training = config.get('training_seeds', [])
        seeds = config.get('seeds', [])
        run = dict(id=directory.name, original=original, source=directory.relative_to(self.root).as_posix(),
                   parent=V6_BASE.as_posix(), order=order.as_posix(), epochs=config.get('epochs'),
                   training=len(training), games=len(seeds), progress=progress,
                   seed_start=min(seeds, default=None), seed_end=max(seeds, default=None))
        summary = self.read(directory / 'summary.json')
        fit = self.read(directory / 'fit.json')
        if fit and (not summary or fit.get('sha256') == summary.get('sha256')):
            run['fit'] = fit
        if not summary:
            return run
        if (not seeds or not training or len(set(seeds)) != len(seeds) or not set(training).isdisjoint(seeds)
                or any(summary.get(model, {}).get('games') != len(seeds) for model in ('parent', 'student'))
                or summary.get('changes', {}).get('n') != len(seeds)):
            run['error'] = '训练和评估种子重叠，或配对局数与清单不符，已隐藏评测结果。'
            return run
        run.update(summary=summary, parent_sha256=config.get('parent_sha256'),
                   weights_ok=checkpoint_matches(self.root / V6_BASE, config.get('parent_sha256'))
                   and checkpoint_matches(self.root / order, summary.get('sha256')))
        verification = self.read(directory / 'verification.json')
        if all(verification.get(model, {}).get('games') == len(seeds) for model in ('parent', 'student')):
            run['verification'] = verification
        return run

    def _rotation_training(self, version):
        with self.lock:
            directory = self.root / 'reports' / ('search_training_' + version)
            config = self.read(directory / 'manifest.json')
            rotation = self.read(directory / 'rotation.json')
            now = time.time()
            running = is_lock_held(directory / 'coordinator.lock')
            stopping = (directory / 'stop').exists()
            error = None
            child = getattr(self.trainer, version + '_process', None)
            if child is not None:
                code = child.poll()
                running |= code is None
                if code and not running:
                    error = read_last_error(directory / 'coordinator.log', code)
            lanes = []
            for role in ('WATCHER', 'DEFECT'):
                folder = directory / role
                active = is_lock_held(folder / 'worker.lock')
                row = self.read(folder / 'progress.json')
                committed = self.read(folder / 'commit.json')
                phase = row.get('phase', 'starting')
                if not active:
                    # A crash may leave a heartbeat beyond the durable checkpoint.
                    for key in ('counts', 'updates', 'history', 'evaluations', 'window', 'targets', 'learner'):
                        if key in committed:
                            row = {**row, key: committed[key]}
                    if not committed:
                        row = {**row, 'counts': {}, 'updates': 0, 'history': [], 'window': {}}
                    if committed.get('counts', {}).get('games') == config.get('target', 50_000):
                        phase = 'complete'
                    elif phase != 'failed':
                        phase = 'starting' if running and not stopping else 'stopped'
                elif stopping:
                    phase = 'stopping'
                elif phase not in ('complete', 'failed', 'stopped') and now - row.get('heartbeat_at', now) > 300:
                    phase = 'stale'
                if rotation and not stopping and phase != 'complete':
                    if role in rotation.get('disabled', []):
                        phase = 'quarantined'
                    elif (folder / 'stop').exists():
                        phase = 'stopping' if active else 'stopped'
                    elif running and not active and role != rotation.get('role'):
                        phase = 'queued'
                    elif running and role == rotation.get('role'):
                        state = rotation.get('phase')
                        if state in ('warning', 'recovering', 'waiting_for_memory', 'waiting_for_release'):
                            phase = 'stale' if state == 'warning' else state
                        elif not active and phase != 'failed':
                            phase = 'starting'
                lanes.append({**row, 'character': role, 'name': ROLES[role], 'phase': phase,
                              'saved': committed.get('counts', {}).get('games', 0), 'active': active})
            return {'time': now, 'lanes': lanes, 'target': config.get('target', 50_000), 'rotation': rotation,
                    'version': version, 'practice': config.get('practice'), 'encoder': config.get('encoder'),
                    'running': running or any(a['active'] for a in lanes), 'stop_requested': stopping,
                    'initialized': bool(config), 'error': error, 'window_games': config.get('window_games', 250),
                    'eval_interval': config.get('eval_interval', 1000)}

    def search_training(self):
        with self.lock:
            directory = self.root / 'reports' / 'search_training_v2'
            manifest = self.read(directory / 'manifest.json')
            now = time.time()
            arms = []
            stopping = (directory / 'stop').exists()
            running = is_lock_held(directory / 'coordinator.lock')
            for name, (character, reward) in manifest.get('arms', {}).items():
                folder = directory / name
                progress = self.read(folder / 'progress.json')
                commit = self.read(folder / 'commit.json')
                phase = progress.get('phase', 'starting')
                if phase not in ('failed', 'stopped', 'complete'):
                    if stopping:
                        phase = 'stopping' if is_lock_held(folder / 'worker.lock') else 'stopped'
                    elif not running and not is_lock_held(folder / 'worker.lock'):
                        phase = 'stopped'
                    elif progress and now - progress.get('heartbeat_at', 0) > 300:
                        phase = 'stale'
                arms.append({**progress, 'phase': phase, 'id': name, 'name': ROLES[character] + ' ' + name.split('_')[-1],
                             'reward': reward, 'history': [r for r in commit.get('history', [])
                                                           if r['update'] <= progress.get('updates', 0)]})
            return {'time': now, 'settings': manifest.get('settings', {}), 'arms': arms,
                    'running': running, 'stop_requested': stopping, 'v3': self._transformer_training(now)}

    def snapshot(self, diagnostics=False):
        with self.lock:
            lr = self.latest('headless_lr_ab_*')
            if diagnostics:
                return {'families': self.diagnostics(lr)}
            main = self.latest('headless_continuous_*')
            now = time.time()
            groups = [self.group(main, 'main', now)] if main else []
            if lr:
                extensions = [d for d in lr.glob('to_*_games') if self.read(d / 'manifest.json').get('arms')]
                extension = max(extensions, default=lr, key=lambda d: (d / 'manifest.json').stat().st_mtime_ns)
                groups.append(self.group(extension, 'lr', now, lr))
            daily_evaluations = []
            for role, directory in self.read(self.root / 'fleet.json').get('workers', {}).items():
                folder = self.root / directory / 'reports'
                for version in ('v1', 'v2'):
                    report = self.read(folder / f'headless_structured-{version}_evaluation.json')
                    if latest := report.get('latest'):
                        name = ROLES.get(role, role)
                        daily_evaluations.append({'name': f'{name}（注意力）' if version == 'v2' else name, **latest})
            return {'time': now, 'groups': groups, 'daily_evaluations': daily_evaluations}


def normal_eval(values):
    if not values:
        return None
    return {**values, 'act2': values.get('act2_reached'), 'act3': values.get('act3_reached')}


def episode_metrics(directory, journals):
    """Read only the committed prefix, including in stages with multiple resumed workers."""
    games = floors = steps = act2 = act3 = maximum = 0
    for relative, count in journals:
        path = (directory / relative).resolve()
        path.relative_to(directory.resolve())
        seen = 0
        for row in islice(read_records(path), count):
            seen += 1
            floors += row['floor']
            steps += row['steps']
            maximum = max(maximum, row['floor'])
            act2 += row['act'] >= 2
            act3 += row['act'] >= 3
        if seen != count:
            raise ValueError('Incomplete episode history')
        games += seen
    return {'mean_floor': floors/games, 'mean_steps': steps/games, 'act2': act2, 'act3': act3, 'max_floor': maximum} if games else {}


def diagnostic_csv(stream):
    reader = csv.reader(stream)
    header = next(reader, [])
    # Older live logs gained seven reward fields without rewriting the original header.
    schemas = {len(header): header}
    if 'entropy' in header and 'reward_mode' not in header:
        offset = header.index('entropy')
        wider = header[:offset] + REWARD_COLUMNS + header[offset:]
        schemas[len(wider)] = wider
    rows = []
    for values in reader:
        record = dict(zip(schemas.get(len(values), []), values))
        update = numeric(record.get('update', record.get('total_updates')))
        if update is not None:
            rows.append({'update': int(update), **{k: n for k in DIAGNOSTICS if (n := numeric(record.get(k))) is not None}})
    return rows


FILES = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
         '/app.js': ('app.js', 'text/javascript'), '/spire.svg': ('spire.svg', 'image/svg+xml')}


class LocalServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR also permits a second live listener on the same port.
    allow_reuse_address = sys.platform != 'win32'
    allow_reuse_port = False


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.partition('?')[0]
        try:
            if path in FILES:
                filename, mime = FILES[path]
                body = (ASSETS / filename).read_bytes()
            elif path == '/api/v4-training':
                self._send_json(200, self.server.reports.v4_training())
                return
            elif path == '/api/v5-training':
                self._send_json(200, self.server.reports.v5_training())
                return
            elif path == '/api/v6-training':
                self._send_json(200, self.server.reports.v6_training())
                return
            elif path == '/api/search-training':
                self._send_json(200, self.server.reports.search_training())
                return
            elif path in ('/api/snapshot', '/api/diagnostics', '/api/identity'):
                payload = ({'app': 'spire-training-dashboard', 'root': str(ROOT)} if path == '/api/identity'
                           else self.server.reports.snapshot(path == '/api/diagnostics'))
                body, mime = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.log_error('%s', exc)
            self.send_error(500)

    def do_POST(self):
        path = self.path.partition('?')[0]
        if path not in ('/api/training', '/api/search-training', '/api/v4-training', '/api/v5-training', '/api/v6-training'):
            self.send_error(404)
            return
        if path != '/api/training' and (self.headers.get_content_type() != 'application/json'
                or self.headers.get('Origin') not in (None, f'http://127.0.0.1:{self.server.server_port}',
                                                      f'http://localhost:{self.server.server_port}')):
            self._send_json(403, {'ok': False, 'error': '仅允许本机看板控制训练'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            self._send_json(400, {'ok': False, 'error': '无效的 Content-Length'})
            return
        if length <= 0 or length > 16384:
            self._send_json(400, {'ok': False, 'error': '请求体大小无效'})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode('utf-8'))
            if not isinstance(payload, dict):
                raise ValueError('请求体必须为 JSON 对象')
            group = str(payload.get('group', ''))
            arm = str(payload.get('arm', ''))
            action = str(payload.get('action', ''))
            result = (self.server.trainer.control_v4(action) if path == '/api/v4-training'
                      else self.server.trainer.control_v5(action) if path == '/api/v5-training'
                      else self.server.trainer.control_v6(action) if path == '/api/v6-training'
                      else self.server.trainer.control_search(action) if path == '/api/search-training'
                      else self.server.trainer.control(self.server.reports, group, arm, action))
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {'ok': False, 'error': str(exc)})
        except RuntimeError as exc:
            self._send_json(409, {'ok': False, 'error': str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.log_error('%s', exc)
            self._send_json(500, {'ok': False, 'error': str(exc)})

    def log_request(self, code='-', size='-'):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    url = f'http://127.0.0.1:{args.port}/'
    try:
        server = LocalServer(('127.0.0.1', args.port), Handler)
    except OSError:
        try:
            with urlopen(url + 'api/identity', timeout=2) as reply:
                same = json.load(reply) == {'app': 'spire-training-dashboard', 'root': str(ROOT)}
        except (OSError, ValueError):
            same = False
        if args.open and same:
            webbrowser.open(url)
            return
        parser.exit(1, f'Port {args.port} is in use. Choose another with --port.\n')
    with server:
        server.trainer = TrainingManager(ROOT)
        server.reports = Reports(ROOT, trainer=server.trainer)
        print(f'Training dashboard: {url}', flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
