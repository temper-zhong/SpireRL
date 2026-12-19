"""Single-process V4/V5 turns. The coordinator owns no CUDA context."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from supervisor import ProjectLock, atomic_json, read_json

ROOT = Path(__file__).resolve().parents[1]
GPU_LOCK = ROOT / 'artifacts/v4_gpu.lock'
ORDER = ('DEFECT', 'WATCHER')
TURN = 2000
PROBE = 100
WARN = 300
RECOVER = 600
GRACE = 30
RETRIES = 3
RESERVE = 1536
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def free_memory():
    try:
        result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                check=True, timeout=4, creationflags=FLAGS)
        return int(result.stdout.strip())
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def locked(path):
    try:
        with ProjectLock(path):
            return False
    except RuntimeError:
        return True


def event(directory, kind, **details):
    record = dict(at=time.time(), event=kind, **details)
    with (directory / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(datetime.now().isoformat(timespec='seconds'), kind, details, flush=True)


def checkpoint(directory, role, encoder='structured-v4'):
    folder = directory / role
    path = folder / 'commit.json'
    if not path.exists():
        if any(folder.glob('policy_*.pt')):
            raise RuntimeError(f'{role} has weights without a manifest, refusing a fresh start')
        return 0, 0
    saved = json.loads(path.read_bytes())
    if (saved.get('encoder') != encoder or
            hashlib.sha256((folder / saved['checkpoint']).read_bytes()).hexdigest() != saved['sha256']):
        raise RuntimeError(f'{role} checkpoint validation failed')
    return saved['counts']['games'], saved['updates']


def new_state():
    return dict(order=list(ORDER), turn_games=TURN, probe_required=PROBE, verified=False,
                role=ORDER[0], limits={}, failures={role: 0 for role in ORDER}, disabled=[],
                warn_seconds=WARN, recover_seconds=RECOVER, reserve_mib=RESERVE, max_workers=1)


def next_role(s, counts, target, paused):
    """A saved turn boundary is absolute. Pause/retry must not grant extra games."""
    role = s['role']
    if role in s['limits'] and counts[role] >= s['limits'][role]:
        del s['limits'][role]
        role = ORDER[1-ORDER.index(role)]
    if not s['verified'] and counts['DEFECT'] < target:
        role = 'DEFECT'
        eligible = [role]
    else:
        eligible = [role, ORDER[1-ORDER.index(role)]]
    for candidate in eligible:
        if candidate in paused or candidate in s['disabled'] or counts[candidate] >= target:
            continue
        s['role'] = candidate
        s['limits'].setdefault(candidate, min(target, counts[candidate] + s['turn_games']))
        return candidate
    return None


class Progress:
    """Use learner updates for liveness. Rewriting status is not a training step."""
    def __init__(self, update, now):
        self.update = self.baseline = update
        self.last = now
        self.warned = False
        self.recovery = None

    def observe(self, update, now):
        if update > self.update:
            self.update, self.last, self.warned = update, now, False
        idle = now - self.last
        if self.recovery is not None:
            return 'terminate' if now - self.recovery >= GRACE else 'draining'
        if idle >= RECOVER:
            self.recovery = now
            return 'recover'
        if idle >= WARN and not self.warned:
            self.warned = True
            self.baseline = self.update
            return 'warning'
        return 'stale' if self.warned else 'running'


def stop_owned(process, pid):
    """On Windows sys.executable can be a venv launcher. Stop only its own worker."""
    if process.poll() is not None:
        return
    if os.name == 'nt':
        import psutil
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children():
                if child.pid == pid or ('--worker' in child.cmdline() and
                                        any(Path(a).name in ('train_v4.py', 'train_v5.py', 'pretrain_shared.py')
                                            for a in child.cmdline())):
                    child.terminate()
        except psutil.NoSuchProcess:
            pass
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=15)


def diagnostics(directory, role, row, reason):
    folder = directory / role
    info = dict(at=time.time(), reason=reason, role=role, progress=row)
    saved = read_json(folder / 'commit.json')
    info['checkpoint'] = {k: saved.get(k) for k in ('updates', 'counts', 'sha256', 'checkpoint')}
    if row.get('pid') and reason == 'timeout':
        try:
            import _remote_debugging
            frames = _remote_debugging.RemoteUnwinder(row['pid'], all_threads=True).get_stack_trace()
            info['threads'] = {tid: [(Path(f.filename).name, f.lineno, f.funcname) for f in stack]
                               for tid, stack in frames}
        except Exception as exc:
            info['stack_error'] = str(exc)
    atomic_json(directory / 'diagnostics' / f'{role}_{time.time_ns()}.json', info)


def supervise(directory, config):
    target = config['target']
    encoder = config['encoder']
    script = 'train_v5.py' if encoder == 'structured-v5' else 'train_v4.py'
    path = directory / 'rotation.json'
    s = json.loads(path.read_bytes()) if path.exists() else new_state()
    def publish(phase, **extra):
        s.update(phase=phase, at=time.time(), **extra)
        atomic_json(path, s)

    for role in ORDER:
        (directory / role).mkdir(exist_ok=True)
    event(directory, 'coordinator_started', pid=os.getpid())
    while not (directory / 'stop').exists():
        # A surviving worker still owns its lock if the coordinator was interrupted.
        if any(locked(directory / r / 'worker.lock') for r in ORDER) or locked(GPU_LOCK):
            publish('waiting_for_release')
            time.sleep(3)
            continue
        values = {r: checkpoint(directory, r, encoder) for r in ORDER}
        counts = {r: value[0] for r, value in values.items()}
        paused = {r for r in ORDER if (directory / r / 'stop').exists()}
        role = next_role(s, counts, target, paused)
        if not role:
            publish('complete' if all(n == target for n in counts.values()) else
                    'blocked' if s['disabled'] else 'paused', pid=None)
            return
        free = free_memory() if config['device'] == 'cuda' else None
        if free is not None and free < RESERVE:
            publish('waiting_for_memory', free_mib=free)
            time.sleep(5)
            continue
        folder = directory / role
        drain = folder / 'recover.request'
        drain.unlink(missing_ok=True)
        games, initial = values[role]
        token = uuid.uuid4().hex
        limit = s['limits'][role]
        probe = not s['verified'] and role == 'DEFECT'
        verify_at = initial + PROBE if probe else None
        publish('starting', run_id=token, start_games=games, start_update=initial, pid=None,
                turn_end=limit, free_mib=free, min_free_mib=free, idle_seconds=0,
                consecutive=0, verify_at=verify_at, warning=None)
        event(directory, 'start', role=role, games=games, update=initial, limit=limit, run_id=token)
        args = [sys.executable, '-B', '-X', 'utf8', '-u', str(ROOT / 'scripts' / script),
                '--worker', role, '--output', str(directory), '--run-id', token]
        with (folder / 'worker.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, creationflags=FLAGS)
        watch = Progress(initial, time.monotonic())
        last_check = watch.last
        row = {}
        while child.poll() is None:
            fresh = read_json(folder / 'progress.json')
            if fresh.get('learner', {}).get('run_id') == token:
                row = fresh
            now = time.monotonic()
            action = watch.observe(row.get('updates', initial), now)
            if config['device'] == 'cuda' and now - last_check >= 8:
                last_check = now
                free = free_memory()
                if free is not None:
                    s['min_free_mib'] = min(free, s.get('min_free_mib') or free)
                    if free < RESERVE and (s.get('free_mib') or RESERVE) >= RESERVE:
                        event(directory, 'low_memory', role=role, free_mib=free)
                    s['free_mib'] = free
            s.update(pid=row.get('pid'), idle_seconds=round(now-watch.last, 1),
                     consecutive=watch.update-watch.baseline, update=watch.update)
            if action == 'warning':
                event(directory, 'warning', role=role, idle=s['idle_seconds'], update=watch.update)
            if action == 'recover':
                drain.touch()
                event(directory, 'recovery_requested', role=role, update=watch.update)
                diagnostics(directory, role, row, 'timeout')
            if action == 'terminate':
                event(directory, 'terminate_stalled_worker', role=role, pid=row.get('pid'))
                stop_owned(child, row.get('pid'))
                break
            if probe and s['consecutive'] >= PROBE and watch.recovery is None:
                saved = read_json(folder / 'commit.json')
                if saved.get('updates', 0) >= watch.baseline + PROBE:
                    checkpoint(directory, role, encoder)
                    probe = False
                    s.update(verified=True, verified_at=time.time(), verified_update=watch.update)
                    event(directory, 'probe_passed', role=role, updates=s['consecutive'],
                          update=watch.update, min_free_mib=s['min_free_mib'])
            if watch.recovery is None and s['consecutive'] >= PROBE:
                s['failures'][role] = 0
            phase = ('recovering' if watch.recovery is not None else 'warning' if watch.warned else
                     'validating' if probe else 'rotating')
            publish(phase, warning='no_updates' if watch.warned else None)
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

        drain.unlink(missing_ok=True)
        done, update = checkpoint(directory, role, encoder)
        event(directory, 'exit', role=role, games=done, update=update, code=child.returncode)
        stopped = (directory / 'stop').exists() or (folder / 'stop').exists()
        if done >= limit:
            s['failures'][role] = 0
            if done >= target and role == 'DEFECT' and not s['verified']:
                s['verified'] = True
        elif not stopped:
            # Initial failure opens a recovery sequence. Three failed
            # relaunches quarantine this role, leaving the other independent.
            s['failures'][role] += 1
            diagnostics(directory, role, row, 'exit')
            if s['failures'][role] > RETRIES:
                s['disabled'].append(role)
                event(directory, 'disabled', role=role, failed_recoveries=RETRIES)
            else:
                event(directory, 'retry', role=role, attempt=s['failures'][role])
        publish('switching', pid=None)
        if not stopped and done < limit:
            time.sleep(3)
    publish('paused', pid=None)
