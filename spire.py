"""Project controller: launch isolated STS1, inspect progress, stop owned runs."""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def python_executable(root=ROOT):
    root = Path(root)
    config = json.loads((root / 'project.json').read_text(encoding='utf-8'))
    return (root / config.get('python_executable', ROOT / '.venv/Scripts/python.exe')).resolve()


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def owned_processes(root=ROOT):
    import psutil
    token = str(root / 'runtime' / 'game' / 'ModTheSpire.jar').lower()
    result = []
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            command = ' '.join(process.info['cmdline'] or []).lower()
            if process.info['name'].lower() in ('java.exe', 'javaw.exe') and token in command:
                result.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return result


def launch(args, root=ROOT):
    from supervisor import supervisor_status
    if not getattr(args, 'managed', False) and supervisor_status(root)['alive']:
        raise RuntimeError('Continuous training is running; stop it before starting a separate mode')
    game = root / 'runtime' / 'game'
    python = python_executable(root)
    if not python.exists() or not (game / 'mods' / 'CommunicationMod.jar').exists():
        raise RuntimeError('Run scripts/setup_runtime.py first')
    if owned_processes(root):
        raise RuntimeError('This project already has a live game. Use status or stop first.')
    checkpoint = root / 'checkpoints' / 'policy.pt'
    if args.mode == 'evaluate' and not checkpoint.exists():
        raise RuntimeError('There is no trained checkpoint to evaluate')
    if args.mode in {'baseline', 'evaluate'}:
        available_seeds = [line for line in (root / 'seeds/eval_100.txt').read_text().splitlines()
                           if line.strip() and not line.startswith('#')]
        if args.games > len(available_seeds):
            raise RuntimeError('Requested evaluation games exceed the fixed seed panel; extend the seed file first')
    if args.mode == 'train' and checkpoint.exists() and not args.resume:
        raise RuntimeError('Checkpoint already exists; use --resume to continue it')
    if args.resume and not checkpoint.exists():
        raise RuntimeError('--resume requires an existing checkpoint')
    run_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + args.mode
    if getattr(args, 'run_prefix', None):
        run_id = args.run_prefix + '_' + run_id
    mods = ['basemod', 'CommunicationMod']
    if (root / 'artifacts' / 'enable_superfastmode').exists():
        mods.insert(1, 'SuperFastMode')
    command = [python.as_posix(), (ROOT / 'agent_entry.py').as_posix(), '--worker-root', root.as_posix(),
               '--mode', args.mode,
               '--run-id', run_id, '--bc-games', str(args.bc_games), '--ppo-games', str(args.ppo_games),
               '--games', str(args.games)]
    if args.resume:
        command.append('--resume')
    if any(' ' in word for word in command):
        raise RuntimeError('Current CommunicationMod launch requires a project path without spaces')
    profile = root / 'runtime' / 'profile' / 'AppData'
    mod_config = profile / 'Local' / 'ModTheSpire' / 'CommunicationMod'
    mod_config.mkdir(parents=True, exist_ok=True)
    properties_command = ' '.join(command).replace(':', '\\:')
    (mod_config / 'config.properties').write_text(
        'runAtGameStart=true\nverbose=false\ncommand=' + properties_command + '\n', encoding='ascii')
    child_env = os.environ.copy()
    child_env.update({'LOCALAPPDATA': str(profile / 'Local'), 'APPDATA': str(profile / 'Roaming'),
                      'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1',
                      'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    log = root / 'logs' / f'{run_id}_game.log'
    with log.open('w', encoding='utf-8') as handle:
        process = subprocess.Popen([str(game / 'jre' / 'bin' / 'java.exe'), '-Xmx1536m', '-Dfile.encoding=UTF-8', '-jar',
                                    str(game / 'ModTheSpire.jar'), '--skip-launcher',
                                    '--mods', ','.join(mods)],
                                   cwd=game, env=child_env, stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    state = {'run_id': run_id, 'mode': args.mode, 'launcher_pid': process.pid,
             'started_at': time.time(), 'game_log': str(log), 'command': command,
             'bc_games': args.bc_games, 'ppo_games': args.ppo_games, 'evaluation_games': args.games,
             'original_steam_game_modified': False}
    (root / 'artifacts' / 'active_run.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
    if not getattr(args, 'managed', False):
        print(json.dumps(state, indent=2))
    return state


def status(root=ROOT):
    from supervisor import supervisor_status
    game_pids = [p.pid for p in owned_processes(root)]
    result = {'running': bool(game_pids), 'owned_game_pids': game_pids,
              'continuous': supervisor_status(root)}
    for name in ['active_run', 'health']:
        path = root / 'artifacts' / f'{name}.json'
        if path.exists():
            result[name] = json.loads(path.read_text(encoding='utf-8'))
    if 'health' in result:
        result['health_age_seconds'] = round(time.time() - result['health'].get('updated_at', time.time()))
    result['checkpoints'] = [{'name': p.name, 'bytes': p.stat().st_size}
                             for p in (root / 'checkpoints').glob('*.pt')]
    stats = root / 'external' / 'AscensionAI' / 'logs' / 'training_stats.csv'
    if stats.exists():
        with stats.open(encoding='utf-8-sig', newline='') as handle:
            result['recent_training'] = list(csv.DictReader(handle))[-5:]
    bc_stats = root / 'external' / 'AscensionAI' / 'logs' / 'bc_stats.csv'
    if bc_stats.exists():
        with bc_stats.open(encoding='utf-8-sig', newline='') as handle:
            result['recent_demonstrations'] = list(csv.DictReader(handle))[-5:]
    print(json.dumps(result, ensure_ascii=False, indent=2))


def stop(request_supervisor=True, root=ROOT):
    import psutil
    if request_supervisor:
        from supervisor import request_stop
        request_stop(root)
    processes = {}
    for parent in owned_processes(root):
        for child in parent.children(recursive=True) + [parent]:
            processes[child.pid] = child
    # A detached commander can survive a game crash. Match this entry script only.
    from supervisor import matches_worker
    for candidate in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if matches_worker(candidate.info['cmdline'] or [], 'agent_entry.py', root):
                processes[candidate.pid] = candidate
        except (psutil.Error, ValueError):
            continue
    for process in reversed(list(processes.values())):
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(processes.values()), timeout=5)
    for process in alive:
        process.kill()
    if request_supervisor or processes:
        print(json.dumps({'stopped_project_pids': list(processes),
                          'continuous_stop_requested': request_supervisor}))


def main():
    from fleet import worker_directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-root', type=worker_directory, default=ROOT)
    sub = parser.add_subparsers(dest='operation', required=True)
    for mode in ['train', 'baseline', 'evaluate']:
        command = sub.add_parser(mode)
        command.set_defaults(mode=mode)
        command.add_argument('--bc-games', type=positive, default=2)
        command.add_argument('--ppo-games', type=positive, default=2)
        command.add_argument('--games', type=positive, default=2)
        command.add_argument('--resume', action='store_true')
    sub.add_parser('status')
    sub.add_parser('stop')
    continuous = sub.add_parser('continuous')
    continuous.add_argument('--batch-games', type=positive, default=10)
    args = parser.parse_args()
    if args.operation == 'continuous':
        from supervisor import start_background
        print(json.dumps(start_background(args.batch_games, args.worker_root), ensure_ascii=False, indent=2))
    elif args.operation == 'status':
        status(args.worker_root)
    elif args.operation == 'stop':
        stop(root=args.worker_root)
    else:
        launch(args, root=args.worker_root)


if __name__ == '__main__':
    main()
