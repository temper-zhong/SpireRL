"""Run a headless PPO checkpoint through an isolated CommunicationMod game."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
from threading import Thread
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleet import worker_roots
from spirerl.game_seeds import game_seed, check_game_seed
from spire import python_executable
from supervisor import ProjectLock, atomic_json, read_json


def checkpoint_digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def setup_runtime(root, target, child_command, fast_mod, speed):
    original = root / 'runtime/game'
    game = target / 'game'
    (game / 'mods').mkdir(parents=True, exist_ok=True)
    files = ('desktop-1.0.jar', 'ModTheSpire.jar', 'mods/BaseMod.jar', 'mods/CommunicationMod.jar')
    def link_or_copy(source, destination):
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    for name in files:
        if not (game / name).exists():
            link_or_copy(original / name, game / name)
    if not (game / 'jre/bin/java.exe').is_file():
        shutil.copytree(original / 'jre', game / 'jre', copy_function=link_or_copy, dirs_exist_ok=True)
    if not (game / 'preferences').exists():
        shutil.copytree(original / 'preferences', game / 'preferences',
                        ignore=shutil.ignore_patterns('steam_autocloud.vdf', '*.backUp'))
    for name in ('steam_appid.txt', 'info.displayconfig'):
        shutil.copy2(original / name, game / name)
    mods = ['basemod', 'CommunicationMod']
    if fast_mod:
        with ZipFile(fast_mod) as archive:
            mod_id = json.loads(archive.read('ModTheSpire.json'))['modid']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', mod_id):
            raise ValueError('Invalid animation mod ID')
        shutil.copy2(fast_mod, game / 'mods/SuperFastMode.jar')
        mods.insert(1, mod_id)
    profile = target / 'profile/AppData'
    properties = profile / 'Local/ModTheSpire/CommunicationMod/config.properties'
    properties.parent.mkdir(parents=True, exist_ok=True)
    (profile / 'Roaming').mkdir(parents=True, exist_ok=True)
    workshop = root / 'runtime/profile/AppData/Local/ModTheSpire/WorkshopInfo.json'
    if workshop.is_file() and not (properties.parent.parent / workshop.name).exists():
        shutil.copy2(workshop, properties.parent.parent / workshop.name)
    if fast_mod:
        fast_properties = properties.parent.parent / 'SuperFastMode/SuperFastModeConfig.properties'
        fast_properties.parent.mkdir(exist_ok=True)
        fast_properties.write_text(
            f'EXISTS=YES INDEED I EXIST\nisDeltaMultiplied=true\nisInstantLerp=true\ndeltaMultiplier={speed}\n',
            encoding='ascii',
        )
    if any(any(character.isspace() for character in part) for part in child_command):
        raise ValueError('CommunicationMod command paths must be free of spaces')
    command = ' '.join(Path(part).as_posix() if '\\' in part else part for part in child_command)
    properties.write_text('runAtGameStart=true\nverbose=false\ncommand=' + command.replace(':', '\\:') + '\n',
                          encoding='ascii')
    environment = os.environ.copy()
    environment.update(LOCALAPPDATA=str(profile / 'Local'), APPDATA=str(profile / 'Roaming'),
                       PYTHONUTF8='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    launcher = [
        str(game / 'jre/bin/java.exe'), '-Xmx1536m', '-Dfile.encoding=UTF-8', '-jar',
        str(game / 'ModTheSpire.jar'), '--skip-launcher', '--mods', ','.join(mods),
    ]
    return game, launcher, environment


def terminate_instance(process):
    import psutil

    try:
        parent = psutil.Process(process.pid)
        if process.poll() is not None:
            return
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for child in reversed(children):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.terminate()
    _, alive = psutil.wait_procs([*children, parent], timeout=5)
    for task in alive:
        try:
            task.kill()
        except psutil.NoSuchProcess:
            pass


def live_child(report):
    import numpy as np
    import torch

    from headless import make_trainer, simulator
    from spirerl.live import LiveBridge
    from headless_reward_ab import summarize

    state = read_json(report)
    checkpoint = Path(state['checkpoint'])
    if checkpoint_digest(checkpoint) != state['checkpoint_sha256']:
        raise RuntimeError('Checkpoint changed before the live evaluation started')
    native = simulator()
    trainer = make_trainer(native, checkpoint, character=state['character'])
    if checkpoint_digest(checkpoint) != state['checkpoint_sha256']:
        raise RuntimeError('Checkpoint changed during model load')
    bridge = LiveBridge(native, final_act=state['final_act'])
    animation_speed = float(os.environ.get('SPIRE_LIVE_ANIMATION_SPEED', state.get('animation_speed', 1)))
    recover_one = os.environ.get('SPIRE_LIVE_RECOVER_ONE') == '1'
    actor = trainer.policy_head
    decisions, forced, errors, rejected, repeated = 0, 0, 0, set(), Counter()
    episode_start = last_update = 0.0
    last_ready = time.monotonic()
    probes = 0
    last_seed, last_digest, last_command = None, None, None
    stage = 'waiting'

    def publish(**progress):
        state.update(progress, heartbeat_at=time.time())
        atomic_json(report, state)

    def send(command):
        print(command, flush=True)

    messages = Queue()

    def read_messages():
        try:
            for line in sys.stdin:
                messages.put(line)
        finally:
            messages.put(None)

    previous_error = state.pop('error', None)
    if previous_error:
        state.setdefault('previous_errors', []).append(previous_error)
    publish(phase='playing', encoder=trainer.encoder)
    Thread(target=read_messages, daemon=True).start()
    try:
        with report.with_name('protocol.log').open('a', encoding='utf-8', buffering=1) as protocol:
            while True:
                try:
                    line = messages.get(timeout=8)
                except Empty:
                    if time.monotonic() - last_ready >= 75:
                        raise RuntimeError(f'CommunicationMod did not resume after state probes on seed {last_seed}')
                    protocol.write(f'state probe after {last_command!r} on seed {last_seed}\n')
                    probes += 1
                    send('state')
                    continue
                if line is None:
                    break
                message = json.loads(line)
                current_time = time.time()
                if current_time - last_update > 1:
                    publish(in_progress_seed=last_seed)
                    last_update = current_time
                if error := message.get('error'):
                    errors += 1
                    protocol.write(f'error {last_command}: {error}\n')
                    if last_digest and last_command:
                        rejected.add((last_digest, last_command))
                    if errors > 20:
                        raise RuntimeError(f'Too many rejected commands on seed {last_seed}: {error}')
                    send('state')
                    continue
                if not message.get('ready_for_command'):
                    if time.monotonic() - last_ready >= 75:
                        raise RuntimeError(f'Game did not become ready after {last_command!r} on seed {last_seed}')
                    continue
                last_ready = time.monotonic()
                if not message.get('in_game'):
                    if stage == 'starting':
                        raise RuntimeError(f'Game returned to menu without starting seed {last_seed}')
                    last_seed = state['seeds'][len(state['episodes'])]
                    bridge.reset()
                    rejected, repeated = set(), Counter()
                    decisions = forced = errors = probes = 0
                    episode_start = current_time
                    stage = 'starting'
                    last_command = f'start {state["character"]} {state["ascension"]} {game_seed(last_seed)}'
                    protocol.write(last_command + '\n')
                    publish(in_progress_seed=last_seed)
                    send(last_command)
                    continue

                game = message['game_state']
                raw_seed = game.get('seed')
                if last_seed is None:
                    raise RuntimeError('Active game before the first evaluation START')
                check_game_seed(last_seed, raw_seed)
                stage = 'playing'
                if game.get('screen_type') == 'GAME_OVER':
                    if state['episodes'] and state['episodes'][-1]['seed'] == last_seed:
                        send('proceed')
                        continue
                    row = {
                        'seed': last_seed, 'game_seed': game_seed(last_seed), 'received_seed': raw_seed,
                        'floor': game['floor'], 'act': game['act'],
                        'steps': decisions + forced, 'policy_decisions': decisions, 'navigation_decisions': forced,
                        'rejected_commands': errors, 'state_probes': probes,
                        'animation_speed': animation_speed,
                        'win': bool(game['screen_state']['victory'] or
                                    (not state['final_act'] and game['act'] >= 4)),
                        'truncated': False, 'seconds': round(current_time - episode_start, 2),
                    }
                    state['episodes'].append(row)
                    complete = len(state['episodes']) == len(state['seeds'])
                    phase = 'complete' if complete else 'paused' if recover_one else 'playing'
                    publish(phase=phase, in_progress_seed=None,
                            metrics=summarize(state['episodes']),
                            unknown_tokens={f'{kind}:{name}': count for (kind, name), count in bridge.missing.items()})
                    protocol.write(f'game finished: {json.dumps(row)}\n')
                    if complete or recover_one:
                        return
                    send('proceed')
                    continue
                frame = bridge.projection(message)
                digest = hashlib.sha256(json.dumps(game, sort_keys=True).encode()).hexdigest()
                mode = set(message.get('available_commands', ()))
                candidates = {index: command for index, command in frame.commands.items()
                              if command.split(' ', 1)[0] in mode and (digest, command) not in rejected
                              and repeated[(digest, command)] < 2}
                forced_command = frame.forced
                if (forced_command and forced_command.split(' ', 1)[0] in mode
                        and (digest, forced_command) not in rejected and repeated[(digest, forced_command)] < 2):
                    command = forced_command
                    forced += 1
                elif candidates:
                    with torch.no_grad():
                        features = trainer.features(trainer.encode(frame.observation[None]))
                        logits = actor(features)[0].cpu().numpy()
                    command = candidates[max(candidates, key=lambda index: logits[index])]
                    if not np.isfinite(logits).all():
                        raise RuntimeError('Non-finite live policy logits')
                    decisions += 1
                else:
                    command = next((option for option in ('confirm', 'proceed', 'skip', 'leave', 'end', 'cancel', 'return')
                                    if option in mode and (digest, option) not in rejected
                                    and repeated[(digest, option)] < 2), None)
                    if command is None:
                        options = game.get('choice_list') or []
                        command = next((f'choose {i}' for i in range(len(options)) if 'choose' in mode
                                        and (digest, f'choose {i}') not in rejected
                                        and repeated[(digest, f'choose {i}')] < 2), None)
                    if command is None:
                        raise RuntimeError(f'No executable action for {game["screen_type"]} at floor {game["floor"]}: {mode}')
                    forced += 1
                if last_digest != digest and len(repeated) > 500:
                    repeated.clear()
                repeated[(digest, command)] += 1
                last_digest, last_command = digest, command
                if decisions + forced > 4000:
                    raise RuntimeError(f'Game exceeded 4000 live decisions on seed {last_seed}')
                protocol.write(f'{game["floor"]} {game["screen_type"]}: {command}\n')
                bridge.sent(command)
                send(command)
        if state.get('phase') != 'complete':
            raise RuntimeError('CommunicationMod closed before the evaluation finished')
    except Exception as error:
        publish(phase='failed', error=str(error))
        raise


def run_shards(report, state):
    from headless_reward_ab import summarize

    count = state['workers']
    seeds = state['seeds']
    directories = []
    children = {}
    attempts = Counter()
    for index in range(count):
        folder = report.parent / f'shard_{index:02d}'
        folder.mkdir(exist_ok=True)
        shard = folder / 'summary.json'
        directories.append(shard)
        shard_seeds = seeds[index * len(seeds) // count:(index + 1) * len(seeds) // count]
        if not shard.exists():
            base = {k: v for k, v in state.items() if k not in ('workers', 'shards', 'metrics', 'failed_shards')}
            atomic_json(shard, {**base, 'phase': 'starting', 'seeds': shard_seeds, 'episodes': []})
        else:
            current = read_json(shard)
            keys = ('character', 'checkpoint_sha256', 'ascension', 'final_act', 'fast_mod_sha256', 'animation_speed')
            if current.get('seeds') != shard_seeds or any(current.get(k) != state.get(k) for k in keys):
                raise RuntimeError(f'Existing shard belongs to a different live evaluation: {shard}')
            if [row['seed'] for row in current['episodes']] != shard_seeds[:len(current['episodes'])]:
                raise RuntimeError(f'Existing shard results do not match its held-out seed prefix: {shard}')

    def start(shard):
        attempts[shard] += 1
        with shard.with_name('launcher.log').open('a', encoding='utf-8') as log:
            children[shard] = subprocess.Popen(
                [sys.executable, '-u', str(Path(__file__).resolve()), '--resume', str(shard)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )

    print(f'Live panel: {report}', flush=True)
    for shard in directories:
        if read_json(shard).get('phase') != 'complete':
            start(shard)
    printed = -1
    try:
        while True:
            rows = []
            shard_progress = {}
            failed = []
            for shard in directories:
                current = read_json(shard)
                subset = current.get('episodes', [])
                rows.extend(subset)
                shard_progress[shard.parent.name] = {
                    'games': len(subset), 'target': len(current['seeds']), 'phase': current.get('phase'),
                    'active_seed': current.get('in_progress_seed'), 'error': current.get('error'),
                }
                if shard in children and children[shard].poll() is not None and current.get('phase') != 'complete':
                    if attempts[shard] < 3:
                        start(shard)
                    else:
                        failed.append(shard.parent.name)
            rows.sort(key=lambda row: seeds.index(row['seed']))
            if len({row['seed'] for row in rows}) != len(rows):
                raise RuntimeError('Duplicate seed results from live shards')
            complete = len(rows) == len(seeds)
            finished = all(process.poll() is not None for process in children.values())
            phase = 'complete' if complete else 'failed' if finished else 'playing'
            atomic_json(report, {**state, 'phase': phase, 'episodes': rows, 'shards': shard_progress,
                                 'failed_shards': failed, 'metrics': summarize(rows) if rows else {},
                                 'heartbeat_at': time.time()})
            if len(rows) != printed:
                printed = len(rows)
                print(f'{printed}/{len(seeds)} live games complete', flush=True)
            if complete:
                # Each worker owns its game and shuts it down after committing the final episode.
                for process in children.values():
                    process.wait(timeout=20)
                return
            if finished:
                raise RuntimeError(f'Incomplete live shards: {failed}. See each launcher.log in {report.parent}')
            time.sleep(2)
    finally:
        for process in children.values():
            if process.poll() is None:
                terminate_instance(process)


def main():
    roots = worker_roots()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', choices=roots)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--fast-mod', type=Path)
    parser.add_argument('--speed', type=float, default=8.0, help='animation multiplier with SuperFastMode')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--recover-speed', type=float,
                        help='restart a single stalled seed at a different animation speed, then pause')
    parser.add_argument('--child', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print('ready', flush=True)
        live_child(args.child)
        return
    if args.resume:
        report = args.resume.resolve()
        state = read_json(report)
        root = roots[state['character']]
        if state.get('phase') == 'complete':
            print(f'Already complete: {report}', flush=True)
            return
        if args.recover_speed is not None and (
            state.get('workers', 1) > 1 or not 1 <= args.recover_speed <= state.get('animation_speed', 1)
        ):
            parser.error('recovery speed must be at most the original speed and target a single shard')
    else:
        from headless_reward_fleet import evaluation_panel

        if (not args.character or not args.checkpoint or not args.checkpoint.is_file()
                or not 1 <= args.games <= 100 or not 0 <= args.offset <= 100 - args.games or not 1 <= args.speed <= 10
                or not 1 <= args.workers <= min(4, args.games) or args.recover_speed is not None
                or (args.fast_mod and not args.fast_mod.is_file())):
            parser.error('need a character, checkpoint, and a valid range within the 100 held-out seeds')
        root = roots[args.character]
        config = read_json(root / 'project.json')['initial_experiment']
        seeds = evaluation_panel(root, config, args.games + args.offset)[args.offset:]
        directory = root / 'reports' / f'headless_live_{datetime.now():%Y%m%d_%H%M%S_%f}'
        report = directory / 'summary.json'
        state = {
            'character': args.character, 'backend': 'CommunicationMod', 'ascension': config['ascension'],
            'final_act': config['act4_heart'], 'checkpoint': str(args.checkpoint.resolve()),
            'checkpoint_sha256': checkpoint_digest(args.checkpoint), 'seeds': seeds,
            'fast_mod': str(args.fast_mod.resolve()) if args.fast_mod else None,
            'fast_mod_sha256': checkpoint_digest(args.fast_mod) if args.fast_mod else None,
            'animation_speed': args.speed if args.fast_mod else 1,
            'projection': 'native-v3-visible', 'episodes': [], 'phase': 'starting',
        }
        if args.workers > 1:
            state['workers'] = args.workers
        atomic_json(report, state)

    identifier = report.parent.name if not report.parent.name.startswith('shard_') else (
        f'{report.parent.parent.name}_{report.parent.name}'
    )
    with ProjectLock(report.with_name('evaluation.lock')):
        if state.get('workers', 1) > 1:
            run_shards(report, state)
            print(f'Finished: {report}', flush=True)
            return
        fast_mod = Path(state['fast_mod']) if state['fast_mod'] else None
        if fast_mod and state.get('fast_mod_sha256') and checkpoint_digest(fast_mod) != state['fast_mod_sha256']:
            raise ValueError('The animation mod changed since this evaluation was prepared')
        target = root / 'runtime/headless-live' / identifier
        child = [str(python_executable(root)), '-u', str(Path(__file__).resolve()), '--child', str(report)]
        speed = args.recover_speed if args.recover_speed is not None else state.get('animation_speed', 8 if fast_mod else 1)
        effective_mod = fast_mod if args.recover_speed != 1 else None
        game, launcher, environment = setup_runtime(root, target, child, effective_mod, speed)
        environment['SPIRE_LIVE_ANIMATION_SPEED'] = str(speed)
        environment['SPIRE_LIVE_RECOVER_ONE'] = '1' if args.recover_speed is not None else '0'
        if args.resume:
            # A crashed run can leave its current seed in the isolated game's save directory.
            # Move those saves aside before replaying the first uncommitted seed.
            saves = game / 'saves'
            if saves.is_dir():
                saves.rename(game / f'saves_before_resume_{datetime.now():%Y%m%d_%H%M%S_%f}')
        started = time.time()
        printed = len(state['episodes'])
        print(f'Live report: {report}', flush=True)
        with report.with_name('game.log').open('a', encoding='utf-8') as log:
            process = subprocess.Popen(launcher, cwd=game, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                while True:
                    status = read_json(report)
                    count = len(status.get('episodes', []))
                    if count > printed:
                        print(f'{count}/{len(state["seeds"])}: {json.dumps(status["metrics"])}', flush=True)
                        printed = count
                    if status.get('phase') == 'complete' or (
                        args.recover_speed is not None and status.get('phase') == 'paused' and count > len(state['episodes'])
                    ):
                        break
                    if status.get('phase') == 'failed' and status.get('heartbeat_at', 0) >= started:
                        raise RuntimeError(status['error'])
                    if process.poll() is not None:
                        raise RuntimeError(f'Isolated game exited before completion (code {process.returncode})')
                    if time.time() - max(status.get('heartbeat_at', 0), started) > 120:
                        raise RuntimeError('CommunicationMod missed its 120-second heartbeat')
                    time.sleep(1)
            except Exception as error:
                atomic_json(report, {**read_json(report), 'phase': 'failed', 'error': str(error)})
                raise
            finally:
                terminate_instance(process)
    print(f'Finished: {report}', flush=True)


if __name__ == '__main__':
    main()
