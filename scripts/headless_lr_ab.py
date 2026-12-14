"""Compare Defect learning rates against a completed baseline-reward segment."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import torch

from headless_reward_ab import NUM_ENVS, ROOT, evaluate, read_json, simulator, summarize, train_branch, worker_roots
from headless_reward_fleet import COUNT_FIELDS, compare_episodes
from supervisor import ProjectLock, atomic_json

ARM = 'DEFECT_A'
METRICS = ('update', 'decisions', 'lr', 'approx_kl', 'clip_fraction', 'early_stop', 'vf_loss', 'normalized_entropy')


def prepare(source, learning_rates):
    spec = read_json(source / 'manifest.json')['arms'][ARM]
    baseline = read_json(source / ARM / 'result.json')
    snapshot = (source / spec['snapshot']).read_bytes()
    digest = hashlib.sha256(snapshot).hexdigest()
    if digest != spec['checkpoint_sha256'] or spec['reward'] != 'baseline':
        raise ValueError('The baseline source must use the recorded snapshot and baseline reward')
    checkpoint = torch.load(source / spec['snapshot'], map_location='cpu', weights_only=True)
    baseline_lr = checkpoint['optimizer']['param_groups'][0]['lr']
    segment = baseline['segment']
    if checkpoint['total_updates'] != segment['start_updates'] or baseline_lr in learning_rates:
        raise ValueError('The source must use the recorded starting update and a separate baseline learning rate')
    episodes = baseline['episodes']
    if not episodes or len({row['seed'] for row in episodes}) != len(episodes):
        raise ValueError('The saved evaluation must contain one episode per seed')

    config = read_json(worker_roots()[spec['character']] / 'project.json')['initial_experiment']
    directory = ROOT / 'reports' / f'headless_lr_ab_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directory.mkdir()
    (directory / 'start.pt').write_bytes(snapshot)
    atomic_json(directory / 'baseline.json', baseline)
    manifest = {
        'source': str(source.relative_to(ROOT)), 'source_arm': ARM, 'config': config,
        'checkpoint_sha256': digest, 'reward': spec['reward'], 'training_seed': spec['seed'],
        'decision_budget': segment['decisions'], 'num_envs': NUM_ENVS,
        'start_updates': segment['start_updates'], 'end_updates': segment['end_updates'],
        'multiselect_guard': segment['multiselect_guard'], 'evaluation_games': len(episodes),
        'baseline': {'learning_rate': baseline_lr, 'evaluation': summarize(episodes)},
        'arms': {f'lr_{rate}': rate for rate in learning_rates},
    }
    atomic_json(directory / 'manifest.json', manifest)
    return directory, manifest


def worker(directory, name):
    manifest = read_json(directory / 'manifest.json')
    baseline = read_json(directory / 'baseline.json')['episodes']
    seeds = [row['seed'] for row in baseline]
    rate = manifest['arms'][name]
    config = manifest['config']
    os.environ['SPIRE_CHARACTER'] = config['character']
    target = directory / name
    state = {'learning_rate': rate, 'phase': 'training', 'pid': os.getpid(),
             'goal_decisions': manifest['decision_budget'], 'eval_target': len(seeds)}

    def publish(values):
        state.update(values, heartbeat_at=time.time())
        atomic_json(target / 'progress.json', state)

    with ProjectLock(target / 'worker.lock'):
        try:
            native = simulator()
            diagnostics = []
            with (target / 'training.csv').open('x', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=METRICS, extrasaction='ignore')
                writer.writeheader()

                def on_update(stats):
                    if stats['lr'] != rate:
                        raise RuntimeError('The optimizer used a different learning rate')
                    diagnostics.append(stats)
                    writer.writerow(stats)
                    handle.flush()

                trainer, training = train_branch(
                    native, config, directory / 'start.pt', target / 'policy.pt', manifest['reward'],
                    manifest['training_seed'], decision_budget=manifest['decision_budget'], learning_rate=rate,
                    num_envs=manifest['num_envs'], multiselect_guard=manifest['multiselect_guard'],
                    publish=publish, on_update=on_update,
                )
            if (training['decisions'], training['start_updates'], training['end_updates']) != (
                manifest['decision_budget'], manifest['start_updates'], manifest['end_updates'],
            ):
                raise RuntimeError('The completed segment does not match the baseline budget and updates')
            training.update(early_stops=sum(item['early_stop'] for item in diagnostics),
                            median_approx_kl=statistics.median(item['approx_kl'] for item in diagnostics))
            episodes = []
            for offset in range(0, len(seeds), 128):
                publish({**training, 'phase': 'evaluating', 'eval_done': offset})
                episodes.extend(evaluate(native, config, trainer, seeds[offset:offset + 128],
                                         multiselect_guard=manifest['multiselect_guard']))
            comparison = compare_episodes(config['character'], baseline, episodes)
            comparison['B_minus_A_act2_count'] = comparison['B']['act2_reached'] - comparison['A']['act2_reached']
            result = {'learning_rate': rate, 'training': training, 'evaluation': comparison['B'],
                      'comparison_to_baseline': comparison}
            atomic_json(target / 'result.json', {**result, 'episodes': episodes})
            publish({**result, 'phase': 'complete', 'eval_done': len(episodes)})
        except Exception as error:
            publish({'phase': 'failed', 'error': str(error)})
            raise


def run(source, learning_rates):
    directory, manifest = prepare(source, learning_rates)
    print(f'Report: {directory}', flush=True)
    workers = {}
    for name in manifest['arms']:
        target = directory / name
        target.mkdir()
        with (target / 'worker.log').open('w', encoding='utf-8') as log:
            workers[name] = subprocess.Popen(
                [sys.executable, '-B', '-X', 'faulthandler', str(Path(__file__)), str(directory), '--worker', name],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
    while True:
        states = {}
        for name, process in workers.items():
            state = read_json(directory / name / 'progress.json', {'phase': 'starting'})
            code = process.poll()
            if code is not None and (code or state['phase'] != 'complete'):
                state.update(phase='failed', exit_code=code)
            states[name] = state
        atomic_json(directory / 'summary.json', {'baseline': manifest['baseline'], 'arms': states})
        if all(process.returncode is not None for process in workers.values()):
            if any(state['phase'] != 'complete' for state in states.values()):
                raise SystemExit(f'An arm failed. See {directory}')
            print(f'Completed: {directory / "summary.json"}', flush=True)
            return
        time.sleep(4)


def extend_to_attempts(source, target_attempts):
    from headless_continuous_fleet import MILESTONE_GAMES, SEED_BASE, run as run_continuous

    experiment = read_json(source / 'manifest.json')
    rates = experiment['arms']
    directory = source / f'to_{target_attempts}_games'
    manifest_path = directory / 'manifest.json'
    targets = dict.fromkeys(rates, target_attempts)
    print(f'Continuation: {directory}', flush=True)
    with ProjectLock(directory / 'coordinator.lock'):
        if not manifest_path.exists():
            while True:
                states = read_json(source / 'summary.json').get('arms', {})
                pending = {}
                for name, rate in rates.items():
                    state = states.get(name, {})
                    ready = (state.get('decisions') == experiment['decision_budget']
                             and state.get('end_updates') == experiment['end_updates']
                             and state.get('phase') in ('evaluating', 'complete', 'failed'))
                    if not ready:
                        if state.get('phase') == 'failed':
                            raise RuntimeError(f'{name} failed before saving the equal-budget checkpoint')
                        pending[name] = {'learning_rate': rate, 'attempted': state.get('attempted', 0),
                                         'final_target_attempted': target_attempts,
                                         'phase': 'waiting_for_equal_budget_checkpoint'}
                if not pending:
                    break
                atomic_json(directory / 'summary.json', {
                    'phase': 'waiting_for_equal_budget_checkpoints', 'arms': pending,
                    'final_attempt_targets': targets, 'heartbeat_at': time.time(),
                })
                time.sleep(5)

            arms = {}
            for name, rate in rates.items():
                state = states[name]
                counts = {key: state[key] for key in COUNT_FIELDS}
                if counts['attempted'] > target_attempts:
                    raise ValueError(f'{name} already exceeds its target')
                checkpoint = source / name / 'policy.pt'
                data = torch.load(checkpoint, weights_only=True, map_location='cpu')
                if (data['total_updates'] != state['end_updates']
                        or any(group['lr'] != rate for group in data['optimizer']['param_groups'])):
                    raise RuntimeError(f'{name} checkpoint update or learning rate does not match its run')
                snapshot = directory / name / 'start.pt'
                snapshot.parent.mkdir(exist_ok=True)
                shutil.copyfile(checkpoint, snapshot)
                arms[name] = {
                    'character': experiment['config']['character'], 'arm': name, 'reward': experiment['reward'],
                    'initial_counts': counts, 'initial_updates': state['end_updates'],
                    'snapshot': snapshot.relative_to(directory).as_posix(), 'seed_base': 2 * SEED_BASE,
                }
            atomic_json(manifest_path, {
                'source': source.name, 'arms': arms, 'milestone_games': MILESTONE_GAMES,
                'final_attempt_targets': targets, 'arm_options': {
                    name: {'learning_rate': rate} for name, rate in rates.items()
                },
            })
        run_continuous(directory, evaluate_completed_milestones=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('learning_rates', type=float, nargs='*')
    parser.add_argument('--worker')
    parser.add_argument('--extend-to-attempts', type=int,
                        help='stop each arm at this many attempts from the start of the learning-rate run')
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.relative_to(ROOT / 'reports')
    if args.extend_to_attempts is not None:
        if args.extend_to_attempts < 1 or args.worker or args.learning_rates:
            parser.error('extension requires only an existing experiment directory and a positive attempt target')
        extend_to_attempts(directory, args.extend_to_attempts)
        return
    if args.worker:
        worker(directory, args.worker)
        return
    rates = args.learning_rates
    if not rates or len(set(rates)) != len(rates) or any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        parser.error('provide distinct positive finite learning rates')
    run(directory, rates)


if __name__ == '__main__':
    main()
