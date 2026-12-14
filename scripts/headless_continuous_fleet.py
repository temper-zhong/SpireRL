"""Run independent headless PPO arms continuously and publish completed milestones."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from headless_reward_ab import ROOT, evaluate, read_json, save_checkpoint, simulator, summarize, train_branch, worker_roots
from headless_reward_fleet import COUNT_FIELDS, PAIRED, compare_episodes, evaluation_panel
from headless import NUM_ENVS, make_trainer
from seed_history import read_records
from supervisor import ProjectLock, atomic_json

MILESTONE_GAMES = 50_000
EVAL_GAMES = 10_000
UNPAIRED_EVAL_GAMES = 1_000
SEED_BASE = 1 << 40
SEEDS_PER_MILESTONE = 1 << 28
SEEDS_PER_CHARACTER = 1 << 52


def stage_dir(directory, name, index):
    return directory / name / f'{index:06d}'


def final_target(manifest, name):
    return manifest.get('final_attempt_targets', {}).get(name)


def milestone_arms(manifest, index):
    names = []
    for name, spec in manifest['arms'].items():
        cap = final_target(manifest, name)
        prior_target = spec['initial_counts']['attempted'] + (index - 1) * manifest['milestone_games']
        if cap is None or prior_target < cap:
            names.append(name)
    return names


def counts_after(prior, metrics):
    return {key: prior[key] + metrics[key] for key in COUNT_FIELDS}


def publish_progress(path, value):
    try:
        atomic_json(path, value)
    except PermissionError:
        print(f'Progress file temporarily unavailable: {path}', flush=True)


def persisted(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def train_forever(directory, name, *, continuous=False):
    manifest = read_json(directory / 'manifest.json')
    spec = manifest['arms'][name]
    character = spec['character']
    role = worker_roots()[character]
    config = read_json(role / 'project.json')['initial_experiment']
    tuning = manifest.get('arm_options', {}).get(name, {})
    config.update(tuning)
    os.environ['SPIRE_CHARACTER'] = character
    native = simulator()
    target_root = directory / name
    arm_stop = target_root / 'stop'
    stopped = lambda: (directory / 'stop').exists() or arm_stop.exists()
    cap = None if continuous else final_target(manifest, name)
    stage_size = manifest['milestone_games']
    previous_counts = spec['initial_counts']
    previous_checkpoint = directory / spec['snapshot']
    previous_update = spec['initial_updates']

    with ProjectLock(target_root / 'worker.lock'):
        index = 1
        while (done := persisted(stage_dir(directory, name, index) / 'complete.json')):
            previous_counts = done['counts']
            previous_checkpoint = directory / done['checkpoint']
            previous_update = done['update']
            index += 1

        while not stopped() and (cap is None or previous_counts['attempted'] < cap):
            stage = stage_dir(directory, name, index)
            stage.mkdir(exist_ok=True)
            target = spec['initial_counts']['attempted'] + index * stage_size
            if cap is not None:
                target = min(target, cap)
            commit_file = stage / 'checkpoint.json'
            commit = persisted(commit_file)

            if not commit or commit['counts']['attempted'] < target:
                resume_counts = commit['counts'] if commit else previous_counts
                resume_checkpoint = directory / commit['checkpoint'] if commit else previous_checkpoint
                resume_updates = commit['update'] if commit else previous_update
                histories = commit.get('histories', [])
                history_dir = stage / f'run_{uuid4().hex}'
                base = spec['seed_base'] + (index - 1) * SEEDS_PER_MILESTONE
                seed = max(
                    (row['seed'] + 1 for folder in stage.glob('run_*')
                     for row in read_records(folder / 'policy.seeds')),
                    default=base,
                )
                if seed + stage_size + 16 >= base + SEEDS_PER_MILESTONE:
                    raise RuntimeError(f'{name}: reserved seed range exhausted')
                slot = commit.get('slot', -1)

                def progress(metrics):
                    if metrics['start_updates'] != resume_updates:
                        raise RuntimeError(f'{name}: checkpoint update disagrees with its manifest')
                    counts = counts_after(resume_counts, metrics)
                    publish_progress(target_root / 'progress.json', {
                        'phase': 'training', 'character': character, 'arm': spec['arm'], 'reward': spec['reward'],
                        **counts, 'milestone': index, 'target_attempted': target,
                        'final_target_attempted': cap,
                        'completed_milestones': index - 1, 'milestone_attempted': counts['attempted'] - previous_counts['attempted'],
                        'end_updates': metrics['end_updates'], 'saved_attempted': commit.get('counts', resume_counts)['attempted'],
                        'heartbeat_at': time.time(), 'pid': os.getpid(),
                        **tuning,
                    })

                def checkpoint(trainer, metrics):
                    nonlocal slot, commit
                    candidate = (slot + 1) % 2
                    path = stage / f'policy_{candidate}.pt'
                    save_checkpoint(trainer, path)
                    record = {
                        'seed_history': (stage / metrics['seed_history']).relative_to(directory).as_posix(),
                        'episode_history': (stage / metrics['episode_history']).relative_to(directory).as_posix(),
                        'run_id': metrics['seed_run_id'], 'attempted': metrics['attempted'],
                        **tuning,
                    }
                    state = {
                        'counts': counts_after(resume_counts, metrics), 'update': trainer.total_updates,
                        'checkpoint': path.relative_to(directory).as_posix(), 'slot': candidate,
                        'histories': [*histories, record],
                    }
                    atomic_json(commit_file, state)
                    commit, slot = state, candidate

                games = target - resume_counts['attempted']
                num_envs = NUM_ENVS
                if target == cap:
                    # A vector step can finish every environment at once. Use one for the final few games.
                    if games < NUM_ENVS:
                        num_envs = 1
                    else:
                        games -= NUM_ENVS - 1
                trainer, _ = train_branch(
                    native, config, resume_checkpoint, stage / 'policy.pt', spec['reward'], seed,
                    games=games, num_envs=num_envs, multiselect_guard=True, history_dir=history_dir,
                    publish=progress, commit_checkpoint=checkpoint, stop_requested=stopped,
                    learning_rate=tuning.get('learning_rate'),
                )
                del trainer

            if commit['counts']['attempted'] >= target:
                record = {
                    **commit, 'phase': 'complete', 'milestone': index, 'previous_counts': previous_counts,
                    'target_attempted': target, 'completed_at': time.time(),
                    'checkpoint_sha256': hashlib.sha256((directory / commit['checkpoint']).read_bytes()).hexdigest(),
                }
                atomic_json(stage / 'complete.json', record)
                previous_counts = record['counts']
                previous_checkpoint = directory / record['checkpoint']
                previous_update = record['update']
                index += 1
        reached_target = cap is not None and previous_counts['attempted'] >= cap
        saved = {} if reached_target else persisted(stage_dir(directory, name, index) / 'checkpoint.json')
        counts = saved.get('counts', previous_counts)
        state = {
            'phase': 'complete' if reached_target else 'stopped', 'character': character,
            'arm': spec['arm'], 'reward': spec['reward'], **counts, 'saved_attempted': counts['attempted'],
            'completed_milestones': index - 1, 'final_target_attempted': cap, 'pid': os.getpid(),
            'end_updates': saved.get('update', previous_update), 'heartbeat_at': time.time(),
            'checkpoint': saved.get('checkpoint', previous_checkpoint.relative_to(directory).as_posix()),
            **tuning,
        }
        if reached_target:
            atomic_json(target_root / 'target_complete.json', state)
        publish_progress(target_root / 'progress.json', state)


def audit_arm(directory, record):
    totals = {'attempted': 0, 'completed': 0, 'truncated': 0, 'wins': 0}
    seeds = set()
    for history in record['histories']:
        starts = list(read_records(directory / history['seed_history']))
        finished = list(read_records(directory / history['episode_history']))[:history['attempted']]
        started_seeds = {row['seed'] for row in starts}
        terminal_seeds = {row['seed'] for row in finished}
        if (len(finished) != history['attempted'] or len(terminal_seeds) != len(finished)
                or len(started_seeds) != len(starts) or not terminal_seeds <= started_seeds or started_seeds & seeds
                or any(row['run_id'] != history['run_id'] for row in starts + finished)):
            raise RuntimeError('Milestone seed records disagree with the saved checkpoint')
        seeds.update(started_seeds)
        totals['attempted'] += len(finished)
        truncated = sum(row['truncated'] for row in finished)
        totals['completed'] += len(finished) - truncated
        totals['truncated'] += truncated
        totals['wins'] += sum(row['won'] for row in finished)
    for key, total in totals.items():
        if total != record['counts'][key] - record['previous_counts'][key]:
            raise RuntimeError(f'Milestone totals disagree for {key}')
    if hashlib.sha256((directory / record['checkpoint']).read_bytes()).hexdigest() != record['checkpoint_sha256']:
        raise RuntimeError('Milestone checkpoint was modified')
    return totals


def evaluate_snapshot(native, directory, manifest, name, checkpoint, target):
    character = manifest['arms'][name]['character']
    role = worker_roots()[character]
    config = read_json(role / 'project.json')['initial_experiment']
    config.update(manifest.get('arm_options', {}).get(name, {}))
    limit = config.get('fixed_discard_adjustment_limit')
    count = manifest['eval_games'] if character in PAIRED else manifest.get('unpaired_eval_games', UNPAIRED_EVAL_GAMES)
    seeds = evaluation_panel(role, config, count)
    data_file = target / f'{name}.json'
    previous = read_json(data_file)
    if previous and (previous['checkpoint_sha256'] != checkpoint['checkpoint_sha256']
                     or previous.get('fixed_discard_adjustment_limit') != limit):
        raise RuntimeError(f'{name}: partial evaluation used a different checkpoint or discard limit')
    episodes = previous.get('episodes', [])
    if [row['seed'] for row in episodes] != seeds[:len(episodes)]:
        raise RuntimeError(f'{name}: incomplete evaluation used a different seed panel')
    if len(episodes) == count:
        return episodes
    os.environ['SPIRE_CHARACTER'] = character
    trainer = make_trainer(native, directory / checkpoint['checkpoint'], character=character)
    if trainer.total_updates != checkpoint['update']:
        raise RuntimeError(f'{name}: evaluation checkpoint has the wrong update number')
    for start in range(len(episodes), len(seeds), 128):
        if (directory / 'stop').exists():
            return None
        episodes.extend(evaluate(native, config, trainer, seeds[start:start + 128], multiselect_guard=True))
        atomic_json(data_file, {
            'checkpoint_sha256': checkpoint['checkpoint_sha256'], 'fixed_discard_adjustment_limit': limit,
            'episodes': episodes, 'metrics': summarize(episodes),
        })
    return episodes


def evaluate_milestone(directory, index):
    manifest = read_json(directory / 'manifest.json')
    baseline = directory / 'milestones' / 'baseline_evaluation'
    if index == 1 and not (baseline / 'summary.json').is_file():
        evaluate_milestone(directory, 0)
    if index:
        target = directory / 'milestones' / f'{index:06d}_evaluation'
        names = milestone_arms(manifest, index)
    else:
        target = baseline
        names = [name for name, spec in manifest['arms'].items() if spec['character'] not in PAIRED]
    target.mkdir(exist_ok=True)
    with ProjectLock(target / 'evaluation.lock'):
        native = simulator()
        evaluations = {}
        for name in names:
            if index:
                checkpoint = read_json(stage_dir(directory, name, index) / 'complete.json')
            else:
                spec = manifest['arms'][name]
                checkpoint = {
                    'checkpoint': spec['snapshot'], 'update': spec['initial_updates'],
                    'checkpoint_sha256': hashlib.sha256((directory / spec['snapshot']).read_bytes()).hexdigest(),
                }
            episodes = evaluate_snapshot(native, directory, manifest, name, checkpoint, target)
            if episodes is None:
                return
            evaluations[name] = episodes
        comparisons = {
            character: compare_episodes(character, evaluations[f'{character}_A'], evaluations[f'{character}_B'])
            for character in sorted(PAIRED) if all(f'{character}_{arm}' in evaluations for arm in ('A', 'B'))
        }
        atomic_json(target / 'summary.json', {
            'phase': 'complete', 'milestone': index, 'eval_games_per_arm': manifest['eval_games'],
            'arm_metrics': {name: summarize(episodes) for name, episodes in evaluations.items()},
            'comparisons': comparisons,
        })


def run(directory, *, evaluate_completed_milestones=True):
    manifest = read_json(directory / 'manifest.json')
    jobs = {}
    retry = {}
    milestone_dir = directory / 'milestones'
    next_milestone = 1
    next_eval = 1
    evaluator = None
    evaluation_retry = 0
    script = str(Path(__file__).resolve())

    def start(args, log):
        with log.open('a', encoding='utf-8') as stream:
            return subprocess.Popen(
                [sys.executable, '-X', 'utf8', '-u', script, '--directory', str(directory), *args],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )

    while True:
        stopped = (directory / 'stop').exists()
        now = time.time()
        audit_error = None
        reached_targets = {}
        for name in manifest['arms']:
            cap = final_target(manifest, name)
            if cap is not None:
                done = read_json(directory / name / 'target_complete.json')
                if done.get('final_target_attempted') == cap and done['attempted'] >= cap:
                    reached_targets[name] = done
            process = jobs.get(name)
            if process is not None and process.poll() is not None:
                retry[name] = now + 10
                del jobs[name]
            arm_stopped = (directory / name / 'stop').exists()
            if not stopped and not arm_stopped and name not in reached_targets and name not in jobs and now >= retry.get(name, 0):
                jobs[name] = start(['--worker', name], directory / name / 'worker.log')

        while (milestone_dir / f'{next_milestone:06d}.json').is_file():
            next_milestone += 1
        active_arms = milestone_arms(manifest, next_milestone)
        finished = {name: read_json(stage_dir(directory, name, next_milestone) / 'complete.json')
                    for name in active_arms}
        if finished and all(finished.values()):
            try:
                arms = {
                    name: {**data, 'new_results': audit_arm(directory, data)} for name, data in finished.items()
                }
                atomic_json(milestone_dir / f'{next_milestone:06d}.json', {
                    'phase': 'complete', 'milestone': next_milestone, 'arms': arms, 'completed_at': time.time(),
                })
                next_milestone += 1
            except (OSError, ValueError, RuntimeError) as error:
                audit_error = str(error)

        while (milestone_dir / f'{next_eval:06d}_evaluation/summary.json').is_file():
            next_eval += 1
        if evaluator is not None and evaluator.poll() is not None:
            evaluation_retry = now + (30 if evaluator.returncode else 0)
            evaluator = None
        if (evaluate_completed_milestones and not stopped and next_eval < next_milestone
                and evaluator is None and now >= evaluation_retry):
            evaluator = start(['--evaluate', str(next_eval)], milestone_dir / 'evaluation.log')

        states = {name: read_json(directory / name / 'progress.json') for name in manifest['arms']}
        states.update(reached_targets)
        for name in manifest['arms']:
            if name not in jobs and name not in reached_targets and not stopped:
                if (directory / name / 'stop').exists():
                    states[name] = {**states[name], 'phase': 'stopped'}
                else:
                    states[name] = {**states[name], 'phase': 'retrying', 'retry_at': retry.get(name)}
        phase = 'training'
        if stopped and not jobs:
            phase = 'stopped'
        elif len(reached_targets) == len(manifest['arms']) and not jobs:
            evaluations_done = not evaluate_completed_milestones or next_eval >= next_milestone
            if not milestone_arms(manifest, next_milestone) and evaluations_done and evaluator is None:
                phase = 'complete'
            else:
                phase = 'evaluating'
        publish_progress(directory / 'summary.json', {
            'phase': phase,
            'arms': states, 'completed_milestones': next_milestone - 1, 'completed_evaluations': next_eval - 1,
            'milestone_games': manifest['milestone_games'], 'audit_error': audit_error,
            'heartbeat_at': now, 'pid': os.getpid(),
        })
        if phase == 'complete' or (phase == 'stopped' and evaluator is None):
            return
        time.sleep(5)


def prepare(source, *, silent_discard_adjustment_limit=None):
    source = source.resolve()
    source.relative_to(ROOT / 'reports')
    source_manifest = read_json(source / 'manifest.json')
    source_summary = read_json(source / 'summary.json')['arms']
    if len(source_manifest['arms']) != 6 or any(s['phase'] != 'complete' for s in source_summary.values()):
        raise ValueError('A completed six-arm source run is required')
    name = datetime.now().strftime('headless_continuous_%Y%m%d_%H%M%S_%f')
    directory = ROOT / 'reports' / name
    (directory / 'milestones').mkdir(parents=True)
    character_indices = {character: index for index, character in enumerate(worker_roots())}
    arms = {}
    for name, spec in source_manifest['arms'].items():
        destination = directory / name / 'start.pt'
        destination.parent.mkdir()
        shutil.copyfile(source / name / 'policy.pt', destination)
        arms[name] = {
            'character': spec['character'], 'arm': spec['arm'], 'reward': spec['reward'],
            'initial_counts': {key: source_summary[name][key] for key in COUNT_FIELDS},
            'initial_updates': source_summary[name]['end_updates'], 'snapshot': destination.relative_to(directory).as_posix(),
            'seed_base': SEED_BASE + character_indices[spec['character']] * SEEDS_PER_CHARACTER,
        }
    manifest = {
        'source': source.name, 'arms': arms, 'milestone_games': MILESTONE_GAMES, 'eval_games': EVAL_GAMES,
        'unpaired_eval_games': UNPAIRED_EVAL_GAMES,
        'multiselect_guard': True,
    }
    if silent_discard_adjustment_limit is not None:
        manifest['arm_options'] = {
            'THE_SILENT_A': {'fixed_discard_adjustment_limit': silent_discard_adjustment_limit},
        }
    atomic_json(directory / 'manifest.json', manifest)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--silent-discard-adjustment-limit', type=int,
                        help='fixed-discard adjustment budget for Silent A in a new continuous run')
    parser.add_argument('--worker')
    parser.add_argument('--continuous', action='store_true',
                        help='continue training past final_attempt_targets until stopped')
    parser.add_argument('--evaluate', type=int, help='evaluate a milestone, or 0 for unpaired starting checkpoints')
    args = parser.parse_args()
    if args.continuous and not args.worker:
        parser.error('--continuous requires --worker')
    if args.worker or args.evaluate is not None:
        if not args.directory:
            parser.error('workers require their experiment directory')
        directory = args.directory.resolve()
        if args.worker:
            train_forever(directory, args.worker, continuous=args.continuous)
        else:
            evaluate_milestone(directory, args.evaluate)
        return
    if (args.source is None) == (args.directory is None):
        parser.error('supply a completed source or an existing continuous directory')
    if args.silent_discard_adjustment_limit is not None and (
        args.source is None or args.silent_discard_adjustment_limit < 1
    ):
        parser.error('the Silent discard adjustment limit requires --source and a positive integer')
    with ProjectLock(ROOT / 'reports' / 'headless_continuous.lock'):
        directory = (prepare(args.source, silent_discard_adjustment_limit=args.silent_discard_adjustment_limit)
                     if args.source else args.directory.resolve())
        directory.relative_to(ROOT / 'reports')
        print(f'Report: {directory}', flush=True)
        run(directory)


if __name__ == '__main__':
    main()
