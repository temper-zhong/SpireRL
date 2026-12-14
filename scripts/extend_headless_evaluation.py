"""Extend a running reward experiment's final fixed-seed evaluation."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from headless_reward_fleet import PAIRED, ROOT, compare_episodes, evaluation_panel, read_json, simulator, summarize, worker_roots
from headless_reward_ab import evaluate, make_trainer
from supervisor import ProjectLock, atomic_json


def extend(directory, output, name, spec, games):
    character = spec['character']
    root = worker_roots()[character]
    config = read_json(root / 'project.json')['initial_experiment']
    os.environ['SPIRE_CHARACTER'] = character
    source = read_json(directory / name / 'result.json')
    multiselect_guard = read_json(directory / 'manifest.json').get('multiselect_guard', False)
    checkpoint = directory / name / 'policy.pt'
    expected_update = source['training']['end_updates']
    seeds = evaluation_panel(root, config, games)
    if max(seeds) >= spec['seed']:
        raise ValueError(f'{name}: evaluation seeds must precede this run’s training seed stream')
    native = simulator()
    trainer = make_trainer(native, checkpoint, character=character)
    if trainer.total_updates != expected_update:
        raise RuntimeError(f'{name}: checkpoint differs from the original evaluation')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    episodes_path = output / f'{name}_episodes.json'
    state_path = output / f'{name}_progress.json'
    saved = read_json(episodes_path)
    if saved and saved['checkpoint_sha256'] != digest:
        raise RuntimeError(f'{name}: checkpoint changed since the extended evaluation started')
    episodes = saved.get('episodes', source['episodes'])
    if [episode['seed'] for episode in episodes] != seeds[:len(episodes)]:
        raise RuntimeError(f'{name}: existing evaluation is not the requested fixed-seed prefix')

    def publish(phase):
        atomic_json(state_path, {'phase': phase, 'character': character, 'arm': spec['arm'],
                                 'eval_done': len(episodes), 'eval_target': games,
                                 'source_update': expected_update, 'metrics': summarize(episodes),
                                 'heartbeat_at': time.time()})

    publish('evaluating')
    for offset in range(len(episodes), games, 128):
        episodes.extend(evaluate(native, config, trainer, seeds[offset:offset + 128],
                                 multiselect_guard=multiselect_guard))
        atomic_json(episodes_path, {'checkpoint_sha256': digest, 'episodes': episodes})
        publish('evaluating')
    publish('complete')


def run(directory, output, arms, games):
    workers = {}
    done = set()
    while len(done) < len(arms):
        for name in arms.keys() - done:
            state_path = output / f'{name}_progress.json'
            if name in workers:
                code = workers[name].poll()
                if code is None:
                    continue
                if code:
                    state = read_json(state_path)
                    atomic_json(state_path, {**state, 'phase': 'failed', 'exit_code': code})
                done.add(name)
                continue
            if read_json(state_path).get('phase') == 'complete':
                done.add(name)
                continue
            source_state = read_json(directory / name / 'progress.json')
            if source_state.get('phase') == 'failed':
                atomic_json(state_path, {'phase': 'failed', 'error': 'Source training failed'})
                done.add(name)
            elif source_state.get('phase') == 'complete':
                with (output / f'{name}.log').open('a', encoding='utf-8') as log:
                    workers[name] = subprocess.Popen(
                        [sys.executable, '-X', 'faulthandler', '-u', str(Path(__file__)),
                         str(directory), '--games', str(games), '--arm', name],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
        progress = {name: read_json(output / f'{name}_progress.json',
                                    default={'phase': 'waiting_for_training', 'eval_target': games})
                    for name in arms}
        comparisons = {}
        for character in sorted(PAIRED):
            a, b = f'{character}_A', f'{character}_B'
            if all(progress[name].get('phase') == 'complete' for name in (a, b)):
                comparisons[character] = compare_episodes(character, *[
                    read_json(output / f'{name}_episodes.json')['episodes'] for name in (a, b)
                ])
        atomic_json(output / 'summary.json', {'eval_games': games, 'arms': progress,
                                              'comparisons': comparisons})
        if len(done) < len(arms):
            time.sleep(15)
    if any(state['phase'] != 'complete' for state in progress.values()):
        raise SystemExit(f'An evaluation failed. See {output}')
    print(f'Completed: {output / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--games', type=int, default=10000)
    parser.add_argument('--arm')
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.relative_to(ROOT / 'reports')
    manifest = read_json(directory / 'manifest.json')
    arms = {name: spec for name, spec in manifest['arms'].items() if spec['character'] in PAIRED}
    expected = {f'{character}_{arm}' for character in PAIRED for arm in ('A', 'B')}
    if arms.keys() != expected or args.games <= manifest['eval_games']:
        parser.error('Expected four A/B arms and an evaluation size larger than the original panel')
    output = directory / f'evaluation_{args.games}'
    output.mkdir(exist_ok=True)
    if args.arm:
        extend(directory, output, args.arm, arms[args.arm], args.games)
    else:
        with ProjectLock(output / 'evaluation.lock'):
            print(f'Report: {output / "summary.json"}', flush=True)
            run(directory, output, arms, args.games)


if __name__ == '__main__':
    main()
