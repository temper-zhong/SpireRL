"""Extend the completed v3 pilot to a total per-role budget, with resumable workers."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from seed_history import SeedHistory, read_records
from supervisor import ProjectLock, atomic_json, read_json


REPORT = ROOT / 'reports/search_training_v3'
ROLES = ('WATCHER', 'DEFECT')
SLOTS = 16


def worker(folder, role, manifest, *, v4=False, v5=False, turn_end=None, run_id=None, verify_at=None):
    import numpy as np
    import torch
    from headless import TRANSFORMER, TACTICAL, STS1_V5, simulator, make_trainer, update_ppo, check_policy, save_checkpoint
    from scripts.headless_search_fleet import SearchTeacher, count_episodes, publish_progress
    from scripts.train_v3 import digest, PPO, HORIZON, TEACHER
    from spirerl.accelerated import GraphActor, configure
    from spirerl.outcomes import DelayedGraph, train_delayed
    from spirerl.pipeline import Pipeline
    from spirerl.rewards import baseline
    from spirerl.vector_outcomes import BudgetEnv

    root = folder.parent
    encoder = STS1_V5 if v5 else TACTICAL if v4 else TRANSFORMER
    modern = v4 or v5
    if manifest['encoder'] != encoder:
        raise ValueError('Worker does not match the experiment version')
    target = manifest['target']
    limit = target if turn_end is None else turn_end
    if not 0 < limit <= target:
        raise ValueError('Turn outside the training budget')
    n = manifest['num_envs']
    commit_file = folder / 'commit.json'
    saved = json.loads(commit_file.read_bytes()) if commit_file.exists() else {}
    if v5 and saved and saved.get('encoder') != STS1_V5:
        raise ValueError('Wrong V5 checkpoint')
    if modern:
        from spirerl.coaching import Coach, measure, panel, progress_reward
        first = manifest['training_seeds'][role]
        torch.manual_seed(manifest['initialization_seeds'][role])
        original = []
        pilot = dict(updates=0, decisions=0, teacher_examples=0, targets={}, delayed={})
        path = folder / saved['checkpoint'] if saved else folder / '.uninitialized'
        if not saved and path.exists():
            raise RuntimeError('New runs must start with random weights')
    else:
        source = Path(manifest['source']) / role
        pilot = json.loads((source.parent / 'summary.json').read_bytes())['lanes'][role]
        path = folder / saved['checkpoint'] if saved else source / 'policy.pt'
        original = json.loads((source / 'episodes.json').read_bytes())
        if (len(original) != pilot['games'] or [r['seed'] for r in read_records(source / 'starts')]
                != [r['seed'] for r in original] or pilot['games'] >= target):
            raise RuntimeError('Pilot seed history or budget mismatch')
        first = max(r['seed'] for r in original) + 1
    if (saved or not modern) and digest(path) != (saved or pilot)['sha256']:
        raise RuntimeError('Wrong checkpoint hash')
    session = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory = folder / 'sessions' / session
    native = simulator()
    torch.set_float32_matmul_precision('high')
    trainer = make_trainer(native, path, encoder=encoder, character=role,
                           device=manifest['device'], resume_training=True,
                           sts1_fixes=manifest.get('sts1_fixes', False))
    if trainer.total_updates != (saved or pilot)['updates']:
        raise RuntimeError('Wrong checkpoint update count')
    accelerated = manifest.get('accelerated', False)
    if accelerated:
        configure(trainer, manifest.get('batch_size', 128), manifest.get('graph_tokens', 144))
    if modern:
        trainer.n_epochs = manifest['epochs']
        trainer.batch_size = manifest['batch_size']
        trainer.kl_window = 512
    evaluations = saved.get('evaluations', [])
    settings = dict(bf16=accelerated, async_rollout=accelerated, batch_size=trainer.batch_size,
                    epochs=trainer.n_epochs, graph_tokens=getattr(trainer, 'graph_tokens', None))
    if modern:
        settings.update(action_regularization=True, batched_leaf_values=accelerated,
                        run_id=run_id, turn_end=limit, verify_at=verify_at)
    counts = Counter(saved['counts']) if saved else count_episodes(original)
    if not saved:
        if modern:
            counts.update(dict.fromkeys(('games', 'floors', 'wins', 'act2', 'act3', 'truncated'), 0))
        counts.update(decisions=pilot['decisions'], seed_starts=len(original),
                      distill_examples=pilot['teacher_examples'])
    history = saved.get('history', [])
    window = Counter(saved.get('window', {}))
    journals = saved.get('journals', {})
    targets = Counter((saved or pilot)['targets'])
    delayed = Counter((saved or pilot)['delayed'])
    last_saved = counts['games']
    initial_decisions = counts['decisions']
    start = time.monotonic()
    diagnostics = {}
    timings = {}

    def status(phase):
        elapsed = max(.001, time.monotonic() - start)
        extra = {}
        if modern:
            extra = dict(window=window, evaluations=evaluations, history=history,
                         games_s=(counts['games'] - initial_games) / elapsed,
                         aux_weights=trainer.value_head.weights.tolist())
        publish_progress(folder / 'progress.json', dict(
            phase=phase, pid=os.getpid(), character=role, encoder=encoder, heartbeat_at=time.time(), **extra,
            device=manifest['device'], target=target, saved=last_saved, updates=trainer.total_updates,
            counts=dict(counts), steps_s=round((counts['decisions'] - initial_decisions) / elapsed),
            targets=dict(targets), delayed=dict(delayed), diagnostics=diagnostics, timings_ms=timings,
            learner=settings, cuda_graph_ppo=getattr(trainer, '_gradient_graph', None) is not None))

    initial_games = counts['games']
    if counts['games'] >= limit:
        status('complete' if counts['games'] == target else 'queued')
        return
    status('starting')
    with (SeedHistory(directory / 'starts', role) as starts, SeedHistory(directory / 'episodes', role) as endings,
          (directory / 'updates.jsonl').open('x', encoding='utf-8') as log, ExitStack() as stack):
        previous_starts = counts['seed_starts'] if saved else 0
        previous_games = counts['games'] if saved else 0
        if not saved and original:
            starts.append([g['seed'] for g in original])
            endings.append_records(original)
        resume = saved.get('environment')
        seeds = resume['seeds'] if resume else list(range(first, first + n))
        env = BudgetEnv(native, role, seeds, limit - counts['games'], starts, resume, milestones=modern, v5=v5)
        actor = GraphActor(trainer, n, env.obs) if accelerated else trainer
        if accelerated:
            trainer.delayed_graph = DelayedGraph(trainer)
        check_policy(native, actor, env.obs)
        if counts['seed_starts'] != counts['games'] + int(env.live.sum()):
            raise RuntimeError('Unfinished games disagree with seed history')
        if modern:
            teacher = Coach(native, trainer, manifest['search'], actor)
            if v5:
                from spirerl.practice import FailurePractice
                teacher.practice = FailurePractice(native, role, first, manifest['practice'], saved.get('practice'))
            def evaluate_policy():
                status('evaluating')
                evaluations.append(panel(native, trainer, folder, role, counts['games'],
                                         manifest['evaluation_seeds'][role]))
            def evaluation_due(games):
                return (games == target or
                        (len(evaluations) == 1 and games >= manifest['first_eval']) or
                        games - evaluations[-1]['attempted'] >= manifest['eval_interval'])
            if not evaluations:
                evaluate_policy()
        else:
            teacher = SearchTeacher(native, trainer, baseline, {}, {**TEACHER, **manifest['search']}, rollout_policy=actor)
        teacher.native_env = env.raw
        for key in ('tick', 'next_slot', 'pending'):
            setattr(teacher, key, saved.get('teacher', {}).get(key, 0))
        def stop():
            return ((root / 'stop').exists() or (folder / 'stop').exists()
                    or (modern and (folder / 'recover.request').exists()))
        pipeline = stack.enter_context(Pipeline(env, actor, teacher, manifest.get('horizon', HORIZON),
                                                first, accelerated, reward=progress_reward if modern else None))
        atomic_json(directory / 'learner.json', dict(settings, starting_update=trainer.total_updates,
                                                    starting_counts=dict(counts), started_at=time.time()))
        start = time.monotonic()
        status('training')
        while True:
            tick = time.monotonic()
            data = pipeline.next(trainer, stop, before_evaluation=(
                (lambda result: evaluation_due(counts['games'] + len(result.episodes))) if modern else None))
            batch, episodes, released = data.batch, data.episodes, data.released
            delta = count_episodes(episodes)
            if modern:
                trainer.value_head.set_support(counts + delta)
                delta.update(measure(native, batch.observations, batch.action_masks, batch.actions))
            lag = trainer.total_updates - data.version
            np.random.seed((first + trainer.total_updates) % 2**32)
            ready = time.monotonic()
            stats = update_ppo(trainer, batch, **PPO)
            optimized = time.monotonic()
            late_loss = train_delayed(trainer, released)
            trained = time.monotonic()
            if modern:
                coached, distill_loss = data.teacher.teach_batch(batch)
                delta.update(coached)
                examples = coached['search_examples'] + coached['strategy_examples'] + coached['practice_examples']
                delta.update(steps=len(batch), optimizer_steps=stats['optimizer_steps'])
            else:
                examples, distill_loss = data.teacher.teach()
            targets.update(data.counters[0])
            delayed.update(data.counters[1])
            timings = {k: round(v * 1000, 2) for k, v in dict(
                wait=ready-tick, ppo=optimized-ready, delayed=trained-optimized,
                distill=time.monotonic()-trained, rollout=data.timings['rollout'],
                search=data.timings['search'], labels=data.timings['labels']).items()}
            endings.append_records([{k: g[k] for k in ('seed', 'act', 'floor', 'won', 'lost', 'truncated',
                                                       'steps', 'hp', 'slot')} for g in episodes])
            counts.update(delta)
            window.update(delta)
            counts.update(decisions=len(batch), distill_examples=examples)
            counts['seed_starts'] = previous_starts + data.starts
            if (counts['seed_starts'] != counts['games'] + data.live
                    or counts['games'] != previous_games + endings.total_records
                    or counts['seed_starts'] > limit or (data.done and counts['games'] != limit)):
                raise RuntimeError('Budget or journal mismatch')
            diagnostics = {k: float(stats[k]) for k in ('pg_loss', 'vf_loss', 'aux_loss', 'entropy', 'lr',
                           'early_stop', 'peak_choice_kl', 'clip_fraction', 'min_lr_scale')}
            diagnostics.update(delayed_loss=late_loss, delayed_rows=len(released[0]),
                               policy_lag=lag, optimizer_steps=stats['optimizer_steps'],
                               graph_batches=stats['graph_batches'], actor_fallbacks=data.timings['actor_fallbacks'],
                               distill_loss=distill_loss, distill_examples=examples)
            update = trainer.total_updates
            log.write(json.dumps(dict(update=update, games=counts['games'], decisions=len(batch),
                                      at=time.time(), timings_ms=timings, **diagnostics), allow_nan=False) + '\n')
            log.flush()
            milestone = window['games'] >= manifest.get('window_games', 500) or counts['games'] == target
            if milestone:
                history.append(dict(attempted=counts['games'], update=update, **window))
                window.clear()
            # If a stop arrived during learning, consume the single in-flight
            # rollout before closing journals. No new work is scheduled.
            stopping = stop() and pipeline.future is None
            evaluated = False
            if modern and evaluation_due(counts['games']) and (counts['games'] == target or not stop()):
                if pipeline.future is not None:
                    raise RuntimeError('Training must be idle during fixed-seed evaluation')
                evaluate_policy()
                evaluated = True
            if (not saved or session not in journals or update % 8 == 0 or milestone or stopping
                    or evaluated or data.done or update == verify_at):
                name = 'policy_1.pt' if saved.get('checkpoint') == 'policy_0.pt' else 'policy_0.pt'
                save_checkpoint(trainer, folder / name)
                journals[session] = dict(starts=data.starts, episodes=endings.total_records)
                saved = dict(checkpoint=name, sha256=digest(folder / name), updates=update, counts=counts,
                             targets=targets, delayed=delayed, environment=data.environment, history=history,
                             window=window, journals=journals,
                             learner=settings, teacher={k: getattr(data.teacher, k) for k in ('tick', 'next_slot', 'pending')})
                if modern:
                    saved.update(evaluations=evaluations, encoder=encoder)
                if v5:
                    saved['practice'] = data.teacher.practice_state
                atomic_json(commit_file, saved)
                last_saved = counts['games']
            status('complete' if counts['games'] == target else 'stopped' if stopping else
                   'queued' if data.done else 'training')
            if stopping or data.done:
                break


def supervise(source, target, device):
    path = REPORT / 'manifest.json'
    if not path.exists():
        if source is None:
            raise ValueError('First launch requires a completed v3 pilot')
        pilot = json.loads((source / 'summary.json').read_bytes())
        if (pilot['phase'] != 'complete' or pilot['encoder'] != 'structured-v3' or
                pilot['initialization'] != 'random' or set(pilot['roles']) != set(ROLES)
                or not pilot['games_per_role'] < target < 2**26):
            raise ValueError('Invalid pilot or target')
        atomic_json(path, dict(source=str(source.resolve()), target=target, roles=ROLES, device=device,
                               accelerated=device == 'cuda',
                               encoder=pilot['encoder'], pilot_games=pilot['games_per_role'],
                               shared_games=pilot['shared_per_role'], num_envs=SLOTS, horizon=pilot['horizon'],
                               search=dict(teacher_interval=4, teacher_batch_size=4)))
    manifest = json.loads(path.read_bytes())
    if (manifest['target'] != target or manifest['device'] != device or
            source is not None and Path(manifest['source']) != source.resolve()):
        raise RuntimeError('Existing v3 run uses a different source, budget or device')
    run_workers(REPORT, target, Path(__file__).resolve())


def run_workers(report, target, script, extra_args=()):
    processes = {}
    failures = Counter()
    launched = {}
    while True:
        finished = 0
        for role in ROLES:
            folder = report / role
            folder.mkdir(exist_ok=True)
            child = processes.get(role)
            if child and child.poll() is None:
                continue
            commit = read_json(folder / 'commit.json')
            if child:
                if commit.get('updates', 0) > launched[role]:
                    failures[role] = 0
                failures[role] += int(bool(child.returncode))
                processes.pop(role)
            try:
                with ProjectLock(folder / 'worker.lock'):
                    pass
            except RuntimeError:
                continue
            if (commit.get('counts', {}).get('games') == target or
                    (report / 'stop').exists() or (folder / 'stop').exists() or failures[role] >= 3):
                finished += 1
                continue
            launched[role] = commit.get('updates', 0)
            with (folder / 'worker.log').open('a', encoding='utf-8') as log:
                processes[role] = subprocess.Popen(
                    [sys.executable, '-B', '-X', 'utf8', '-u', str(script), '--worker', role, *extra_args],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
        if finished == len(ROLES):
            return
        time.sleep(4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--target', type=int, default=50_000)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--worker', choices=ROLES)
    args = parser.parse_args()
    if args.worker:
        folder = REPORT / args.worker
        with ProjectLock(folder / 'worker.lock'):
            try:
                worker(folder, args.worker, json.loads((REPORT / 'manifest.json').read_bytes()))
            except BaseException as exc:
                path = folder / 'progress.json'
                atomic_json(path, {**read_json(path), 'phase': 'failed', 'error': str(exc)})
                raise
    else:
        with ProjectLock(REPORT / 'coordinator.lock'):
            supervise(args.source, args.target, args.device)
