"""Single-model STS1 pretraining. Four serial rollouts share one shuffled PPO update."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from headless import (
    ROOT,
    STS1_SHARED,
    check_policy,
    make_trainer,
    rollout,
    save_checkpoint,
    simulator,
    update_ppo,
)
from scripts.v4_rotation import FLAGS, GPU_LOCK, RESERVE, RETRIES, Progress, event, free_memory, stop_owned
from spirerl.role_support import CHARACTERS
from supervisor import ProjectLock, atomic_json, read_json

REPORT = ROOT / 'reports/shared_pretraining'
ROLES = CHARACTERS
NATIVE = dict(zip(ROLES, ('IRONCLAD', 'SILENT', 'DEFECT', 'WATCHER'), strict=True))


def configuration(per_role=2500, device='cuda', eval_games=64):
    if not 1 <= per_role <= 1_000_000 or not 1 <= eval_games <= 128 or device not in ('cpu', 'cuda'):
        raise ValueError('Invalid shared pretraining settings')
    return dict(
        revision=1,
        encoder=STS1_SHARED,
        roles=list(ROLES),
        initialization='random',
        per_role=per_role,
        target=per_role * len(ROLES),
        device=device,
        seed=61801,
        num_envs=16,
        horizon=128,
        batch_size=128,
        epochs=1,
        reward_scale=0.04,
        gamma=0.995,
        gae_lambda=0.95,
        strategic_lambda=0.99,
        kl_lr_target=0.01,
        ascension=0,
        final_act=False,
        eval_games=eval_games,
        stages=sorted({per_role, *range(500, per_role, 500)}),
        training_seeds={r: 1_400_000_000 + i * 100_000_000 for i, r in enumerate(ROLES)},
        evaluation_seeds={
            r: list(range(20_000_000 + i * 1_000_000, 20_000_000 + i * 1_000_000 + eval_games))
            for i, r in enumerate(ROLES)
        },
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_commit(root):
    path = root / 'commit.json'
    if not path.exists():
        if (root / 'shared.pt').exists() or any(root.glob('shared_*.pt')):
            raise RuntimeError('Shared checkpoint without a commit')
        return None
    c = json.loads(path.read_bytes())
    if (
        c['encoder'] != STS1_SHARED
        or c['checkpoint'] not in ('shared_0.pt', 'shared_1.pt')
        or digest(root / c['checkpoint']) != c['sha256']
    ):
        raise RuntimeError('Invalid shared checkpoint')
    return c


def publish_weights(root, checkpoint):
    """Export a stable path. The two alternating resume files are always replaced atomically."""
    import shutil

    tmp = root / 'shared.pt.next'
    shutil.copyfile(root / checkpoint, tmp)
    for retry in range(5):
        try:
            tmp.replace(root / 'shared.pt')
            return
        except PermissionError:
            if retry == 4:
                raise
            time.sleep(0.05 * (retry + 1))


class Starts:
    def __init__(self):
        self.seeds = []

    def append(self, seeds):
        self.seeds.extend(seeds)


def live_counts(env, total):
    if total['starts'] != total['games'] + int(env.live.sum()):
        raise RuntimeError('Started, finished and pending games disagree')
    return {**total, 'live': int(env.live.sum())}


def lane(native, cfg, role, stage, saved):
    from spirerl.vector_outcomes import BudgetEnv

    first = cfg['training_seeds'][role]
    size = cfg['num_envs']
    state = saved.get('environment')
    seeds = state['seeds'] if state else list(range(first, first + size))
    total = Counter(
        saved.get(
            'counts', dict(games=0, starts=0, floors=0, act2=0, act3=0, wins=0, truncated=0, decisions=0)
        )
    )
    env = BudgetEnv(native, role, seeds, stage - total['games'], Starts(), state, milestones=True, v5=True)
    if not (env.obs[:, native.OBS_LAYOUT['class'][0]] == native.CHARACTERS.index(NATIVE[role]) + 1).all():
        raise RuntimeError('Native character mismatch')
    live_counts(env, total)
    return env, total


def evaluate_all(root, cfg, native, trainer, milestone, status):
    from scripts.headless_reward_ab import evaluate, summarize

    rows, totals = {}, {}
    for role in ROLES:
        status('evaluating', role)
        options = dict(character=role, ascension=0, act4_heart=False)
        if role == 'THE_SILENT':
            options.update(fixed_discard_adjustment_limit=5)
        r = evaluate(native, options, trainer, cfg['evaluation_seeds'][role], multiselect_guard=True)
        if [x['seed'] for x in r] != cfg['evaluation_seeds'][role]:
            raise RuntimeError('Evaluation seed mismatch')
        totals[role] = dict(summarize(r), act3_reached=sum(x['act'] >= 3 for x in r))
        rows[role] = r
    panel = dict(per_role=milestone, updates=trainer.total_updates, results=totals)
    atomic_json(root / 'evaluations' / f'{milestone:08}.json', dict(panel, rows=rows))
    return panel


def train(root, cfg, token, *, max_updates=None):
    import numpy as np
    import torch
    from scripts.headless_search_fleet import count_episodes
    from scripts.train_v3 import merge
    from spirerl.accelerated import GraphActor, configure
    from spirerl.coaching import progress_reward
    from spirerl.outcomes import DelayedGraph, train_delayed

    c = checked_commit(root) or {}
    if c and (not (root / 'shared.pt').is_file() or digest(root / 'shared.pt') != c['sha256']):
        publish_weights(root, c['checkpoint'])
    if c.get('complete'):
        return
    native = simulator()
    torch.manual_seed(cfg['seed'])
    torch.set_float32_matmul_precision('high')
    trainer = make_trainer(
        native,
        root / c.get('checkpoint', '.uninitialized'),
        encoder=STS1_SHARED,
        device=cfg['device'],
        character='SHARED',
        resume_training=True,
    )
    if trainer.total_updates != c.get('updates', 0):
        raise RuntimeError('Model and counters disagree')
    trainer.gamma, trainer.gae_lambda = cfg['gamma'], cfg['gae_lambda']
    panels = c.get('evaluations', [])
    stage = c.get('stage', cfg['stages'][0])
    lanes = {r: lane(native, cfg, r, stage, c.get('lanes', {}).get(r, {})) for r in ROLES}
    trainer.n_epochs, trainer.batch_size = cfg['epochs'], cfg['batch_size']
    actor = trainer
    if cfg['device'] == 'cuda':
        configure(trainer, cfg['batch_size'])
        actor = GraphActor(trainer, cfg['num_envs'], lanes[ROLES[0]][0].obs)
        trainer.delayed_graph = DelayedGraph(trainer)
    trainer.kl_window = 512
    for env, _ in lanes.values():
        check_policy(native, actor, env.obs)
    start_update = trainer.total_updates
    started = time.monotonic()
    start_games = sum(t['games'] for _, t in lanes.values())
    diagnostics = c.get('diagnostics', {})

    def status(phase, role=None):
        totals = {r: live_counts(e, t) for r, (e, t) in lanes.items()}
        games = sum(t['games'] for t in totals.values())
        atomic_json(
            root / 'progress.json',
            dict(
                phase=phase,
                role=role,
                run_id=token,
                pid=os.getpid(),
                at=time.time(),
                games=games,
                target=cfg['target'],
                stage=stage,
                updates=trainer.total_updates,
                saved_updates=c.get('updates', 0),
                games_per_minute=60 * (games - start_games) / max(1, time.monotonic() - started),
                lanes=totals,
                diagnostics=diagnostics,
                evaluations=panels,
            ),
        )

    def save(complete=False):
        nonlocal c
        checkpoint = 'shared_1.pt' if c.get('checkpoint') == 'shared_0.pt' else 'shared_0.pt'
        save_checkpoint(trainer, root / checkpoint)
        lanes_state = {r: dict(counts=dict(t), environment=e.snapshot()) for r, (e, t) in lanes.items()}
        c = dict(
            encoder=STS1_SHARED,
            checkpoint=checkpoint,
            sha256=digest(root / checkpoint),
            updates=trainer.total_updates,
            stage=stage,
            complete=complete,
            evaluations=panels,
            diagnostics=diagnostics,
            lanes=lanes_state,
        )
        atomic_json(root / 'commit.json', c)
        publish_weights(root, checkpoint)

    def reward(before, after, terminated, won, *, escaped=False):
        return cfg['reward_scale'] * progress_reward(before, after, terminated, won, escaped=escaped)

    def stopping():
        return (
            (root / 'stop').exists()
            or (root / 'recover.request').exists()
            or (max_updates is not None and trainer.total_updates - start_update >= max_updates)
        )

    if not c:
        save()
        save_checkpoint(trainer, root / 'initial.pt')
    if not panels and not stopping():
        panels.append(evaluate_all(root, cfg, native, trainer, 0, status))
        save()

    while True:
        if stopping():
            if c.get('updates') != trainer.total_updates:
                save()
            status('paused')
            return
        if all(env.done for env, _ in lanes.values()):
            for env, t in lanes.values():
                if (
                    t['games'] != stage
                    or t['starts'] != stage
                    or any(trace.pending for trace in env.traces)
                ):
                    raise RuntimeError('Incomplete stage')
            if panels[-1]['per_role'] != stage:
                panels.append(evaluate_all(root, cfg, native, trainer, stage, status))
            if stage == cfg['per_role']:
                save(complete=True)
                status('complete')
                return
            next_stage = cfg['stages'][cfg['stages'].index(stage) + 1]
            for env, _ in lanes.values():
                env.available = next_stage - stage
            stage = next_stage
            save()
            continue

        # No learner updates during collection. Role-local GAE boundaries are
        # closed by rollout before shuffling, even for a partial final batch.
        update = trainer.total_updates
        if actor is not trainer:
            actor.sync(trainer)
        chunks, delayed, journal = [], [], {}
        for i, (role, (env, total)) in enumerate(lanes.items()):
            if env.done:
                continue
            status('collecting', role)
            torch.random.default_generator.manual_seed(cfg['seed'] + 4 * update + i)
            b, games = rollout(
                env, actor, cfg['horizon'], 0, lambda: env.done, reward=reward, record_outcomes=True
            )
            delayed.append(env.label(b, games))
            chunks.append(b)
            starts, env.history.seeds = env.history.seeds, []
            if any(g['character'] != NATIVE[role] or g['ascension'] or g['final_act'] for g in games):
                raise RuntimeError('Unexpected training episode')
            first = cfg['training_seeds'][role]
            if any(not first <= s < first + 100_000_000 for s in starts):
                raise RuntimeError('Training seed outside assigned range')
            total.update(count_episodes(games))
            total.update(decisions=len(b), starts=len(starts))
            live_counts(env, total)
            journal[role] = dict(
                starts=starts,
                decisions=len(b),
                episodes=[
                    {
                        k: g[k]
                        for k in ('seed', 'act', 'floor', 'won', 'lost', 'truncated', 'steps', 'hp', 'slot')
                    }
                    for g in games
                ],
            )
        status('learning')
        trainer.value_head.set_support(sum((t for _, t in lanes.values()), Counter()))
        np.random.seed((cfg['seed'] + update) % 2**32)
        batch = merge(chunks)
        stats = update_ppo(
            trainer, batch, strategic_lambda=cfg['strategic_lambda'], kl_lr_target=cfg['kl_lr_target']
        )
        late = train_delayed(trainer, tuple(np.concatenate(parts) for parts in zip(*delayed, strict=True)))
        diagnostics = {
            k: stats[k]
            for k in (
                'pg_loss',
                'vf_loss',
                'aux_loss',
                'entropy',
                'early_stop',
                'peak_choice_kl',
                'clip_fraction',
                'optimizer_steps',
            )
        }
        diagnostics.update(delayed_loss=late, decisions=len(batch))
        if not np.isfinite(list(diagnostics.values())).all():
            raise RuntimeError('Non-finite shared update')
        atomic_json(
            root / 'rounds' / f'{trainer.total_updates:08}.json',
            dict(update=trainer.total_updates, lanes=journal, diagnostics=diagnostics),
        )
        save()
        status('training')


def supervise(root, cfg):
    failures = 0
    while not (root / 'stop').exists():
        c = checked_commit(root) or {}
        if c.get('complete'):
            return
        token = uuid.uuid4().hex
        drain = root / 'recover.request'
        drain.unlink(missing_ok=True)
        if cfg['device'] == 'cuda':
            memory = free_memory()
            if memory is None or memory < RESERVE:
                atomic_json(root / 'supervisor.json', dict(phase='waiting_for_memory', free_mib=memory))
                time.sleep(5)
                continue
        initial = c.get('updates', 0)
        event(root, 'start', run_id=token, update=initial)
        args = [
            sys.executable,
            '-B',
            '-X',
            'utf8',
            '-u',
            str(Path(__file__).resolve()),
            '--output',
            str(root),
            '--worker',
            token,
        ]
        atomic_json(root / 'supervisor.json', dict(phase='starting', run_id=token))
        with (root / 'worker.log').open('a', encoding='utf-8') as log:
            process = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                creationflags=FLAGS,
            )
        watch = Progress(initial, time.monotonic())
        row = {}
        while process.poll() is None:
            fresh = read_json(root / 'progress.json')
            if fresh.get('run_id') == token:
                row = fresh
            now = time.monotonic()
            action = watch.observe(row.get('saved_updates', initial), now)
            atomic_json(
                root / 'supervisor.json',
                dict(
                    phase=action,
                    run_id=token,
                    pid=row.get('pid'),
                    failures=failures,
                    idle_seconds=round(now - watch.last, 1),
                ),
            )
            if action in ('warning', 'recover', 'terminate'):
                event(root, action, update=watch.update)
            if action == 'recover':
                atomic_json(root / 'diagnostics' / f'{token}.json', row)
                drain.touch()
            if action == 'terminate':
                stop_owned(process, row.get('pid'))
                break
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        final = checked_commit(root) or {}
        event(root, 'exit', code=process.returncode, update=final.get('updates', 0))
        if final.get('complete') or (root / 'stop').exists():
            phase = 'complete' if final.get('complete') else 'paused'
            atomic_json(root / 'supervisor.json', dict(phase=phase))
            return
        failures = 1 if final.get('updates', 0) - initial >= 100 else failures + 1
        if failures > RETRIES:
            atomic_json(root / 'supervisor.json', dict(phase='failed', failures=failures))
            raise RuntimeError('Shared pretraining failed after retries. See worker.log')
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORT)
    parser.add_argument('--per-role', type=int)
    parser.add_argument('--eval-games', type=int)
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pause', action='store_true')
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--worker')
    args = parser.parse_args()
    root = args.output.resolve()
    path = root / 'manifest.json'
    saved = json.loads(path.read_bytes()) if path.exists() else {}
    if saved and saved.get('encoder') != STS1_SHARED:
        raise ValueError('Another experiment owns this directory')
    if args.pause:
        if not saved:
            raise ValueError('No shared run to pause')
        (root / 'stop').touch()
        return
    if (args.resume or args.worker) and not saved:
        raise ValueError('Missing shared manifest')
    options = {k: saved[k] for k in ('per_role', 'device', 'eval_games') if k in saved}
    options.update(
        {k: getattr(args, k) for k in ('per_role', 'device', 'eval_games') if getattr(args, k) is not None}
    )
    cfg = configuration(**options)
    if saved and saved != cfg:
        raise ValueError('Existing shared pretraining settings differ')
    if args.worker:
        with ProjectLock(GPU_LOCK), ProjectLock(root / 'worker.lock'):
            if read_json(root / 'supervisor.json').get('run_id') != args.worker:
                raise ValueError('Stale worker')
            train(root, cfg, args.worker)
        return
    with ProjectLock(ROOT / 'artifacts/rotation.lock'), ProjectLock(root / 'coordinator.lock'):
        if not path.exists():
            if (root / 'commit.json').exists() or (root / 'shared.pt').exists():
                raise ValueError('Existing model without manifest')
            atomic_json(path, cfg)
        if args.resume:
            (root / 'stop').unlink(missing_ok=True)
        elif (root / 'stop').exists():
            raise RuntimeError('Paused. Use --resume')
        supervise(root, cfg)


if __name__ == '__main__':
    main()
