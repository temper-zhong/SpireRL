"""Short, isolated STS1 specialist runs using the upstream SpireNet PPO implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from headless import ROOT, STS1_SHARED, STS1_V5, make_trainer, simulator
from scripts.audit_v4_sts1 import paired
from scripts.headless_reward_ab import evaluate, summarize
from scripts.v4_rotation import GPU_LOCK
from spirerl.accelerated import GraphActor, configure
from spirerl.role_support import CHARACTERS
from supervisor import ProjectLock, atomic_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def committed(folder):
    commit = json.loads((folder / 'commit.json').read_bytes())
    path = folder / commit['checkpoint']
    if digest(path) != commit['sha256']:
        raise RuntimeError(f'Checkpoint digest mismatch in {folder}')
    return path, commit


def actor_for(native, trainer, slots):
    if trainer.device.type == 'cpu':
        return trainer
    configure(trainer)
    env = native.VecEnv(slots, 0, threads=1, characters=trainer.character_name)
    env.reset(list(range(slots)))
    return GraphActor(trainer, slots, env.obs)


def panel(native, actor, role, seeds, slots):
    options = dict(character=role, ascension=0, act4_heart=False)
    if role == 'THE_SILENT':
        options['fixed_discard_adjustment_limit'] = 5
    rows = []
    for i in range(0, len(seeds), slots):
        rows.extend(evaluate(native, options, actor, seeds[i:i+slots], multiselect_guard=True))
    if [r['seed'] for r in rows] != seeds:
        raise RuntimeError('Evaluation seed mismatch')
    return dict(summary=dict(summarize(rows), act3_reached=sum(r['act'] >= 3 for r in rows)), rows=rows)


def compare(base, new):
    diff = paired(dict(attempted=0, **base), dict(attempted=1, **new))
    del diff['start'], diff['end']
    for name, hit in [('act2', lambda r: r['act'] >= 2), ('act3', lambda r: r['act'] >= 3),
                      ('win', lambda r: r['win'])]:
        first = {r['seed'] for r in base['rows'] if hit(r)}
        last = {r['seed'] for r in new['rows'] if hit(r)}
        diff[name] = dict(gained=len(last - first), lost=len(first - last))
    return diff


def restore(learner, folder, role, parent, signature, base, slots):
    """Check the identity and resume only at the end of an entire collection round."""
    from spirerl.spirenet import CONFIG

    manifest = json.loads((folder / 'manifest.json').read_bytes())
    old = manifest['settings']
    if (manifest['upstream_config'] != digest(CONFIG) or old['slots'] != slots
            or old['seed'] + CHARACTERS.index(role) * 100_000_000 != base):
        raise ValueError('Continuation requires the same SpireNet config, seed stream and slot count')
    extra = learner.load(folder / role / 'learner.pt')
    if (extra['role'] != role or extra['parent'] != parent or extra['first_seed'] != base
            or extra.get('sts1_signature', extra.get('stsin_signature')) != signature):
        raise ValueError('Different character, initial weights or simulator schema')
    return extra['games']


def run_role(native, args, role):
    from spirerl.spirenet import Model, collect, learner_for

    out = args.output / role
    out.mkdir()
    starting, commit = committed(args.shared)
    if not commit['complete']:
        raise RuntimeError('Expected a completed shared pretraining run')
    ix = CHARACTERS.index(role)
    base = args.seed + ix * 100_000_000
    seeds = list(range(base + 90_000_000, base + 90_000_000 + args.eval_games))
    results = {}
    if role in ('DEFECT', 'WATCHER') and args.v5:
        path, v5 = committed(args.v5 / role)
        old = make_trainer(native, path, encoder=STS1_V5, character=role, device=args.device)
        results['v5'] = dict(panel(native, actor_for(native, old, args.slots), role, seeds, args.slots),
                             sha256=v5['sha256'], games=v5['counts']['games'])
        del old
        print(role, 'v5', results['v5']['summary'], flush=True)
    trainer = make_trainer(native, starting, encoder=STS1_SHARED, character=role, device=args.device)
    learner = learner_for(trainer, args.minibatch, args.micro_batch)
    # Only EMA weights are published. The upstream optimizer stays in learner.pt.
    published = Model(trainer)
    done = 0
    if args.continue_from:
        done = restore(learner, args.continue_from, role, commit['sha256'], trainer.signature, base, args.slots)
        if (done + args.games) * args.slots >= 90_000_000:
            raise ValueError('The requested continuation would reach the evaluation seed range')
    actor = actor_for(native, trainer, args.slots)
    results['shared'] = dict(panel(native, actor, role, seeds, args.slots), sha256=commit['sha256'])
    print(role, 'shared', results['shared']['summary'], flush=True)
    if done:
        published.load_state_dict(learner.ema.state_dict())
        trainer.total_updates = learner.version
        if actor is not trainer:
            actor.sync(trainer)
        results['previous'] = dict(panel(native, actor, role, seeds, args.slots), games=done)
    atomic_json(out / 'baseline.json', results)
    start = time.monotonic()
    log, used = [], set()
    for k, offset in enumerate(range(0, args.games, args.round_games)):
        count = min(args.round_games, args.games - offset)
        first = base + (done + offset) * args.slots
        torch.manual_seed(first)
        segments, games = collect(native, actor, role, first, count, args.slots, learner.version, learner.cfg)
        training_seeds = {r['seed'] for r in games}
        if not training_seeds.isdisjoint(used) or not training_seeds.isdisjoint(seeds):
            raise RuntimeError('Training seeds are not independent')
        used.update(training_seeds)
        stats = learner.update(segments)
        if (stats['illegal_chosen'] or stats['nonfinite_skipped'] or
                stats['gae_joined_cuts'] != stats['gae_cut_segments'] or
                not np.isfinite([stats['grad_norm'], stats['loss_v'], stats['loss_pi'], stats['approx_kl']]).all()):
            raise RuntimeError(f'Invalid update: {stats}')
        trainer.total_updates = learner.version
        published.load_state_dict(learner.ema.state_dict())
        if actor is not trainer:
            actor.sync(trainer)
        info = {key: stats[key] for key in ('updates', 'samples', 'kept', 'minibatches', 'approx_kl',
                'loss_pi', 'loss_v', 'grad_norm', 'early_stop', 'illegal_chosen', 'nonfinite_skipped',
                'gae_joined_cuts', 'gae_cut_segments')}
        info.update(games=len(games), wins=sum(r['won'] for r in games),
                    win_labels=sum(int(s.win_mask.sum()) for s in segments),
                    seconds=round(time.monotonic() - start, 2))
        log.append(info)
        atomic_json(out / f'round_{k:04d}.json', dict(metrics=info, games=games))
        print(role, len(used), info, flush=True)
    learner.save(out / 'learner.pt', extra=dict(role=role, parent=commit['sha256'], first_seed=base,
                                                 sts1_signature=trainer.signature, games=done + len(used)))
    trainer.save(out / 'ema.pt')
    # Evaluate the actual exported file, including the role and schema checks at load time.
    reloaded = make_trainer(native, out / 'ema.pt', character=role, device=args.device)
    results['ema'] = dict(panel(native, actor_for(native, reloaded, args.slots), role, seeds, args.slots),
                          sha256=digest(out / 'ema.pt'))
    changes = {name: compare(data, results['ema']) for name, data in results.items() if name != 'ema'}
    summary = dict(panels={name: data['summary'] for name, data in results.items()}, change_from=changes,
                   training={key: sum(x[key] for x in log) for key in ('samples', 'games', 'wins', 'win_labels',
                             'minibatches', 'early_stop', 'gae_joined_cuts', 'gae_cut_segments',
                             'nonfinite_skipped', 'illegal_chosen')})
    atomic_json(out / 'results.json', dict(**summary, evaluations=results))
    print(role, summary, flush=True)
    return summary


def main():
    from spirerl.spirenet import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shared', type=Path, default=ROOT / 'reports/shared_pretraining')
    parser.add_argument('--continue-from', type=Path, help='Completed upstream run to extend in a new directory')
    parser.add_argument('--v5', type=Path, default=ROOT / 'reports/search_training_v5')
    parser.add_argument('--roles', nargs='+', choices=CHARACTERS, default=['WATCHER', 'DEFECT'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--games', type=int, default=512)
    parser.add_argument('--round-games', type=int, default=128)
    parser.add_argument('--eval-games', type=int, default=256)
    parser.add_argument('--minibatch', type=int, default=8192)
    parser.add_argument('--micro-batch', type=int, default=128)
    parser.add_argument('--slots', type=int, default=64)
    parser.add_argument('--seed', type=int, default=4_000_000_000)
    args = parser.parse_args()
    if (min(args.games, args.round_games, args.eval_games, args.slots, args.minibatch, args.micro_batch) < 1
            or args.games * args.slots >= 90_000_000 or args.eval_games > 10_000_000
            or len(set(args.roles)) != len(args.roles) or not 0 <= args.seed < 2**63):
        parser.error('Invalid budget, overlapping seed range or repeated role')
    with ProjectLock(GPU_LOCK):
        args.output.mkdir(parents=True, exist_ok=False)
        native = simulator()
        torch.set_float32_matmul_precision('high')
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        atomic_json(args.output / 'manifest.json', dict(settings=settings, upstream_config=digest(CONFIG),
                    torch_version=str(torch.__version__), simulator=digest(Path(native.__file__))))
        summary = {}
        for role in args.roles:
            summary[role] = run_role(native, args, role)
            atomic_json(args.output / 'summary.json', summary)


if __name__ == '__main__':
    main()
