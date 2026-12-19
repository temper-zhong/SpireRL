"""Distill bounded turn search on Watcher training games. Test without search on new seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from headless import ROOT, make_trainer, simulator
from scripts.v4_rotation import GPU_LOCK
from spirerl.watcher_turn import replay_training_games
from supervisor import ProjectLock, atomic_json


def generate_labels(games, workers, progress=None):
    chunks = [games[i:i + 8] for i in range(0, len(games), 8)]
    parts = []
    with ProcessPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(replay_training_games, chunks), 1):
            if part:
                parts.append(part)
            if progress:
                progress('labels', min(i * 8, len(games)), len(games))
    if not parts:
        raise ValueError('No card choices to learn from')
    return tuple(np.concatenate(col) for col in zip(*parts, strict=True))


def fit(native, samples, device, epochs, path, metadata, progress=None):
    import torch
    from spirerl.watcher_order import CardOrder, order_loss

    torch.manual_seed(405)
    net = CardOrder(native).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    x, labels, action, seeds = [torch.as_tensor(row, device=device) for row in samples]
    training, validation = [torch.where(keep)[0] for keep in (seeds % 8 != 0, seeds % 8 == 0)]
    if not len(training) or not len(validation):
        raise ValueError('Need training and validation hands from distinct games')
    q = labels[validation]

    def metrics(prediction):
        gap = q.amax(1) - q.gather(1, prediction[:, None]).flatten()
        return dict(error=(gap > 3).float().mean().item(), gap=gap.clamp_max(30).mean().item())

    stats = dict(training=len(training), validation=len(validation), baseline=metrics(action[validation]))
    best = float('inf')
    for epoch in range(epochs):
        net.train()
        for i in training[torch.randperm(len(training), device=device)].split(512):
            loss = order_loss(net(x[i]), labels[i], x[i, 8] == net.boss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            scores = torch.cat([net(x[i]) for i in validation.split(512)])
            result = metrics(scores.masked_fill(~q.isfinite(), -torch.inf).argmax(1))
        if result['gap'] < best:
            best = result['gap']
            stats.update(best=result, epoch=epoch)
            torch.save(dict(model=net.state_dict(), **metadata, **stats), path)
        if progress:
            progress('training', epoch + 1, epochs)
    return stats


def evaluate_panel(native, actor, seeds, selector=None, progress=None, phase='sampling'):
    from scripts.headless_reward_ab import evaluate, summarize

    episodes, rows = [], []
    for start in range(0, len(seeds), 64):
        rows.extend(evaluate(native, dict(character='WATCHER', ascension=0, act4_heart=False), actor,
                             seeds[start:start+64], multiselect_guard=True, select_action=selector,
                             on_episode=episodes.append))
        if progress:
            progress(phase, len(rows), len(seeds))
    if [r['seed'] for r in rows] != seeds or {e['seed'] for e in episodes} != set(seeds):
        raise RuntimeError('Evaluation did not cover the requested seeds')
    boss = [p for e in episodes for p in e['path'] if p['act'] == 1 and p['room'] == 'BOSS']
    stats = dict(summarize(rows), act3_reached=sum(r['act'] >= 3 for r in rows), act1_boss=len(boss))
    return dict(episodes=episodes, rows=rows, summary=stats)


def experiment(args):
    import torch
    from scripts.train_spirenet_sts1 import actor_for, digest

    torch.set_float32_matmul_precision('high')
    n = simulator()
    if not args.parent.is_file():
        raise FileNotFoundError(args.parent)
    trainer = make_trainer(n, args.parent, device=args.device, character='WATCHER')
    actor = actor_for(n, trainer, 64)
    seeds = list(range(args.eval_seed, args.eval_seed + args.eval_games))
    metadata = dict(parent_sha256=digest(args.parent), signature=trainer.signature)
    state = None
    if args.order:
        state = torch.load(args.order, map_location='cpu', weights_only=True)
        if any(state[key] != value for key, value in metadata.items()):
            raise ValueError('Ranker and parent do not match')
        training = state['training_seeds']
    else:
        training = list(range(args.train_seed, args.train_seed + args.games))
    if not set(training).isdisjoint(seeds):
        raise ValueError('Training and evaluation seeds must be distinct')
    args.output.mkdir(parents=True, exist_ok=False)
    metadata['training_seeds'] = training
    with ProjectLock(args.output / 'run.lock'):
        try:
            run_experiment(args, n, actor, metadata, seeds, state)
        except InterruptedError:
            atomic_json(args.output / 'progress.json', dict(phase='stopped'))
            print('Stopped by request', flush=True)


def run_experiment(args, n, actor, metadata, seeds, state):
    import torch
    from scripts.train_spirenet_sts1 import compare, digest
    from spirerl.watcher_order import CardOrder, GreedyOrder

    def progress(phase, done, total):
        if (args.output / 'stop').exists():
            raise InterruptedError
        atomic_json(args.output / 'progress.json', dict(phase=phase, done=done, total=total))

    order = args.output / 'order.pt'
    atomic_json(args.output / 'manifest.json', dict(**metadata, seeds=seeds, scale=args.scale,
                parent=str(args.parent), order=str(args.order or order), epochs=args.epochs))
    if not args.order:
        training = metadata['training_seeds']
        progress('sampling', 0, len(training))
        data = evaluate_panel(n, actor, training, progress=progress)
        atomic_json(args.output / 'train.json', data)
        progress('labels', 0, len(training))
        samples = generate_labels(data['episodes'], args.workers, progress)
        progress('training', 0, args.epochs)
        stats = fit(n, samples, args.device, args.epochs, order, metadata, progress)
        atomic_json(args.output / 'fit.json', dict(**stats, sha256=digest(order)))
        print('Card-order training', stats, flush=True)
        state = torch.load(order, map_location='cpu', weights_only=True)
    net = CardOrder(n)
    net.load_state_dict(state['model'])
    selector = GreedyOrder(net.eval(), args.scale)
    trials = {}
    for name, ranker in [('parent', None), ('student', selector)]:
        progress(name, 0, len(seeds))
        data = evaluate_panel(n, actor, seeds, ranker, progress, name)
        atomic_json(args.output / f'{name}.json', data)
        print(name, data['summary'], flush=True)
        trials[name] = data
    result = dict(parent=trials['parent']['summary'], student=trials['student']['summary'],
                  changes=compare(trials['parent'], trials['student']), sha256=digest(args.order or order))
    atomic_json(args.output / 'summary.json', result)
    atomic_json(args.output / 'progress.json', dict(phase='complete'))
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent', type=Path, default=ROOT / 'reports/spirenet_sts1_20261218/WATCHER/ema.pt')
    parser.add_argument('--order', type=Path, help='Evaluate a saved ranker without training')
    parser.add_argument('--games', type=int, default=512)
    parser.add_argument('--train-seed', type=int, default=5_300_000_000)
    parser.add_argument('--eval-seed', type=int, default=5_200_000_000)
    parser.add_argument('--eval-games', type=int, default=256)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    if min(args.eval_games, args.epochs, args.workers) < 1 or args.games < 8 or not 0 <= args.scale <= 1:
        parser.error('Invalid game budget, epoch count, workers or scale')
    with ProjectLock(GPU_LOCK):
        experiment(args)


if __name__ == '__main__':
    main()
