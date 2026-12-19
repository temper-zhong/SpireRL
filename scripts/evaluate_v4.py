"""Freeze a V4 checkpoint and run the paired 256-seed V3 audit protocol offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from headless import TACTICAL, make_trainer, simulator
from scripts.headless_reward_ab import evaluate, summarize
from scripts.train_v4 import REPORT, ROLES
from spirerl.coaching import measure
from supervisor import ProjectLock, atomic_json
from scripts.v4_rotation import GPU_LOCK


class PairedSample:
    """The other slots' termination order must not change a slot's random draws."""

    def __init__(self, size):
        self.size = size
        self.rng = np.random.default_rng(74125)

    def choose_many(self, env, slots, scores, legal):
        noise = self.rng.gumbel(size=(self.size, scores.shape[1]))[slots]
        return np.where(legal, scores + noise, -np.inf).argmax(1)


def freeze(directory, role):
    folder = REPORT / role
    commit = json.loads((folder / 'commit.json').read_bytes())
    weights = (folder / commit['checkpoint']).read_bytes()
    if sha256(weights).hexdigest() != commit['sha256']:
        raise ValueError(f'{role} checkpoint changed while reading')
    path = directory / f'{role}_{commit["updates"]}.pt'
    path.write_bytes(weights)
    return commit, path


def compare(rows, previous):
    if [r['seed'] for r in rows] != [r['seed'] for r in previous]:
        raise ValueError('Evaluation seed mismatch')
    diff = np.array([a['floor'] - b['floor'] for a, b in zip(rows, previous, strict=True)])
    means = np.random.default_rng(5723).choice(diff, (10_000, len(rows))).mean(1)
    return dict(previous=summarize(previous), floor_delta=diff.mean(),
                bootstrap_95=np.quantile(means, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    snapshots = {r: freeze(args.output, r) for r in ROLES}
    native = simulator()
    for role, (commit, path) in snapshots.items():
        first = 69_300_000 if role == 'WATCHER' else 69_200_000
        seeds = list(range(first, first + 256))
        trainer = make_trainer(native, path, encoder=TACTICAL, character=role, device=args.device)
        torch.set_num_threads(args.threads)
        stats = Counter()
        def track(obs, masks, actions, scores):
            stats.update(measure(native, obs, masks, actions))
        config = dict(ascension=0, act4_heart=False, character=role)
        print('Evaluating', role, commit['counts']['games'], flush=True)
        rows = evaluate(native, config, trainer, seeds, multiselect_guard=True, on_decisions=track,
                        select_action=PairedSample(len(seeds)))
        result = dict(checkpoint=commit['sha256'], attempted=commit['counts']['games'],
                      update=trainer.total_updates, device=args.device, actions=stats, **summarize(rows))
        if args.reference:
            previous = json.loads((args.reference / f'{role}_holdout_baseline.json').read_bytes())
            result.update(compare(rows, previous['rows']), previous_checkpoint=previous['checkpoint'])
        atomic_json(args.output / f'{role}.json', dict(result, rows=rows))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with ProjectLock(GPU_LOCK):
        main()
