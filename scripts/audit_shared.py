"""Verify one committed shared model, PPO journals and all four native resume points on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from headless import STS1_SHARED, make_trainer, simulator
from scripts.pretrain_shared import NATIVE, REPORT, ROLES, lane
from scripts.headless_search_fleet import count_episodes
from supervisor import atomic_json


def read(path):
    return json.loads(path.read_bytes())


def snapshot(root):
    for _ in range(10):
        c = read(root / 'commit.json')
        data = (root / 'shared.pt').read_bytes()
        if hashlib.sha256(data).hexdigest() == c['sha256']:
            return c, data
        time.sleep(0.2)
    raise RuntimeError('Published shared weights do not match commit')


def audit(root):
    cfg = read(root / 'manifest.json')
    c, data = snapshot(root)
    native = simulator()
    starts = {r: [] for r in ROLES}
    ends = {r: [] for r in ROLES}
    decisions = {r: 0 for r in ROLES}
    for i in range(1, c['updates'] + 1):
        row = read(root / 'rounds' / f'{i:08}.json')
        if (
            row['update'] != i
            or sum(x['decisions'] for x in row['lanes'].values()) != row['diagnostics']['decisions']
        ):
            raise ValueError('Invalid update journal')
        for r, item in row['lanes'].items():
            starts[r].extend(item['starts'])
            ends[r].extend(item['episodes'])
            decisions[r] += item['decisions']
    held = set()
    for r in ROLES:
        seeds = cfg['evaluation_seeds'][r]
        if held.intersection(seeds) or len(set(seeds)) != cfg['eval_games']:
            raise ValueError('Duplicate evaluation seeds')
        held.update(seeds)
    for panel in c['evaluations']:
        saved = read(root / 'evaluations' / f'{panel["per_role"]:08}.json')
        for r in ROLES:
            seeds = [x['seed'] for x in saved['rows'][r]]
            if seeds != cfg['evaluation_seeds'][r] or saved['results'][r] != panel['results'][r]:
                raise ValueError('Wrong evaluation seeds or results')
    with TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / 'shared.pt'
        checkpoint.write_bytes(data)
        t = make_trainer(native, checkpoint, encoder=STS1_SHARED, character='SHARED', resume_training=True)
        if t.total_updates != c['updates']:
            raise ValueError('Update mismatch')
        initial = root / 'initial.pt'
        baseline = None
        if initial.exists():
            initial_state = torch.load(initial, weights_only=True, map_location='cpu')
            if initial_state['character'] != 'SHARED' or initial_state['total_updates'] != 0:
                raise ValueError('Invalid initial policy')
            baseline = initial_state['shared']['role.weight']
        for state in t.optimizer.state.values():
            if any(torch.is_tensor(x) and not torch.isfinite(x).all() for x in state.values()):
                raise ValueError('Nonfinite optimizer')
        roles = {}
        for r in ROLES:
            e, counts = lane(native, cfg, r, c['stage'], c['lanes'][r])
            seeds = set(starts[r])
            pending = [int(s) for s, live in zip(e.seed, e.live, strict=True) if live]
            all_seeds = [x['seed'] for x in ends[r]] + pending
            observed = count_episodes(ends[r])
            if (
                len(seeds) != len(starts[r])
                or len(seeds) != counts['starts']
                or seeds.intersection(held)
                or sorted(all_seeds) != sorted(seeds)
                or len(ends[r]) != counts['games']
                or decisions[r] != counts['decisions']
                or any(counts[k] != v for k, v in observed.items())
                or sum(x['steps'] for x in ends[r]) + sum(map(len, e.snapshot()['actions'])) != decisions[r]
                or e.snapshot() != c['lanes'][r]['environment']
            ):
                raise ValueError(f'Journal mismatch for {r}')
            held.update(seeds)
            f = make_trainer(native, checkpoint, character=r, resume_training=True)
            for a, b in zip(
                (t.shared, t.policy_head, t.value_head),
                (f.shared, f.policy_head, f.value_head),
                strict=True,
            ):
                source = a.state_dict()
                weights = b.state_dict()
                if source.keys() != weights.keys() or any(
                    not torch.equal(v, weights[k]) or not torch.isfinite(v).all() for k, v in source.items()
                ):
                    raise ValueError('Weight mismatch')
            if f.total_updates or f.optimizer.state:
                raise ValueError('Specialist optimizer was not reset')
            roles[r] = dict(
                games=counts['games'],
                pending=len(pending),
                decisions=decisions[r],
                identical_weights=True,
                restored=True,
            )
            if baseline is not None:
                idx = native.CHARACTERS.index(NATIVE[r]) + 1
                diff = t.shared.role.weight.detach()[idx] - baseline[idx]
                roles[r]['role_embedding_change'] = float(diff.norm())
    return dict(
        at=time.time(),
        updates=c['updates'],
        sha256=c['sha256'],
        roles=roles,
        evaluations=len(c['evaluations']),
        complete=c['complete'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORT, help='Directory containing the shared run')
    args = parser.parse_args()
    result = audit(args.output)
    atomic_json(args.output / 'verification.json', result)
    print(json.dumps(result, indent=2))
