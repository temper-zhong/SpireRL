"""Recompute the matched search-teacher experiment from aggregate floor differences."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'docs' / 'experiments' / 'teacher_batching.json'


def compare(rows, resamples=20_000):
    rng = np.random.default_rng(42)
    bootstrap = np.zeros(resamples)
    deltas = []
    for row in rows:
        counts = sorted((int(delta), count) for delta, count in row['delta_counts'].items())
        values, frequencies = zip(*counts)
        changes = np.repeat(values, frequencies)
        if len(changes) != row['batch1']['games'] or len(changes) != row['batch4']['games']:
            raise ValueError(f"Pair count mismatch for {row['arm']}")
        if changes.mean() != row['batch4']['mean_floor'] - row['batch1']['mean_floor']:
            raise ValueError(f"Paired floor differences disagree for {row['arm']}")
        deltas.extend(changes.tolist())
        bootstrap += rng.choice(changes, size=(resamples, len(changes))).sum(axis=1)

    def summary(key):
        arms = [row[key] for row in rows]
        return {
            **{field: round(float(np.mean([arm[field] for arm in arms])), 3)
               for field in ('rollout_ms', 'search_ms', 'mean_floor')},
            **{field: sum(arm[field] for arm in arms)
               for field in ('games', 'act2_reached', 'act3', 'wins', 'truncated')},
        }

    first, fourth = summary('batch1'), summary('batch4')
    return {
        'batch1': first, 'batch4': fourth,
        'rollout_time_reduction_pct': round(100 * (1 - fourth['rollout_ms'] / first['rollout_ms']), 1),
        'floor_delta': float(np.mean(deltas)),
        'floor_delta_interval_95': np.quantile(bootstrap / len(deltas), [0.025, 0.975]).tolist(),
        'higher': sum(value > 0 for value in deltas),
        'tied': deltas.count(0),
        'lower': sum(value < 0 for value in deltas),
    }


if __name__ == '__main__':
    print(json.dumps(compare(json.loads(DATA.read_bytes())), indent=2))
