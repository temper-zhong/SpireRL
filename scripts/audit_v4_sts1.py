"""Audit STS1 actions and learning curves offline, without starting a trainer."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from headless import MAX_EPISODE_STEPS, simulator
from supervisor import atomic_json


def read(path):
    return json.loads(path.read_bytes())


def paired(before, after):
    first = {r['seed']: r['floor'] for r in before['rows']}
    last = {r['seed']: r['floor'] for r in after['rows']}
    if (first.keys() != last.keys() or not first or len(first) != len(before['rows'])
            or len(last) != len(after['rows'])):
        raise ValueError('Paired comparison requires identical unique seeds')
    delta = np.array([last[k] - v for k, v in first.items()])
    rng = np.random.default_rng(905)
    means = rng.choice(delta, size=(10000, len(delta))).mean(1)
    return dict(start=before['attempted'], end=after['attempted'], n=len(first),
                floor_delta=round(float(delta.mean()), 3),
                bootstrap95=np.quantile(means, [.025, .975]).round(3).tolist(),
                higher=int((delta > 0).sum()), lower=int((delta < 0).sum()))


def summarize_training(windows):
    counts = Counter()
    for window in windows:
        counts.update(window)
    keys = ('games', 'act2', 'act3', 'wins', 'end', 'end_strike', 'end_defend',
            'steps', 'search_examples', 'strategy_examples')
    return dict(mean_floor=round(counts['floors'] / counts['games'], 3),
                **{k: counts[k] for k in keys})


def block(n, obs, key):
    offset, count, width = n.OBS_LAYOUT[key]
    return obs[offset:offset + count * width].reshape(count, width)


def decisions(n, env, x, mask, action, totals):
    """Check the raw interface. Counterfactual branches never feed the policy."""
    hand, choices = block(n, x, 'hand'), block(n, x, 'choices')
    if not mask[action]:
        raise ValueError('Native mask rejects a recorded action')
    if not np.array_equal(mask[n.ACT_CHOOSE:n.ACT_CONFIRM], choices[:, 5]):
        raise ValueError('Legal choice slots differ from the observation')
    if not np.array_equal(mask[:n.ACT_POTION].reshape(10, 5).any(1), hand[:, 3]):
        raise ValueError('Playable hand flags differ from native mask')
    totals['decisions'] += 1
    if x[6] == n.SCREEN_NAMES.index('REWARDS'):
        kinds = choices[:, 0].astype(int)
        legal = mask[n.ACT_CHOOSE:n.ACT_CONFIRM].astype(bool)
        options = {n.CHOICE_KINDS[k] for k in kinds[legal]}
        if {'CARD', 'SKIP'} <= options:
            totals['card_skip_decisions'] += 1
            other = options - {'CARD', 'SKIP'}
            totals['mixed_rewards'] += int(bool(other))
            cards = legal & (kinds == n.CHOICE_KINDS.index('CARD'))
            totals['ambiguous_card_skip'] += int(bool(other) or bool(choices[cards, 3].any()))
            left = action >= n.ACT_CHOOSE and n.CHOICE_KINDS[kinds[action-n.ACT_CHOOSE]] == 'SKIP'
            totals['skipped_with_other_rewards'] += int(left and bool(other))
            totals['skipped_with_gold_or_relic'] += int(left and bool(other & {'GOLD', 'RELIC'}))
            if 'GOLD' in options and not totals['verified_exit']:
                clone = env.clone()
                i = np.flatnonzero(legal & (kinds == n.CHOICE_KINDS.index('SKIP')))[0]
                if clone.step(n.ACT_CHOOSE + int(i)) and clone.observe()[6] != x[6] and clone.observe()[2] == x[2]:
                    totals['verified_exit'] += 1
    if action < n.ACT_POTION:
        cid = int(hand[action // 5, 0]) - 1
        name = n.CARD_IDS[cid]
        totals['play_' + name] += 1
        if name in ('Reprogram', 'Hyperbeam', 'Consume'):
            clone = env.clone()
            if clone.step(action) and not clone.done and clone.observe()[7]:
                y = clone.observe()
                focus = n.OBS_LAYOUT['player'][0] + n.N_PLAYER_BASE + n.PLAYER_STATUS_NAMES.index('FOCUS')
                totals[name + '_focus_down'] += int(y[focus] < x[focus])
                totals[name + '_zero_slots'] += int(block(n, y, 'class')[0, 2] == 0)
                if name == 'Consume':
                    slots = block(n, x, 'class')[0, 2]
                    totals['consume_last_slot'] += int(slots == 1 and block(n, y, 'class')[0, 2] == 0)
                    totals['consume_already_empty'] += int(slots == 0)
        if name == 'Miracle' and not hand[action // 5, 1]:
            clone = env.clone()
            if clone.step(action) and clone.observe()[7]:
                energy = n.OBS_LAYOUT['player'][0] + 3
                totals['miracle_energy_' + str(int(clone.observe()[energy] - x[energy]))] += 1
    if action != n.ACT_END_TURN:
        return
    totals['end_turns'] += 1
    if block(n, x, 'class')[0, 1] == n.STANCE_NAMES.index('WRATH'):
        totals['end_wrath'] += 1
        enemies = block(n, x, 'monsters')
        if (enemies[:, 8] * enemies[:, 9]).sum() > block(n, x, 'player')[0, 2]:
            totals['end_wrath_exposed'] += 1
    # Ending the turn may itself win (orbs, poison). Compare both real
    # outcomes and distinguish immediate HP differences from final win rate.
    if not mask[:n.ACT_POTION].any():
        return
    ended = env.clone()
    if not ended.step(action):
        raise ValueError('End turn failed on clone')
    if ended.won or (not ended.done and not ended.observe()[7]):
        return
    best_hp = None
    for a in np.flatnonzero(mask[:n.ACT_POTION]):
        clone = env.clone()
        if not clone.step(int(a)):
            raise ValueError('Native clone rejected a legal play')
        if clone.won or (not clone.done and not clone.observe()[7] and clone.observe()[0] > 0):
            best_hp = max(best_hp or 0, int(clone.observe()[0]))
    if best_hp is not None:
        totals['end_with_one_card_finish'] += 1
        totals['end_lost_despite_finish'] += int(ended.lost)
        totals['end_cost_hp_despite_finish'] += int(ended.lost or best_hp > ended.observe()[0])


def replay(n, role, seeds, actions, *, digest=None, rows=None):
    """Replay with scalar Env and VecEnv. Compare terminal data before auto-reset."""
    if not seeds or len(seeds) != len(set(seeds)) or len(seeds) != len(actions):
        raise ValueError('Invalid replay batch')
    env = n.VecEnv(len(seeds), 0, threads=1, max_steps=MAX_EPISODE_STEPS, final_act=False,
                   record=False, characters=role)
    env.reset(seeds)
    scalar = [n.Env() for _ in seeds]
    for root, seed in zip(scalar, seeds, strict=True):
        root.reset(seed, 0, False, role)
    totals = Counter()
    for step in range(max(map(len, actions))):
        moves = np.full(len(seeds), -1, np.int32)
        for i, seq in enumerate(actions):
            if step >= len(seq):
                continue
            root = scalar[i]
            x, mask = root.observe(), root.mask()
            if not np.array_equal(x, env.obs[i]) or not np.array_equal(mask, env.mask[i]):
                raise ValueError(f'Env/VecEnv disagreement at {seeds[i]} step {step}')
            if x[5] != 0 or block(n, x, 'class')[0, 0] != n.CHARACTERS.index(role) + 1:
                raise ValueError('Wrong character or ascension')
            action = seq[step]
            decisions(n, root, x, mask, action, totals)
            if not root.step(action):
                raise ValueError('Invalid replay action')
            moves[i] = action
        if env.step(moves) != int((moves == -1).sum()):
            raise ValueError('Unexpected VecEnv rejection')
        for i in np.flatnonzero(env.terminated | env.truncated):
            if rows is None or step + 1 != len(actions[i]):
                raise ValueError('Unexpected episode boundary')
            row = rows[i]
            if (not np.array_equal(env.final_obs[i], scalar[i].observe()) or row['seed'] != seeds[i]
                    or row['win'] != bool(env.won[i]) or row['truncated'] != bool(env.truncated[i])
                    or row['steps'] != step + 1 or row['floor'] != env.final_obs[i, 3]
                    or row['act'] != env.final_obs[i, 4]):
                raise ValueError('Terminal state mismatch')
            totals['verified_ends'] += 1
    if rows is not None and totals['verified_ends'] != len(seeds):
        raise ValueError('Missing terminal rows')
    if digest is not None and hashlib.sha256(env.obs.tobytes()).hexdigest() != digest:
        raise ValueError('Replay differs from training checkpoint')
    return dict(totals)


def audit(n, folder, role, snapshot=None):
    lane = folder / role
    c = read((snapshot / role if snapshot else lane) / 'commit.json')
    data = [read(lane/'evaluations'/f"{e['update']:08}.json") for e in c['evaluations']]
    last = data[-1]
    ref = next((e for e in data if e['attempted'] >= 5000), None)
    out = dict(counts=c['counts'], eval_initial=data[0]['mean_floor'], eval_5k=ref['mean_floor'] if ref else None,
               eval_latest={k: last[k] for k in ('attempted','mean_floor','act2_reached','act3_reached','wins','games')},
               from_initial=paired(data[0], last), from_5k=paired(ref, last) if ref else None)
    if c.get('encoder') == 'structured-v5':
        from spirerl.practice import FailurePractice
        from seed_history import read_records
        from itertools import islice
        config = read(folder / 'manifest.json')
        practice = FailurePractice(n, role, config['training_seeds'][role], config['practice'], c['practice'])
        rows = [row for sid, journal in c['journals'].items()
                for row in islice(read_records(lane/'sessions'/sid/'episodes'), journal['episodes'])]
        train = {row['seed'] for row in rows}
        failed = {row['seed'] for row in rows if row['lost'] and not row['truncated']}
        if (len(train) != len(rows) or len(train) != c['counts']['games']
                or not train.isdisjoint(config['evaluation_seeds'][role])
                or any(e['seed'] not in failed for e in practice.bank)):
            raise ValueError('V5 practice, evaluation or training seeds are inconsistent')
        out['practice'] = dict(bank=len(practice.bank), focused=sum(e['focused'] for e in practice.bank),
                               replayed=sum(bool(practice.positions(e)) for e in practice.bank))
        out['targets'] = c['targets']
    if len(c['history']) >= 40:
        out.update(first20_windows=summarize_training(c['history'][:20]),
                   last20_windows=summarize_training(c['history'][-20:]))
    sample = c['environment']
    if any(sample['actions']):
        out['checkpoint_replay'] = replay(n, role, sample['seeds'], sample['actions'], digest=sample['obs_sha256'])
    if 'episodes' in last:
        episodes = last['episodes']
        out['evaluation_replay'] = replay(n, role, [e['seed'] for e in episodes],
                                          [e['actions'] for e in episodes], rows=last['rows'])
        out['death_rooms'] = dict(Counter(f"{e['death']['act']}_{e['death']['room']}"
                                         for e in episodes if e['death']))
        out['death_encounters'] = dict(Counter(e['death']['encounter'] or e['death']['event'] or 'noncombat'
                                               for e in episodes if e['death']))
        out['card_rewards'] = {}
        for name in ('Reprogram', 'Hyperbeam', 'Consume', 'Defragment', 'Empty Mind', 'Inner Peace'):
            offers = [r for e in episodes for r in e['card_offers']
                      if any(card.rstrip('+') == name for card in r['cards'])]
            if offers:
                out['card_rewards'][name] = dict(offered=len(offers), picked=sum(
                    (r['picked'] or '').rstrip('+') == name for r in offers))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'reports/search_training_v4')
    parser.add_argument('--snapshot', type=Path, help='Read frozen role commits, use original evaluation logs')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    n = simulator()
    source = args.snapshot or args.source
    manifest = read(args.source / 'manifest.json')
    results = {}
    for role in ('DEFECT', 'WATCHER'):
        if (manifest.get('encoder') == 'structured-v5' and not (source/role/'commit.json').exists()
                and not any((source/role).glob('policy_*.pt'))):
            results[role] = dict(status='awaiting_first_checkpoint')
        else:
            results[role] = audit(n, args.source, role, args.snapshot)
    results['interface'] = dict(backend=Path(n.__file__).name, version=n.OBS_VERSION,
                                actions=n.N_ACTIONS, observation=n.OBS_SIZE)
    atomic_json(args.output, results)
    print(args.output)
