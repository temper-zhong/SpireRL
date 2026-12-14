"""Refresh the development log from audited headless training milestones."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import islice
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seed_history import read_records
from supervisor import ProjectLock, atomic_json

LOG = ROOT / 'docs' / 'development_log_zh.md'
HEADING = '## 持续训练发现'
ZONE = timezone(timedelta(hours=8))
NAMES = {
    'IRONCLAD_A': '铁甲战士 A', 'THE_SILENT_A': '静默猎手 A',
    'DEFECT_A': '故障机器人 A', 'DEFECT_B': '故障机器人 B',
    'WATCHER_A': '观者 A', 'WATCHER_B': '观者 B',
}
PAIRS = {'DEFECT': '故障机器人', 'WATCHER': '观者'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def metrics(rows):
    natural = [r for r in rows if not r['truncated']]
    floor_16_steps = [r['steps'] for r in natural if r['floor'] == 16]
    return {
        'games': len(rows), 'mean_floor': mean(row['floor'] for row in rows),
        'act2': sum(row['act'] >= 2 for row in rows), 'act3': sum(row['act'] >= 3 for row in rows),
        'wins': sum(row.get('won', row.get('win')) for row in rows),
        'truncated': len(rows) - len(natural), 'max_floor': max(row['floor'] for row in rows),
        'mean_steps': mean(row['steps'] for row in rows),
        'natural_mean_steps': mean(row['steps'] for row in natural) if natural else None,
        'floor_16_mean_steps': mean(floor_16_steps) if floor_16_steps else None,
    }


def journal(directory, path, count):
    rows = list(islice(read_records(directory / path), count))
    if len(rows) != count:
        raise ValueError(f'Terminal journal is shorter than its audited prefix: {path}')
    return rows


def summarize_training(run, marker, cache):
    if cache.exists():
        previous = load(cache)
        if previous['milestone'] == marker['milestone']:
            return previous

    arms = {}
    for name, arm in marker['arms'].items():
        rows = []
        budgets = defaultdict(list)
        for entry in arm['histories']:
            batch = journal(run, entry['episode_history'], entry['attempted'])
            rows.extend(batch)
            if name == 'THE_SILENT_A':
                budgets[entry.get('fixed_discard_adjustment_limit')].extend(batch)
        if len(rows) != arm['new_results']['attempted'] or len({row['seed'] for row in rows}) != len(rows):
            raise ValueError(f'{name}: episode journal differs from the audited milestone')
        last = min(10_000, len(rows) // 2)
        entry = {
            'from_attempted': arm['previous_counts']['attempted'], 'to_attempted': arm['counts']['attempted'],
            'all': metrics(rows), 'first': metrics(rows[:last]), 'last': metrics(rows[-last:]),
        }
        if name == 'THE_SILENT_A' and budgets[None] and budgets[5]:
            entry['discard_before_after'] = [metrics(budgets[None]), metrics(budgets[5])]
        arms[name] = entry
    data = {'milestone': marker['milestone'], 'completed_at': marker['completed_at'], 'arms': arms}
    atomic_json(cache, data)
    return data


def paired_delta(before, after, key):
    if [row['seed'] for row in before] != [row['seed'] for row in after]:
        raise ValueError('Fixed-seed panels differ')
    differences = [key(r) - key(l) for l, r in zip(before, after, strict=True)]
    center = mean(differences)
    half = 1.959964 * stdev(differences) / len(differences) ** 0.5 if len(differences) > 1 else 0
    return {'mean': center, 'ci95': [center - half, center + half]}


def summarize_evaluation(run, source, index, cache):
    directory = run / 'milestones' / f'{index:06d}_evaluation'
    report = directory / 'summary.json'
    if not report.exists() or load(report).get('phase') != 'complete':
        return None
    before_target = run / 'milestones' / f'{index - 1:06d}_evaluation'
    manifest = load(run / 'manifest.json')
    stages = load(cache) if cache.exists() else {}
    changed = False
    for name in NAMES:
        if name in stages:
            continue
        is_paired = name.rsplit('_', 1)[0] in PAIRS
        count = manifest['eval_games'] if is_paired else manifest.get('unpaired_eval_games', 1000)
        if index > 1:
            previous = before_target / f'{name}.json'
        elif is_paired:
            previous = source / name / 'result.json'
        else:
            previous = run / 'milestones' / 'baseline_evaluation' / f'{name}.json'
        current = directory / f'{name}.json'
        if not previous.exists() or not current.exists():
            continue
        previous_data, current_data = load(previous), load(current)
        before, after = previous_data['episodes'], current_data['episodes']
        if len(before) != count or len(after) != count:
            continue
        stages[name] = {
            'before': metrics(before), 'after': metrics(after),
            'paired_floor_change': paired_delta(before, after, lambda row: row['floor']),
            'paired_act2_change': paired_delta(before, after, lambda row: int(row['act'] >= 2)),
            'discard_limits': [data.get('fixed_discard_adjustment_limit') for data in (previous_data, current_data)],
        }
        changed = True
    if changed:
        atomic_json(cache, stages)
    return stages or None


def percent(row, field):
    return f"{100 * row[field] / row['games']:.2f}%"


def render(run, training, evaluation):
    name = run.name
    index = training['milestone']
    marker = f'headless-findings:{name}:{index}'
    date = datetime.fromtimestamp(training['completed_at'], ZONE).strftime('%Y-%m-%d %H:%M')
    arms = training['arms']
    total = sum(a['all']['games'] for a in arms.values())
    truncated = sum(a['all']['truncated'] for a in arms.values())
    wins = sum(a['all']['wins'] for a in arms.values())
    from_count = min(a['from_attempted'] for a in arms.values())
    to_count = min(a['to_attempted'] for a in arms.values())
    lines = [
        f'<!-- {marker}:start -->',
        f'### {date}｜节点 {index}，每路约 {from_count:,} → {to_count:,} 局',
        '',
        f'本段合计 **{total:,} 局**，{truncated:,} 局截断（{truncated / total:.2%}），'
        f'{wins:,} 局通关。下表来自逐局训练日志，策略和种子随训练推进。',
        '',
        '| 分组 | 训练局 | 平均结束楼层 | 到第二幕 | 到第三幕 | 截断 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for key, data in arms.items():
        a = data['all']
        lines.append(f"| {NAMES[key]} | {a['games']:,} | {a['mean_floor']:.2f} | "
                     f"{a['act2']:,}（{percent(a, 'act2')}） | {a['act3']:,} | {a['truncated']:,} |")

    gains = max(arms, key=lambda key: (arms[key]['last']['act2'] - arms[key]['first']['act2']))
    start, end = (arms[gains][key] for key in ('first', 'last'))
    if start['act2'] < end['act2']:
        lines += ['', f"- **训练段内的变化。** {NAMES[gains]} 前后各 {start['games']:,} 局的第二幕次数"
                  f"从 {start['act2']:,} 升到 {end['act2']:,}，是本段增幅最大的组。"]
    change = arms.get('THE_SILENT_A', {}).get('discard_before_after')
    if change:
        old, new = change
        natural_text = ''
        if old['natural_mean_steps'] is not None and new['natural_mean_steps'] is not None:
            natural_text = f"正常终局平均 {old['natural_mean_steps']:.0f} → {new['natural_mean_steps']:.0f} 步。"
        matched_floor = ''
        if old['floor_16_mean_steps'] is not None and new['floor_16_mean_steps'] is not None:
            matched_floor = (f"恰好结束在第 16 层的正常局为 {old['floor_16_mean_steps']:.0f} → "
                             f"{new['floor_16_mean_steps']:.0f} 步。")
        lines += ['', f"- **静默猎手 5 步规则。** 启用前后分别计入 {old['games']:,} 和 {new['games']:,} 局。"
                  f"全部训练局平均 {old['mean_steps']:.0f} → {new['mean_steps']:.0f} 步。"
                  f"{natural_text}"
                  f"{matched_floor}"
                  f"同期截断率 {percent(old, 'truncated')} → {percent(new, 'truncated')}。"
                  "这些数字来自续训期间先后两段，权重和训练种子也随之变化。"]
    if evaluation is None:
        lines += ['', '固定种子评估完成后，此条记录会补充配对结果。']
    else:
        lines += [
            '', '同一角色的 A/B 和前后检查点都在同一组固定种子上评估。',
            '',
            '| 分组 | 固定种子数 | 平均结束楼层（前 → 后） | 到第二幕（前 → 后） | 到第三幕（前 → 后） | 评估截断（前 → 后） |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for key in NAMES:
            if key not in evaluation:
                continue
            data = evaluation[key]
            a, b = data['before'], data['after']
            lines.append(f"| {NAMES[key]} | {b['games']:,} | {a['mean_floor']:.2f} → {b['mean_floor']:.2f} | "
                         f"{a['act2']:,} → {b['act2']:,} | {a['act3']:,} → {b['act3']:,} | "
                         f"{a['truncated']:,} → {b['truncated']:,} |")
        silent = evaluation.get('THE_SILENT_A', {})
        if silent.get('discard_limits') == [5, 5]:
            lines += ['', '静默猎手前后两次评估均使用 5 步弃牌调整上限。']
        pending = [NAMES[name] for name in arms if name not in evaluation]
        if pending:
            lines += ['', '评估待补的分组为' + '、'.join(pending) + '。']
        key = max(evaluation, key=lambda k: evaluation[k]['paired_act2_change']['mean'])
        a, b = evaluation[key]['before'], evaluation[key]['after']
        if b['act2'] > a['act2']:
            lines += ['', f"- **固定种子提升最大。** {NAMES[key]} 到达第二幕增加 "
                      f"{b['act2'] - a['act2']:,} 局（{percent(a, 'act2')} → {percent(b, 'act2')}）。"]
        for character, title in PAIRS.items():
            if not all(f'{character}_{arm}' in evaluation for arm in ('A', 'B')):
                continue
            a, b = [evaluation[f'{character}_{arm}']['after'] for arm in ('A', 'B')]
            floor_delta = a['mean_floor'] - b['mean_floor']
            higher_floor = 'A' if floor_delta > 0 else 'B'
            floor_text = (f'{higher_floor} 平均领先 {abs(floor_delta):.2f} 层'
                          if abs(floor_delta) >= .005 else '两组平均楼层相近')
            lines += ['', f"- **{title} A/B。** {floor_text}，进入第二幕分别为 "
                      f"{a['act2']:,} 局和 {b['act2']:,} 局。"]
        eval_wins = sum(r['after']['wins'] for r in evaluation.values())
        lines += ['', f'以上分组本节点固定种子评估合计通关 {eval_wins:,} 局。']
    lines += ['', f'本机记录为 `reports/{name}/milestones/{index:06d}.json`。',
              f'<!-- {marker}:end -->']
    block = '\n'.join(lines)
    return marker, block


def refresh_block(marker, block):
    current = LOG.read_text(encoding='utf-8') if LOG.exists() else '# SpireRL · 本地训练日记\n'
    first, last = f'<!-- {marker}:start -->', f'<!-- {marker}:end -->'
    if first in current:
        offset = current.index(first)
        end = current.index(last, offset) + len(last)
        updated = current[:offset] + block + current[end:]
    elif HEADING in current:
        start = current.index(HEADING) + len(HEADING)
        next_heading = current.find('\n## ', start)
        end = len(current) if next_heading < 0 else next_heading
        updated = current[:end].rstrip() + '\n\n' + block + '\n'
        if next_heading >= 0:
            updated += current[end:]
    else:
        updated = (current.rstrip() + '\n\n' + HEADING + '\n\n'
                   '每路新增 50,000 局并完成日志核对后写入本节。同一节点的固定种子评估完成后补入配对结果。'
                   '\n\n' + block + '\n')
    if updated != current:
        tmp = LOG.with_name(f'.{LOG.name}.findings.tmp')
        tmp.write_text(updated, encoding='utf-8')
        tmp.replace(LOG)


def refresh(run):
    manifest = load(run / 'manifest.json')
    source = run.parent / manifest['source']
    directory = run / 'milestones'
    completed = []
    evaluated = []
    for path in sorted(directory.glob('*.json')):
        if not (len(path.stem) == 6 and path.stem.isascii() and path.stem.isdecimal()):
            continue
        marker = load(path)
        names = marker.get('arms', {})
        if marker.get('phase') != 'complete' or not names or not set(names).issubset(NAMES):
            continue
        training = summarize_training(run, marker, directory / f'{path.stem}_findings_training.json')
        evaluation = summarize_evaluation(
            run, source, marker['milestone'], directory / f'{path.stem}_findings_evaluation.json',
        )
        key, section = render(run, training, evaluation)
        refresh_block(key, section)
        completed.append(marker['milestone'])
        if evaluation is not None and set(evaluation) == set(names):
            evaluated.append(marker['milestone'])
    return {'logged_milestones': completed, 'logged_evaluations': evaluated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    run = args.directory.resolve()
    run.relative_to(ROOT / 'reports')
    with ProjectLock(ROOT / 'reports' / 'development_findings.lock'):
        while True:
            try:
                findings = refresh(run)
                summary = load(run / 'summary.json') if (run / 'summary.json').exists() else {}
                finished = (summary.get('phase') == 'complete'
                            and len(findings['logged_evaluations']) == summary['completed_evaluations'])
                state = {**findings, 'phase': 'watching' if args.watch and not finished else 'complete'}
            except (OSError, ValueError, KeyError) as err:
                if not args.watch:
                    raise
                state = {'phase': 'retrying', 'error': str(err)}
            try:
                atomic_json(run / 'findings_status.json', {**state, 'pid': os.getpid(), 'heartbeat_at': time.time()})
            except PermissionError:
                if not args.watch:
                    raise
            if state['phase'] == 'complete':
                print(json.dumps(state, ensure_ascii=False))
                return
            time.sleep(30)


if __name__ == '__main__':
    main()
