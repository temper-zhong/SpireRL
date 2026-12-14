"""Render the two GitHub figures from public checkpoint aggregates, without training."""
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / 'docs' / 'experiments'
ROLES = {'IRONCLAD': 'Ironclad', 'THE_SILENT': 'Silent', 'DEFECT': 'Defect', 'WATCHER': 'Watcher'}
TEAL, BLUE, ORANGE, PLUM = '#047565', '#2860B2', '#B45309', '#834594'
INK, MUTED, GRID = '#172E3A', '#506575', '#DCE5E9'


def label(left, top, value, size=16, color=MUTED, anchor='start', weight=400):
    return (f'<text x="{left:.1f}" y="{top:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>')


def line(start, top, end, bottom, color=GRID, width=1):
    return f'<path d="M{start:.1f} {top:.1f}L{end:.1f} {bottom:.1f}" stroke="{color}" stroke-width="{width}"/>'


def figure(title, subtitle, height, elements):
    return '\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" role="img">',
        f'<title>{title}</title><desc>{subtitle}</desc>',
        '<rect width="100%" height="100%" fill="#FAFCFD" rx="14"/>',
        '<g font-family="Inter, Segoe UI, Arial, sans-serif">',
        label(32, 44, title, 26, INK, weight=700), label(32, 73, subtitle, 17),
        *elements, '</g>', '</svg>', '',
    ])


def learning(series):
    elements = []

    def horizontal(attempts):
        return 64 + (attempts - 100_000) / 900_000 * 655

    def vertical(floor):
        return 394 - (floor - 8) * 31

    for floor in (8, 10, 12, 14, 16):
        top = vertical(floor)
        elements += [line(64, top, 719, top), label(49, top + 5, floor, anchor='end')]
    for attempts in (100, 250, 400, 550, 700, 850, 1000):
        left = horizontal(attempts * 1000)
        tick = '1M' if attempts == 1000 else f'{attempts}k'
        elements += [line(left, 394, left, 400), label(left, 421, tick, anchor='middle')]
    elements.append(label(392, 454, 'Cumulative training attempts per policy', 17, anchor='middle'))

    for role, color in zip(ROLES, (BLUE, ORANGE, TEAL, PLUM), strict=True):
        rows = series[role + '_A']
        points = [(horizontal(row['train_attempts']), vertical(row['eval_mean_floor'])) for row in rows]
        coords = ' '.join(f'{left:.1f},{top:.1f}' for left, top in points)
        elements.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>')
        for left, top in points:
            elements.append(f'<circle cx="{left:.1f}" cy="{top:.1f}" r="3.7" fill="{color}"/>')
        top = points[-1][1]
        elements += [line(730, top, 749, top, color, 2),
                     label(759, top + 6, ROLES[role], 18, color, weight=600),
                     label(928, top + 6, f"{rows[-1]['eval_mean_floor']:.2f}", 18, INK, 'end', 600)]
    return figure('Mean final floor on fixed evaluation seeds',
                  'Baseline reward  /  19 checkpoints per character  /  Greedy evaluation at Ascension 0',
                  478, elements)


def reach(series, panels):
    elements = [label(32, 122, 'Character', 16, INK, weight=600),
                label(928, 122, 'Act II / games', 16, INK, 'end', 600)]
    for percent in range(0, 26, 5):
        left = 188 + percent * 20
        elements += [line(left, 137, left, 440), label(left, 122, f'{percent}%', anchor='middle')]
    for index, (role, name) in enumerate(ROLES.items()):
        count = panels[role][1]
        center = 172 + index * 76
        elements.append(label(32, center + 6, name, 18, INK, weight=600))
        paired = role + '_B' in series
        for arm, offset, color in [('A', -13 if paired else 0, TEAL), ('B', 13, ORANGE)]:
            if arm == 'B' and not paired:
                continue
            reached = series[role + '_' + arm][-1]['eval_act2']
            top = center + offset
            percent = 100 * reached / count
            elements += [f'<rect x="188" y="{top - 8}" width="{percent * 20:.1f}" height="16" fill="{color}"/>',
                         label(173, top + 5, arm, 15, color, 'end', 700),
                         label(198 + percent * 20, top + 6, f'{percent:.2f}%', 17, color, weight=600),
                         label(928, top + 6, f'{reached:,} / {count:,}', 17, INK, 'end')]
    return figure('Act II reach rate at one million training attempts',
                  'A = baseline    /    B = combat-shaped reward    /    Only Defect and Watcher have both arms.',
                  462, elements)


def render():
    data = json.loads((FOLDER / 'checkpoints.json').read_bytes())
    series = {arm: [dict(zip(data['columns'], row, strict=True)) for row in rows]
              for arm, rows in data['series'].items()}
    return {'learning.svg': learning(series), 'act2.svg': reach(series, data['panels'])}


if __name__ == '__main__':
    for filename, svg in render().items():
        (FOLDER / filename).write_text(svg, encoding='utf-8', newline='\n')
