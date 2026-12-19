"""Compare PPO changes from one frozen search checkpoint on paired standard starts."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.headless_reward_ab import evaluate, summarize, worker_roots
from scripts.headless_search_fleet import CpuRolloutPolicy, SearchTeacher, SETTINGS
from headless import ATTENTIVE, ROOT, make_trainer, rollout, save_checkpoint, simulator, training_environment, update_ppo
from seed_history import SeedHistory
from spirerl.rewards import get_reward
from supervisor import atomic_json, read_json


def rollout_settings(name, device):
    """Hold steps per update and search opportunities constant across layouts."""
    settings = dict(SETTINGS, teacher_batch_size=4, device=device)
    if name in ('long', 'long_split'):
        settings.update(num_envs=16, horizon=128, teacher_interval=4)
    for unused in ('target', 'report_games', 'eval_games', 'eval_interval'):
        settings.pop(unused)
    return settings


def paired_floors(base, candidate):
    """Resample paired starts, keeping the two trained policies fixed."""
    seeds = [x['seed'] for x in base]
    if not base or len(set(seeds)) != len(base) or seeds != [x['seed'] for x in candidate]:
        raise ValueError('Evaluation seeds do not match')
    diff = np.array([b['floor'] - a['floor'] for a, b in zip(base, candidate, strict=True)])
    rng = np.random.default_rng(20261216)
    means = np.concatenate([rng.choice(diff, (100, len(diff))).mean(axis=1) for _ in range(100)])
    return dict(mean=float(diff.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())


def assess(native, config, policy, seeds, path):
    rows = []
    for i in range(0, len(seeds), 128):
        rows.extend(evaluate(native, config, policy, seeds[i:i+128], multiselect_guard=True))
    atomic_json(path, rows)
    return dict(**summarize(rows), act3=sum(x['act'] >= 3 for x in rows)), rows


def assess_start(native, config, start, seeds):
    trainer = make_trainer(native, start, encoder=ATTENTIVE, character=config['character'], resume_training=True)
    policy = CpuRolloutPolicy(trainer, native_features='auto')
    return assess(native, config, policy, seeds, start.with_suffix('.json'))


def run_arm(native, config, settings, args, start, dest, seeds, lr_factor, options):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2**32)
    trainer = make_trainer(native, start, encoder=ATTENTIVE, device=args.device,
                           character=args.character, resume_training=True)
    trainer.cuda_graph_ppo = trainer.device.type == 'cuda'
    trainer.set_lr(trainer.get_lr() * lr_factor)
    policy = CpuRolloutPolicy(trainer, native_features='auto')
    reward = get_reward(args.reward, native)
    teacher = SearchTeacher(native, trainer, reward, config, settings, rollout_policy=policy)
    offset = native.OBS_LAYOUT['global'][0]
    diagnostics = []
    began = time.monotonic()
    with SeedHistory(dest / 'starts', dest.name) as history:
        env = training_environment(native, config, settings['num_envs'], args.seed, history, multiselect_guard=True)
        teacher.native_env = env.env.env
        for step in range(args.updates):
            batch, games = rollout(env, policy, settings['horizon'], offset, lambda: False,
                                   reward=reward, search_teacher=teacher)
            stats = update_ppo(trainer, batch, **options)
            examples, _ = teacher.teach()
            policy.sync(trainer)
            choices = batch.action_masks.sum(axis=1) > 1
            diagnostics.append({
                'update': trainer.total_updates, 'episodes': len(games), 'decisions': len(batch),
                'strategic_choices': int((~batch.in_combat & choices).sum()),
                'combat_choices': int((batch.in_combat & choices).sum()), 'teacher_examples': examples,
                **{k: float(stats[k]) for k in ('lr', 'early_stop', 'approx_kl', 'peak_choice_kl',
                                               'min_lr_scale', 'clip_fraction', 'vf_loss', 'normalized_entropy')
                   if k in stats},
            })
            if (step + 1) % 16 == 0:
                print(f'{dest.name} {step+1}/{args.updates} updates, {time.monotonic()-began:.1f}s', flush=True)
    seconds = time.monotonic() - began
    save_checkpoint(trainer, dest / 'policy.pt')
    atomic_json(dest / 'training.json', diagnostics)
    evaluation, rows = assess(native, config, policy, seeds, dest / 'episodes.json')
    result = dict(lr=trainer.get_lr(), **options, seconds=round(seconds, 2),
                  layout={k: settings[k] for k in ('num_envs', 'horizon', 'teacher_interval')},
                  native_features=policy.backend is not None, evaluation=evaluation)
    for key in ('decisions', 'strategic_choices', 'combat_choices', 'teacher_examples', 'episodes', 'early_stop'):
        result[key] = sum(x[key] for x in diagnostics)
    for key in ('approx_kl', 'clip_fraction', 'vf_loss', 'normalized_entropy'):
        result[key] = float(np.mean([x[key] for x in diagnostics]))
    if 'kl_lr_target' in options:
        result['damped_updates'] = sum(x['min_lr_scale'] < 1 for x in diagnostics)
        result['peak_choice_kl'] = max(x['peak_choice_kl'] for x in diagnostics)
    return result, rows


def main():
    arms = {
        'control': (1, {}),
        'split': (1, {'strategic_lambda': 0.99}),
        'double': (2, {}),
        'damped': (2, {'kl_lr_target': 0.01}),
        'long': (1, {}),
        'long_split': (1, {'strategic_lambda': 0.99}),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--character', choices=worker_roots(), required=True)
    parser.add_argument('--reward', choices=('baseline', 'v2'), default='baseline')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--updates', type=int, default=32)
    parser.add_argument('--eval-games', type=int, default=256)
    parser.add_argument('--seed', type=int, default=70_000_000)
    parser.add_argument('--eval-seed', type=int, default=90_000_000)
    parser.add_argument('--candidates', nargs='+', choices=list(arms)[1:], default=['split', 'double', 'damped'])
    args = parser.parse_args()
    settings = rollout_settings('control', args.device)
    budget = args.updates * settings['num_envs'] * settings['horizon']
    if not args.checkpoint.is_file() or min(args.updates, args.eval_games) < 1:
        parser.error('provide an existing checkpoint and positive update and evaluation counts')
    if len(set(args.candidates)) != len(args.candidates):
        parser.error('duplicate candidate')
    if not (0 <= args.seed and args.seed + budget + settings['num_envs'] <= args.eval_seed
            and args.eval_seed + args.eval_games < 2**48):
        parser.error('choose nonnegative, disjoint training and evaluation ranges in that order below 2**48')
    root = worker_roots()[args.character]
    config = read_json(root / 'project.json')['initial_experiment']
    config.update(training_seed_start=args.seed, evaluation_seed_start=args.eval_seed, evaluation_games=args.eval_games)
    config.update({key: settings[key] for key in ('start_share', 'start_max', 'thin_share')})
    if args.character == 'THE_SILENT':
        config['fixed_discard_adjustment_limit'] = 5
    os.environ['SPIRE_CHARACTER'] = args.character
    native = simulator()
    seeds = list(range(args.eval_seed, args.eval_seed + args.eval_games))
    directory = ROOT / 'reports' / f'headless_ppo_ab_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directory.mkdir(parents=True)
    print(f'Report: {directory}', flush=True)
    start = directory / 'start.pt'
    start.write_bytes(args.checkpoint.read_bytes())
    summary = {**vars(args), 'checkpoint': str(args.checkpoint), 'sha256': hashlib.sha256(start.read_bytes()).hexdigest(),
               'settings': settings, 'config': config, 'arms': {}, 'phase': 'training'}
    atomic_json(directory / 'summary.json', summary)
    summary['initial'], original = assess_start(native, config, start, seeds)
    for name in ['control', *args.candidates]:
        dest = directory / name
        dest.mkdir()
        result, rows = run_arm(native, config, rollout_settings(name, args.device), args, start, dest, seeds, *arms[name])
        result['paired_vs_start'] = paired_floors(original, rows)
        if name == 'control':
            base = rows
        else:
            result['paired_floor_difference'] = paired_floors(base, rows)
        summary['arms'][name] = result
        atomic_json(directory / 'summary.json', summary)
        print(name, json.dumps(result), flush=True)
    summary['phase'] = 'complete'
    atomic_json(directory / 'summary.json', summary)


if __name__ == '__main__':
    main()
