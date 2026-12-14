"""Compare selective combat lookahead with greedy play from the same headless checkpoint."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from headless_reward_ab import evaluate, make_trainer, read_json, simulator, summarize, worker_roots
from headless_reward_fleet import compare_episodes, evaluation_panel
from spirerl.traversal import NAME, TraversalPolicy
from spirerl.rewards import get_reward
from spirerl.policy import predict_head
from supervisor import atomic_json


def main():
    roots = worker_roots()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', choices=roots, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--candidates', type=int, default=4)
    parser.add_argument('--rollout-steps', type=int, default=48)
    parser.add_argument('--fixed-discard-adjustment-limit', type=int)
    parser.add_argument('--leaf-value-weight', type=float, default=0.5)
    parser.add_argument('--training-reward', choices=('baseline', 'v2'), default='baseline')
    args = parser.parse_args()
    if args.games < 1 or args.candidates < 2 or args.rollout_steps < 1:
        parser.error('need positive game and rollout counts and at least two candidates')
    if args.fixed_discard_adjustment_limit is not None and args.fixed_discard_adjustment_limit < 1:
        parser.error('the fixed-discard adjustment limit must be positive')
    if not 0 <= args.leaf_value_weight <= 1:
        parser.error('leaf value weight must be between 0 and 1')
    if not args.checkpoint.is_file():
        parser.error(f'checkpoint does not exist: {args.checkpoint}')

    root = roots[args.character]
    config = read_json(root / 'project.json')['initial_experiment']
    config['fixed_discard_adjustment_limit'] = args.fixed_discard_adjustment_limit
    seeds = evaluation_panel(root, config, args.games)
    native = simulator()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    trainer = make_trainer(native, args.checkpoint, character=args.character)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != digest:
        parser.error('checkpoint changed while loading; select a completed milestone checkpoint')

    def predict_logits(obs):
        return predict_head(trainer, obs).cpu().numpy()

    def predict_values(obs):
        return predict_head(trainer, obs, value=True).cpu().numpy()

    policy = TraversalPolicy(native, predict_logits, candidates=args.candidates, rollout_steps=args.rollout_steps,
                             discard_limit=args.fixed_discard_adjustment_limit, predict_values=predict_values,
                             reward=get_reward(args.training_reward, native), gamma=trainer.gamma,
                             value_weight=args.leaf_value_weight)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report = root / 'reports' / f'headless_traversal_{stamp}' / 'summary.json'
    report.parent.mkdir(parents=True)
    print(f'{NAME} | {args.character} | {report}', flush=True)
    summary = {
        'name': NAME, 'character': args.character, 'ascension': config['ascension'],
        'final_act': config['act4_heart'], 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': digest, 'checkpoint_updates': trainer.total_updates,
        'encoder': trainer.encoder, 'search_uses_cloned_simulator_rng': True,
        'max_candidates': args.candidates, 'rollout_steps_per_branch': args.rollout_steps,
        'fixed_discard_adjustment_limit': args.fixed_discard_adjustment_limit,
        'leaf_value_weight': args.leaf_value_weight, 'training_reward': args.training_reward,
    }
    for label, selector in (('greedy', None), ('traversal', policy)):
        started = time.monotonic()
        episodes = evaluate(native, config, trainer, seeds, multiselect_guard=True, select_action=selector)
        stats = {'seconds': round(time.monotonic() - started, 3), **summarize(episodes)}
        summary[label] = {**stats, 'episodes': episodes}
        atomic_json(report, summary)
        print(f'{label}: {json.dumps(stats)}', flush=True)
    summary['comparison'] = compare_episodes(args.character, summary['greedy']['episodes'],
                                              summary['traversal']['episodes'])
    stats = policy.stats
    summary['search'] = {**stats, 'search_rate': stats['searched_decisions'] / max(1, stats['combat_decisions'])}
    atomic_json(report, summary)
    print(f'Finished: {report}', flush=True)


if __name__ == '__main__':
    main()
