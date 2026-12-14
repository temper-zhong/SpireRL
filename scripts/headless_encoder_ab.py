"""Evaluate the two observation encoders with equal PPO decision budgets."""
import argparse
from datetime import datetime
import json

from headless_reward_ab import evaluate, read_json, simulator, summarize, train_branch, worker_roots
from headless_reward_fleet import compare_episodes, evaluation_panel
from headless import ENCODERS, LEGACY, STRUCTURED
from supervisor import atomic_json


def main():
    roots = worker_roots()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', choices=roots, required=True)
    parser.add_argument('--decisions', type=int, required=True)
    parser.add_argument('--eval-games', type=int, default=100)
    parser.add_argument('--seed', type=int, default=50_000_000)
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    parser.add_argument('--baseline-encoder', choices=ENCODERS, default=LEGACY)
    parser.add_argument('--candidate-encoder', choices=ENCODERS, default=STRUCTURED)
    args = parser.parse_args()
    if (not 1 <= args.num_envs <= 512 or args.decisions < 2 or args.decisions % args.num_envs
            or args.eval_games <= 0 or not 0 <= args.seed < 2**48):
        parser.error('need 1–512 environments, at least two decisions divisible by num-envs, and valid seeds')
    if args.baseline_encoder == args.candidate_encoder:
        parser.error('select two different encoders')

    root = roots[args.character]
    config = read_json(root / 'project.json')['initial_experiment']
    if args.character == 'THE_SILENT':
        config['fixed_discard_adjustment_limit'] = 5
    seeds = evaluation_panel(root, config, args.eval_games)
    if any(args.seed <= seed < args.seed + args.decisions + args.num_envs for seed in seeds):
        parser.error('training seed range would overlap the evaluation panel')
    directory = root / 'reports' / f'headless_encoder_ab_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directory.mkdir(parents=True)
    report = directory / 'summary.json'
    summary = {**vars(args), 'evaluation_seeds': seeds, 'arms': {}, 'phase': 'training'}
    atomic_json(report, summary)
    print(f'Report: {report}', flush=True)

    native = simulator()
    for encoder in (args.baseline_encoder, args.candidate_encoder):
        arm_dir = directory / encoder
        trainer, training = train_branch(
            native, config, arm_dir / 'initial.pt', arm_dir / 'policy.pt', 'baseline', args.seed,
            num_envs=args.num_envs, decision_budget=args.decisions, multiselect_guard=True,
            encoder=encoder, device=args.device,
        )
        episodes = []
        for start in range(0, len(seeds), 128):
            episodes.extend(evaluate(native, config, trainer, seeds[start:start + 128], multiselect_guard=True))
        summary['arms'][encoder] = {'training': training, 'evaluation': summarize(episodes), 'episodes': episodes}
        atomic_json(report, summary)
        print(f'{encoder}: {json.dumps(summarize(episodes))}', flush=True)
    summary['comparison'] = compare_episodes(args.character, summary['arms'][args.baseline_encoder]['episodes'],
                                              summary['arms'][args.candidate_encoder]['episodes'])
    summary['phase'] = 'complete'
    atomic_json(report, summary)


if __name__ == '__main__':
    main()
