"""Distill legal search actions into a copy of a headless policy, then evaluate it."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from headless_reward_ab import evaluate, make_trainer, read_json, save_checkpoint, simulator, summarize, worker_roots
from headless_reward_fleet import compare_episodes, evaluation_panel
from headless_rewards import get_reward
from headless_policy import predict_head
from headless_traversal import TraversalPolicy
from supervisor import atomic_json


def distill(trainer, observations, masks, labels, changed, *, epochs, seed, anchor_weight, learning_rate):
    # Keep the teacher's features and critic available for continued PPO and leaf scoring.
    with torch.no_grad():
        features = torch.cat([
            trainer.features(trainer.encode(observations[start:start + 512])).cpu()
            for start in range(0, len(observations), 512)
        ])
        original_logits = torch.cat([
            trainer.policy_head(chunk.to(trainer.device)).cpu() for chunk in features.split(512)
        ])
        original = original_logits.masked_fill(~torch.from_numpy(masks), -1e8).softmax(dim=-1)
    optimizer = torch.optim.Adam(trainer.policy_head.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        loss_sum = 0.0
        for indices in torch.randperm(len(observations), generator=generator).split(256):
            logits = trainer.policy_head(features[indices].to(trainer.device))
            batch = indices.numpy()
            allowed = torch.as_tensor(masks[batch], device=trainer.device)
            targets = torch.as_tensor(labels[batch], dtype=torch.long, device=trainer.device)
            weights = torch.as_tensor(changed[batch], dtype=torch.float32, device=trainer.device)
            log_probs = logits.masked_fill(~allowed, -1e8).log_softmax(dim=-1)
            per_action = F.nll_loss(log_probs, targets, reduction='none')
            imitation = (per_action * weights).sum() / weights.sum().clamp_min(1)
            anchor = F.kl_div(log_probs, original[indices].to(trainer.device), reduction='batchmean')
            loss = imitation + anchor_weight * anchor
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        history.append(loss_sum / len(observations))
    for parameter in trainer.policy_head.parameters():
        trainer.optimizer.state.pop(parameter, None)
    return history


def main():
    roots = worker_roots()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', choices=roots, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--train-games', type=int, default=32)
    parser.add_argument('--eval-games', type=int, default=100)
    parser.add_argument('--seed', type=int, default=70_000_000)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--anchor-weight', type=float, default=2.0)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--leaf-value-weight', type=float, default=0.5)
    parser.add_argument('--training-reward', choices=('baseline', 'v2'), default='baseline')
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error('select an existing headless checkpoint')
    if (not 1 <= args.train_games <= 1024 or min(args.eval_games, args.epochs) < 1
            or not 0 <= args.seed < 2**48 or not 0 <= args.leaf_value_weight <= 1
            or not 0 < args.learning_rate <= 1 or not 0 <= args.anchor_weight < 100):
        parser.error('invalid seed, budget, epoch count or leaf value weight')

    root = roots[args.character]
    config = read_json(root / 'project.json')['initial_experiment']
    if args.character == 'THE_SILENT':
        config.setdefault('fixed_discard_adjustment_limit', 5)
    evaluation_seeds = evaluation_panel(root, config, args.eval_games)
    training_seeds = list(range(args.seed, args.seed + args.train_games))
    if set(training_seeds) & set(evaluation_seeds):
        parser.error('demonstrations and evaluation must use disjoint seeds')
    native = simulator()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    trainer = make_trainer(native, args.checkpoint, character=args.character, device=args.device)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Source checkpoint changed during load')

    def predict_logits(obs):
        return predict_head(trainer, obs).cpu().numpy()

    def predict_values(obs):
        return predict_head(trainer, obs, value=True).cpu().numpy()

    search = TraversalPolicy(native, predict_logits, predict_values=predict_values,
                             reward=get_reward(args.training_reward, native), gamma=trainer.gamma,
                             value_weight=args.leaf_value_weight, discard_limit=config.get('fixed_discard_adjustment_limit'))
    directory = root / 'reports' / f'headless_traversal_distill_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directory.mkdir(parents=True)
    report = directory / 'summary.json'
    summary = {
        **vars(args), 'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': digest,
        'encoder': trainer.encoder, 'phase': 'collecting', 'search_uses_cloned_simulator_rng': True,
        'training_seeds': training_seeds, 'evaluation_seeds': evaluation_seeds,
    }
    atomic_json(report, summary)
    print(f'Report: {report}', flush=True)

    def held_out():
        episodes = []
        for start in range(0, len(evaluation_seeds), 128):
            episodes.extend(evaluate(native, config, trainer, evaluation_seeds[start:start + 128],
                                     multiselect_guard=True))
        return episodes

    before = held_out()
    examples = []

    def collect(obs, masks, labels, logits):
        changed = labels != logits.argmax(axis=1)
        examples.append((obs, masks, labels, changed))

    training = []
    for start in range(0, len(training_seeds), 16):
        training.extend(evaluate(native, config, trainer, training_seeds[start:start + 16],
                                 multiselect_guard=True, select_action=search, on_decisions=collect))
        print(f'Demonstrations: {len(training)}/{len(training_seeds)}', flush=True)
    observations, masks, labels, changed = [np.concatenate(column) for column in zip(*examples, strict=True)]
    del examples
    if not masks[np.arange(len(labels)), labels].all() or not changed.any():
        raise RuntimeError('Search did not produce legal action improvements to distill')
    demonstration = directory / 'demonstrations'
    np.savez_compressed(demonstration.with_suffix('.tmp.npz'), observations=observations, masks=masks,
                        labels=labels, changed=changed)
    demonstration.with_suffix('.tmp.npz').replace(demonstration.with_suffix('.npz'))
    summary.update(phase='distilling', training=summarize(training), training_episodes=training, search=dict(search.stats),
                   examples=len(labels), changed_examples=int(changed.sum()), before=summarize(before))
    atomic_json(report, summary)
    loss = distill(trainer, observations, masks, labels, changed, epochs=args.epochs, seed=args.seed,
                   anchor_weight=args.anchor_weight, learning_rate=args.learning_rate)
    output = directory / 'policy_distilled.pt'
    save_checkpoint(trainer, output)
    trainer = make_trainer(native, output, character=args.character, device=args.device)
    after = held_out()
    before_metrics, after_metrics = summarize(before), summarize(after)
    gates = ('mean_floor', 'act2_reached', 'wins')
    passes_holdout = (all(after_metrics[k] >= before_metrics[k] for k in gates)
                      and any(after_metrics[k] > before_metrics[k] for k in gates))
    atomic_json(report, {
        **summary, 'phase': 'complete', 'loss': loss, 'student_checkpoint': output.name,
        'student_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'before_episodes': before, 'after': after_metrics, 'after_episodes': after, 'passes_holdout': passes_holdout,
        'comparison': compare_episodes(args.character, before, after),
    })
    print(f'Finished: {report}', flush=True)


if __name__ == '__main__':
    main()
