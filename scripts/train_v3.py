"""Train synchronized character lanes from scratch, then fork role-specific policies."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external.AscensionAI.scripts.ppo_model import GameBuffer
from fleet import worker_roots
from headless import (ATTENTIVE, ROOT, TRANSFORMER, check_policy, make_trainer, rollout,
                      save_checkpoint, simulator, training_environment, update_ppo)
from scripts.headless_search_fleet import CpuRolloutPolicy, SearchTeacher
from seed_history import SeedHistory
from spirerl.outcomes import OutcomeTrace, TARGETS, WEIGHTS, train_delayed
from spirerl.policy import predict_head
from spirerl.rewards import baseline
from spirerl.transformer import WIDTH, DEPTH, HEADS, FEED_FORWARD
from supervisor import atomic_json, read_json


TEACHER = dict(teacher_interval=8, teacher_batch_size=1, candidates=3, lookahead_steps=8,
               value_weight=.5, distill_epochs=1, distill_lr=.0001, anchor_weight=2.)
PPO = dict(strategic_lambda=.99, kl_lr_target=.01)
HORIZON = 128


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(chunks):
    # Each lane has already folded its own bootstrap into its final reward.
    if not all(b.dones[-1] for b in chunks):
        raise ValueError('A lane is missing its PPO boundary')
    batch = GameBuffer()
    for key in ('observations', 'actions', 'action_masks', 'values', 'log_probs', 'rewards',
                'in_combat', 'dones', 'aux_targets'):
        setattr(batch, key, np.concatenate([getattr(b, key) for b in chunks]))
    return batch


class Lane:
    def __init__(self, native, root, role, seed, stack):
        self.native = native
        self.role = role
        self.seed = seed
        self.dest = root / role
        self.dest.mkdir()
        self.config = dict(character=role, ascension=0, act4_heart=False)
        if role == 'THE_SILENT':
            self.config['fixed_discard_adjustment_limit'] = 5
        self.starts = stack.enter_context(SeedHistory(self.dest / 'starts', role))
        self.env = training_environment(native, self.config, 1, seed, self.starts, multiselect_guard=True)
        self.trace = OutcomeTrace()
        self.games = []
        self.decisions = self.examples = 0
        self.reference = []

    def bind(self, trainer, policy):
        if self.trace.pending:
            raise RuntimeError('Cannot change policies mid-game')
        self.teacher = SearchTeacher(self.native, trainer, baseline, self.config, TEACHER, rollout_policy=policy)
        self.teacher.native_env = self.env.env.env
        check_policy(self.native, policy, self.env.obs)

    def collect(self, policy, phase):
        batch, episodes = rollout(self.env, policy, HORIZON, self.native.OBS_LAYOUT['global'][0],
                                  lambda: False, reward=baseline, episode_limit=1, search_teacher=self.teacher,
                                  record_outcomes=True)
        self.decisions += len(batch)
        if len(episodes) > 1:
            raise RuntimeError('Episode budget exceeded')
        game = episodes[0] if episodes else None
        released = self.trace.append(batch, game)
        if game is not None:
            if game['seed'] != self.seed + len(self.games):
                raise RuntimeError('Unexpected seed in single-slot lane')
            record = {k: game[k] for k in ('seed', 'floor', 'act', 'steps', 'won', 'lost', 'truncated', 'hp')}
            self.games.append(dict(record, phase=phase))
            atomic_json(self.dest / 'episodes.json', self.games)
            print(self.role, phase, len(self.games), record, flush=True)
        self.examples += len(self.teacher.examples)
        # Keep a bounded offline comparison set. The v2 model is never a teacher.
        for obs, mask, action, _, prior in self.teacher.examples:
            if len(self.reference) < 512:
                self.reference.append((obs, mask, action, int(np.where(mask, prior, -np.inf).argmax())))
        return batch, released

    def status(self, phase):
        row = dict(character=self.role, phase=phase, games=len(self.games), decisions=self.decisions,
                   starts=self.starts.total_records, teacher_examples=self.examples,
                   targets=dict(zip(TARGETS, self.trace.counts.tolist())),
                   delayed=dict(zip(TARGETS, self.trace.delayed_counts.tolist())))
        atomic_json(self.dest / 'progress.json', row)
        return row


def train_phase(lanes, trainer, phase, limit, log):
    """Use one policy snapshot per round and keep the GAE/label traces lane-local."""
    policy = CpuRolloutPolicy(trainer)
    for lane in lanes:
        lane.bind(trainer, policy)
    while active := [lane for lane in lanes if len(lane.games) < limit]:
        collected = [lane.collect(policy, phase) for lane in active]
        batch = merge([b for b, _ in collected])
        stats = update_ppo(trainer, batch, **PPO)
        delayed = tuple(np.concatenate(parts) for parts in zip(*(r for _, r in collected), strict=True))
        aux = train_delayed(trainer, delayed)
        # Aggregate demonstrations before the shared Adam step so role order
        # does not give the last lane a separate step on a different snapshot.
        teacher = active[0].teacher
        for lane in active[1:]:
            teacher.examples.extend(lane.teacher.examples)
            lane.teacher.examples.clear()
        examples, distillation = teacher.teach()
        policy.sync(trainer)
        row = {k: stats[k] for k in ('lr', 'pg_loss', 'vf_loss', 'entropy', 'aux_loss', 'peak_choice_kl',
                                     'min_lr_scale', 'clip_fraction', 'early_stop')}
        row.update(phase=phase, update=trainer.total_updates, decisions=len(batch),
                   roles=[lane.role for lane in active], delayed_rows=len(delayed[0]), delayed_loss=aux,
                   teacher_examples=examples, distill_loss=distillation)
        log.write(json.dumps(row, allow_nan=False) + '\n')
        log.flush()
        for lane in active:
            lane.status(phase)
        yield
    for lane in lanes:
        if lane.trace.pending or lane.starts.total_records != limit or len(lane.games) != limit:
            raise RuntimeError('Incomplete or excess games at phase boundary')
        if lane.decisions != sum(g['steps'] for g in lane.games):
            raise RuntimeError('Steps disagree with completed games')
        lane.teacher = None


def train_together(phases):
    """Interleave one PPO round per live model on the same GPU."""
    for _ in zip_longest(*phases):
        pass


@torch.inference_mode()
def compare_recorded(native, lane, path, previous):
    """Compare decisions on the same teacher states without starting any games."""
    current = make_trainer(native, path, character=lane.role, encoder=TRANSFORMER)
    if not lane.reference:
        return {'states': 0}
    obs, legal, target, before = (np.asarray(col) for col in zip(*lane.reference, strict=True))
    np.savez_compressed(lane.dest / 'teacher_states.npz', obs=obs, legal=legal, target=target, before=before)

    def choices(model):
        scores = np.concatenate([predict_head(model, obs[i:i+32]).numpy() for i in range(0, len(obs), 32)])
        if not np.isfinite(scores).all():
            raise RuntimeError('Non-finite reloaded policy')
        return np.where(legal, scores, -np.inf).argmax(1)

    after = choices(current)
    result = dict(states=len(obs), online_matches=int((before == target).sum()),
                  final_matches=int((after == target).sum()))
    if previous:
        folder = previous / (lane.role + '_A')
        commit = read_json(folder / 'commit.json')
        old_path = folder / commit['checkpoint']
        old = make_trainer(native, old_path, character=lane.role, encoder=ATTENTIVE)
        if old.total_updates != commit['updates']:
            raise RuntimeError('Reference checkpoint does not match its commit')
        old_choices = choices(old)
        result.update(v2_sha256=digest(old_path), v2_matches=int((old_choices == target).sum()),
                      v2_v3_agreement=int((after == old_choices).sum()))
    return result


def run(args):
    root = ROOT / 'reports' / f'shared_v3_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True)
    print('Report', root, flush=True)
    try:
        train(args, root)
    except BaseException as exc:
        report = root / 'summary.json'
        summary = read_json(report) if report.exists() else {}
        summary.update(phase='failed', error=f'{type(exc).__name__}: {exc}')
        atomic_json(report, summary)
        raise


def train(args, root):
    native = simulator()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2**32)
    trainer = make_trainer(native, root / 'initial.pt', encoder=TRANSFORMER, character='SHARED', device=args.device)
    save_checkpoint(trainer, root / 'initial.pt')
    modules = (trainer.shared, trainer.policy_head, trainer.value_head)
    summary = dict(encoder=TRANSFORMER, device=args.device, seed=args.seed, roles=args.characters,
                   games_per_role=args.games, shared_per_role=args.shared_games, horizon=HORIZON,
                   width=WIDTH, layers=DEPTH, heads=HEADS, feed_forward=FEED_FORWARD,
                   parameters=sum(p.numel() for m in modules for p in m.parameters()),
                   lr=trainer.get_lr(), ent_coef=trainer.ent_coef, ppo=PPO, teacher=TEACHER,
                   aux_weights=dict(zip(TARGETS, WEIGHTS)), initialization='random',
                   initial_sha256=digest(root / 'initial.pt'), phase='shared', lanes={})
    report = root / 'summary.json'
    atomic_json(report, summary)
    with ExitStack() as stack:
        log = stack.enter_context((root / 'updates.jsonl').open('x', encoding='utf-8'))
        lanes = [Lane(native, root, role, args.seed + (i << 32), stack)
                 for i, role in enumerate(args.characters)]
        train_together([train_phase(lanes, trainer, 'shared', args.shared_games, log)])
        shared = root / 'shared.pt'
        save_checkpoint(trainer, shared)
        summary.update(phase='specializing', shared_updates=trainer.total_updates, shared_sha256=digest(shared))
        atomic_json(report, summary)
        del trainer
        specialists = [make_trainer(native, shared, encoder=TRANSFORMER, character=lane.role,
                                    device=args.device, resume_training=True) for lane in lanes]
        train_together([train_phase([lane], model, 'specialist', args.games, log)
                        for lane, model in zip(lanes, specialists, strict=True)])
        for lane, specialist in zip(lanes, specialists, strict=True):
            path = lane.dest / 'policy.pt'
            save_checkpoint(specialist, path)
            summary['lanes'][lane.role] = dict(lane.status('complete'), sha256=digest(path),
                                              updates=specialist.total_updates,
                                              wins=sum(g['won'] for g in lane.games),
                                              truncated=sum(g['truncated'] for g in lane.games))
            atomic_json(report, summary)
        for lane in lanes:
            comparison = compare_recorded(native, lane, lane.dest / 'policy.pt', args.compare_v2)
            summary['lanes'][lane.role]['offline'] = comparison
    if args.device == 'cuda':
        summary['peak_cuda_mb'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    summary['phase'] = 'complete'
    atomic_json(report, summary)
    print(json.dumps(summary['lanes']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--characters', nargs='+', choices=worker_roots(), default=['WATCHER', 'DEFECT'])
    parser.add_argument('--games', type=int, default=5, help='Total per character, including shared games')
    parser.add_argument('--shared-games', type=int, default=2)
    parser.add_argument('--seed', type=int, default=430_000_000)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--compare-v2', type=Path, help='Optional v2 report for offline action agreement')
    args = parser.parse_args()
    if (not 0 <= args.shared_games < args.games <= 2**32 or not 0 <= args.seed < 2**48
            or len(args.characters) != len(set(args.characters))):
        parser.error('Use unique characters, a nonnegative seed and fewer shared games than total games')
    run(args)
