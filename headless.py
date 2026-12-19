"""Train the four independent A0 policies with the native sts_lightspeed environment."""
from __future__ import annotations

import argparse
from collections import deque
import csv
import errno
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from seed_history import SeedHistory
from supervisor import ProjectLock, atomic_json, read_json

ROOT = Path(__file__).resolve().parent
LEGACY = 'legacy'
STRUCTURED = 'structured-v1'
ATTENTIVE = 'structured-v2'
TRANSFORMER = 'structured-v3'
TACTICAL = 'structured-v4'
STS1_V5 = 'structured-v5'
STS1_SHARED = 'sts1-shared-v1'
# These encoders can also train in the single-character, unlabeled legacy loop.
ENCODERS = (LEGACY, STRUCTURED, ATTENTIVE)
MODULE_DIR = ROOT / 'runtime/sts_lightspeed/build'
CHECKPOINT = 'checkpoints/policy_headless.pt'
STRUCTURED_CHECKPOINT = 'checkpoints/policy_headless_structured.pt'
CHECKPOINTS = {
    LEGACY: CHECKPOINT, STRUCTURED: STRUCTURED_CHECKPOINT, ATTENTIVE: 'checkpoints/policy_headless_attentive.pt',
}
STATE = 'artifacts/headless_state.json'
LOCK = 'artifacts/headless.lock'
STOP = 'artifacts/headless.stop'
METRICS = 'logs/headless_training.csv'
STRUCTURED_METRICS = 'logs/headless_structured_training.csv'
TRAINING_LOGS = {
    LEGACY: METRICS, STRUCTURED: STRUCTURED_METRICS, ATTENTIVE: 'logs/headless_attentive_training.csv',
}
BOOT_LOG = 'logs/headless.log'
NUM_ENVS = 16
ROLLOUT_STEPS = 128
MAX_EPISODE_STEPS = 4000


def simulator():
    sys.path.insert(0, str(MODULE_DIR))
    try:
        import sts_env
    except ImportError as error:
        raise RuntimeError('Build sts_env for this Python using scripts/build_headless.ps1') from error
    finally:
        sys.path.pop(0)
    if sts_env.OBS_VERSION != 3 or sts_env.N_ACTIONS != 146:
        raise RuntimeError('Unexpected sts_lightspeed observation or action schema')
    return sts_env


def status(root):
    import msvcrt
    import psutil

    state = read_json(root / STATE)
    heartbeat_age = time.time() - state.get('heartbeat_at', 0)
    alive = False
    try:
        process = psutil.Process(state['pid'])
        alive = abs(process.create_time() - state['process_created_at']) < 1
    except (psutil.Error, KeyError, TypeError, ValueError):
        # A restricted status caller may be unable to enumerate a detached worker.
        if state.get('phase') == 'training' and heartbeat_age < 60:
            try:
                with (root / LOCK).open('r+b') as lock:
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    except OSError as error:
                        alive = error.errno == errno.EACCES
                    else:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    checkpoint = state.get('checkpoint', CHECKPOINT if state else STRUCTURED_CHECKPOINT)
    return {**state, 'alive': alive, 'checkpoint': str(root / checkpoint),
            'heartbeat_age_seconds': round(heartbeat_age) if state else None}


def request_stop(root):
    atomic_json(root / STOP, {'requested_at': time.time()})


def start_background(root, *, encoder=STRUCTURED, device='cpu', num_envs=NUM_ENVS):
    current = status(root)
    if current['alive']:
        return current
    (root / 'logs').mkdir(exist_ok=True)
    started_at = time.time()
    with (root / BOOT_LOG).open('a', encoding='utf-8') as log:
        child = subprocess.Popen(
            [sys.executable, '-X', 'faulthandler', '-u', str(Path(__file__)), 'run', str(root),
             '--encoder', encoder, '--device', device, '--num-envs', str(num_envs)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        current = status(root)
        # A Windows venv launcher can report its own PID, not Python's PID.
        if current.get('heartbeat_at', 0) > started_at and current['alive']:
            return current
        if child.poll() is not None:
            break
        time.sleep(0.15)
    raise RuntimeError(f'Simulator worker failed to start. See {root / BOOT_LOG}')


class SeedRecordingEnv:
    def __init__(self, env, history, curriculum=None):
        self.env = env
        self.history = history
        self.new_slots = slice(None)
        self.curriculum = curriculum

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        if self.new_slots is not None:
            seeds = self.env.seed[self.new_slots].tolist()
            if self.curriculum:
                self.history.append_records([{'seed': seed, 'curriculum': self.curriculum} for seed in seeds])
            else:
                self.history.append(seeds)
        invalid = self.env.step(actions)
        ended = self.env.terminated | self.env.truncated
        # An auto-reset slot only counts when its new game receives a decision.
        self.new_slots = ended.astype(bool) if ended.any() else None
        return invalid


def training_environment(native, config, num_envs, seed_base, history, *, multiselect_guard=False):
    start_share = config.get('start_share', 0.0)
    start_max = config.get('start_max', 0)
    thin_share = config.get('thin_share', 0.0)
    if not (0 <= start_share <= 1 and 0 <= thin_share <= 1 and start_share + thin_share <= 1
            and isinstance(start_max, int) and start_max >= 0):
        raise ValueError('Invalid curriculum: shares must add to at most 1 and start_max must be nonnegative')
    if start_share:
        standard = native.Env()
        standard.reset(seed_base, config['ascension'], config['act4_heart'], config['character'])
        deck_size = int(standard.observe()[native.OBS_LAYOUT['global'][0] + 22])
        capacity = native.OBS_LAYOUT['deck'][1] - deck_size
        if not 3 <= start_max <= capacity:
            raise ValueError(f'start_max must be between 3 and {capacity} with the configured starter deck')
    env = native.VecEnv(num_envs, config['ascension'], threads=1, max_steps=MAX_EPISODE_STEPS,
                        final_act=config['act4_heart'], record=True, characters=config['character'],
                        start_share=start_share, start_max=start_max, thin_share=thin_share)
    env.reset(list(range(seed_base, seed_base + num_envs)))
    if multiselect_guard:
        from spirerl.multiselect import GuardedEnv
        env = GuardedEnv(native, env, fixed_discard_adjustment_limit=config.get('fixed_discard_adjustment_limit'))
    curriculum = {'start_share': start_share, 'start_max': start_max, 'thin_share': thin_share}
    recorded = SeedRecordingEnv(env, history, curriculum if start_share or thin_share else None)
    recorded.native = native
    return recorded


def rollout(env, trainer, horizon, global_offset, stop_requested, reward=None, episode_limit=None,
            search_teacher=None, *, pin_observations=False, record_outcomes=False):
    import numpy as np
    import torch

    from external.AscensionAI.scripts.ppo_model import GameBuffer
    from spirerl.rewards import smoke_bomb_uses
    if reward is None:
        from spirerl.rewards import baseline
        reward = baseline

    n, obs_size = env.obs.shape
    shape = (horizon, n)
    observations = np.empty((*shape, obs_size), dtype=np.float32)
    masks = np.empty((*shape, trainer.n_actions), dtype=bool)
    rewards = np.empty(shape, dtype=np.float32)
    ends = np.empty(shape, dtype=bool)
    in_combat = np.empty(shape, dtype=bool)
    values = np.empty(shape, dtype=np.float32)
    log_probs = np.empty(shape, dtype=np.float32)
    actions = np.empty(shape, dtype=np.int32)
    episodes = []
    if record_outcomes:
        # Settlement belongs to the pre-reset game. Keep true endings separate
        # from PPO cuts, which also set dones at the end of a rollout.
        settlement = np.empty((*shape, 5), dtype=np.float32)

    with torch.inference_mode():
        for step in range(horizon):
            before = env.obs[:, global_offset:global_offset + 22].copy()
            in_combat[step] = before[:, 7] == 1
            trainer.encode(env.obs, out=observations[step])
            masks[step] = env.mask
            if not masks[step].any(axis=1).all():
                raise RuntimeError('Simulator offered no legal action')
            features = trainer.features(observations[step])
            logits = trainer.policy_head(features)
            if search_teacher is not None:
                search_teacher(env.obs, masks[step], logits)
            action_mask = torch.as_tensor(masks[step], device=trainer.device)
            logits = logits.masked_fill(~action_mask, -1e8)
            distribution = torch.distributions.Categorical(logits=logits)
            chosen = distribution.sample()
            actions[step] = chosen.cpu().numpy()
            log_probs[step] = distribution.log_prob(chosen).cpu().numpy()
            values[step] = trainer.value_head(features).squeeze(-1).cpu().numpy()

            if env.step(actions[step]):
                raise RuntimeError('Simulator rejected a masked legal action')
            terminated = env.terminated.astype(bool)
            truncated = env.truncated.astype(bool)
            ended = terminated | truncated
            after = env.obs[:, global_offset:global_offset + 9].copy()
            after[ended] = env.final_obs[ended, global_offset:global_offset + 9]
            escaped = smoke_bomb_uses(env.native, before, actions[step]) & (after[:, 7] == 0)
            if record_outcomes:
                settlement[step, :, 0] = after[:, 0] / np.maximum(after[:, 1], 1)
                settlement[step, :, 1] = after[:, 7]
                settlement[step, :, 2] = escaped
                settlement[step, :, 3] = terminated
                settlement[step, :, 4] = truncated
            rewards[step] = reward(before[:, :9], after, terminated, env.won, escaped=escaped)
            ends[step] = ended
            if ended.any():
                episodes.extend(env.pop_episodes())

            # PPO's GameBuffer expects a single sequence. Add the critic bootstrap
            # to cut transitions, then mark each slot boundary as a sequence end.
            reached_limit = episode_limit is not None and len(episodes) >= episode_limit
            last = step + 1 == horizon or reached_limit or stop_requested()
            bootstrap = ~terminated if last else truncated
            if bootstrap.any():
                next_obs = env.obs.copy()
                next_obs[truncated] = env.final_obs[truncated]
                encoded = trainer.encode(next_obs[bootstrap])
                next_value = trainer.value_head(trainer.features(encoded))
                rewards[step, bootstrap] += trainer.gamma * next_value.squeeze(-1).cpu().numpy()
            if last:
                ends[step] = True
                break

    buffer = GameBuffer()
    if record_outcomes:
        buffer.settlement = np.concatenate(settlement[:step + 1].swapaxes(0, 1), axis=0)
    for name, data in (
        ('observations', observations), ('actions', actions), ('rewards', rewards),
        ('dones', ends), ('action_masks', masks), ('log_probs', log_probs), ('values', values),
        ('in_combat', in_combat),
    ):
        # Flatten directly into pinned memory for CUDA, avoiding an extra
        # host copy. Keep each slot's trajectory contiguous, even on early stop.
        out = None
        if pin_observations and name == 'observations':
            out = torch.empty((n * (step + 1), obs_size), dtype=torch.float32, pin_memory=True).numpy()
        setattr(buffer, name, np.concatenate(data[:step + 1].swapaxes(0, 1), axis=0, out=out))
    return buffer, episodes


def make_trainer(native, checkpoint, *, encoder=None, device='cpu', character=None, resume_training=False,
                 sts1_fixes=None):
    import torch
    from spirerl.policy import HeadlessTrainer

    torch.set_num_threads(1)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'CUDA is unavailable in this PyTorch build ({torch.__version__})')
    return HeadlessTrainer(native, Path(checkpoint), encoder=encoder, device=device, character=character,
                           resume_training=resume_training, sts1_fixes=sts1_fixes)


def update_ppo(trainer, batch, *, strategic_lambda=None, kl_lr_target=None):
    import numpy as np
    from spirerl.ppo import update_rollout, validate_rollout

    custom = (strategic_lambda is not None or kl_lr_target is not None
              or getattr(trainer, 'encoder', None) in (TRANSFORMER, TACTICAL, STS1_V5, STS1_SHARED))
    if custom and trainer.bc_obs_t is not None:
        raise ValueError('Strategic GAE and KL damping require the plain PPO learner')
    if custom or (trainer.device.type == 'cuda' and trainer.bc_obs_t is None):
        stats = update_rollout(trainer, batch, strategic_lambda=strategic_lambda, kl_lr_target=kl_lr_target)
    else:
        validate_rollout(batch)
        stats = trainer.update(batch)
    if not stats or stats['invalid_action_count'] or not all(np.isfinite(stats[key]) for key in (
        'pg_loss', 'vf_loss', 'approx_kl', 'entropy', 'mean_advantage', 'std_advantage',
    )):
        raise RuntimeError(f'Invalid PPO update: {stats}')
    return {**stats, 'reward_mean': float(np.mean(batch.rewards)), 'reward_std': float(np.std(batch.rewards))}


def check_policy(native, trainer, observations):
    import numpy as np
    import torch

    if observations.ndim != 2 or observations.shape[1] != native.OBS_SIZE or not np.isfinite(observations).all():
        raise RuntimeError('Invalid native observations at startup')
    encoded = trainer.encode(observations)
    with torch.no_grad():
        features = trainer.features(encoded)
        outputs = (trainer.policy_head(features), trainer.value_head(features))
    if outputs[0].shape != (len(observations), native.N_ACTIONS) or not all(
        torch.isfinite(output).all() for output in outputs
    ):
        raise RuntimeError('Policy preflight produced invalid action logits or values')


def fixed_seed_evaluation(root, native, config, trainer, report, checkpoint):
    from scripts.headless_reward_ab import evaluate, summarize

    seeds = [int(line) for raw in (root / 'seeds/eval_100.txt').read_text().splitlines()
             if (line := raw.split('#', 1)[0].strip())][:64]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f'Empty or duplicate held-out seeds in {root / "seeds/eval_100.txt"}')
    existing = read_json(report)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.is_file() else None
    if (digest and existing.get('seeds') == seeds
            and existing.get('latest', {}).get('zero_entity_padding') == trainer.zero_entity_padding
            and existing.get('latest', {}).get('checkpoint_sha256') == digest):
        return existing['latest']
    if existing.get('seeds') != seeds or existing.get('latest', {}).get('update', -1) >= trainer.total_updates:
        existing = {}
    rows = evaluate(native, config, trainer, seeds, multiselect_guard=trainer.encoder != LEGACY)
    latest = {
        'update': trainer.total_updates, 'evaluated_at': time.time(), 'checkpoint_sha256': digest, **summarize(rows),
        'act3_reached': sum(row['act'] >= 3 for row in rows), 'zero_entity_padding': trainer.zero_entity_padding,
    }
    best = existing.get('best', latest)
    no_gain = existing.get('checks_without_improvement', 0)
    gain = latest['mean_floor'] > best['mean_floor'] or latest['wins'] > best['wins']
    latest['checks_without_improvement'] = no_gain + 1 if existing and not gain else 0
    latest['plateau_warning'] = latest['checks_without_improvement'] >= 4
    best = {
        'mean_floor': max(latest['mean_floor'], best['mean_floor']),
        'wins': max(latest['wins'], best['wins']),
    }
    atomic_json(report, {
        'encoder': trainer.encoder, 'seeds': seeds, 'latest': latest, 'best': best,
        'checks_without_improvement': latest['checks_without_improvement'],
        'history': [*existing.get('history', []), latest][-100:],
    })
    print(f'Held-out {config["character"]}: {json.dumps(latest)}', flush=True)
    return latest


def save_checkpoint(trainer, checkpoint):
    for attempt in range(5):
        try:
            trainer.save(str(checkpoint))
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def train(root, num_envs, horizon, update_limit, *, encoder=STRUCTURED, device='cpu', eval_every=128):
    import psutil
    import torch

    native = simulator()
    config = read_json(root / 'project.json')['initial_experiment']
    character = config['character']
    os.environ['SPIRE_CHARACTER'] = character
    seed_base = max(secrets.randbits(48), config['evaluation_seed_start'] + 10_000)
    torch.manual_seed(seed_base)
    checkpoint_path = CHECKPOINTS[encoder]
    checkpoint = root / checkpoint_path
    trainer = make_trainer(native, checkpoint, encoder=encoder, device=device, character=character, resume_training=True)
    start_updates = trainer.total_updates
    start_time = time.time()
    run_id = f'{time.strftime("%Y%m%d_%H%M%S")}_headless_{seed_base}'
    seed_directory = 'data/seed_history/headless'
    recent = deque(maxlen=100)
    state = {
        'backend': 'sts_lightspeed', 'character': character, 'phase': 'training',
        'pid': os.getpid(), 'process_created_at': psutil.Process().create_time(),
        'started_at': start_time, 'updates': start_updates, 'saved_updates': start_updates,
        'num_envs': num_envs, 'transitions': 0, 'games': 0, 'wins': 0, 'truncated': 0,
        'seed_base': seed_base, 'observation_size': native.OBS_SIZE, 'action_size': native.N_ACTIONS,
        'seed_run_id': run_id, 'seed_history': seed_directory,
        'encoder': trainer.encoder, 'device': str(trainer.device), 'checkpoint': checkpoint_path,
        'evaluation_report': f'reports/headless_{encoder}_evaluation.json' if eval_every else None,
        'curriculum': {key: config[key] for key in ('start_share', 'start_max', 'thin_share') if key in config},
    }
    stop_path = root / STOP

    def stop_requested():
        return stop_path.exists()

    def publish():
        atomic_json(root / STATE, {**state, 'heartbeat_at': time.time()})

    metrics = root / TRAINING_LOGS[encoder]
    evaluation = root / 'reports' / f'headless_{encoder}_evaluation.json'
    metrics.parent.mkdir(exist_ok=True)
    try:
        with (
            SeedHistory(root / seed_directory, run_id) as history,
            metrics.open('a', encoding='utf-8', newline='') as handle,
        ):
            guarded = encoder != LEGACY
            if guarded and character == 'THE_SILENT':
                config.setdefault('fixed_discard_adjustment_limit', 5)
            env = training_environment(native, config, num_envs, seed_base, history, multiselect_guard=guarded)
            check_policy(native, trainer, env.obs)
            publish()
            metric_fields = [
                'timestamp', 'update', 'seed_base', 'transitions', 'games', 'wins', 'truncated',
                'mean_floor_100', 'act2_rate_100', 'win_rate_100', 'steps_per_second',
                'pg_loss', 'vf_loss', 'approx_kl', 'clip_fraction', 'explained_variance',
            ]
            if encoder != LEGACY:
                metric_fields.extend(('entropy', 'normalized_entropy', 'mean_advantage', 'std_advantage',
                                      'reward_mean', 'reward_std'))
            writer = csv.DictWriter(handle, fieldnames=metric_fields, extrasaction='ignore')
            if handle.tell() == 0:
                writer.writeheader()
            if eval_every and not stop_requested():
                state['held_out'] = fixed_seed_evaluation(root, native, config, trainer, evaluation, checkpoint)
                publish()
            while not stop_requested() and (not update_limit or trainer.total_updates < start_updates + update_limit):
                buffer, episodes = rollout(env, trainer, horizon, native.OBS_LAYOUT['global'][0], stop_requested)
                stats = update_ppo(trainer, buffer)
                completed = [game for game in episodes if not game['truncated']]
                recent.extend(completed)
                state['updates'] = trainer.total_updates
                state['transitions'] += len(buffer)
                state['games'] += len(completed)
                state['wins'] += sum(game['won'] for game in completed)
                state['truncated'] += len(episodes) - len(completed)
                state['steps_per_second'] = round(state['transitions'] / max(time.time() - start_time, 0.001))
                if recent:
                    state['mean_floor_100'] = round(sum(game['floor'] for game in recent) / len(recent), 2)
                    state['act2_rate_100'] = round(sum(game['act'] >= 2 for game in recent) / len(recent), 4)
                    state['win_rate_100'] = round(sum(game['won'] for game in recent) / len(recent), 4)
                validate = bool(eval_every and trainer.total_updates % eval_every == 0)
                if trainer.total_updates == start_updates + 1 or trainer.total_updates % 5 == 0 or validate:
                    save_checkpoint(trainer, checkpoint)
                    state['saved_updates'] = trainer.total_updates
                writer.writerow({**stats, **state, 'update': trainer.total_updates, 'timestamp': time.time()})
                handle.flush()
                publish()
                if validate and not stop_requested():
                    state['held_out'] = fixed_seed_evaluation(root, native, config, trainer, evaluation, checkpoint)
                    publish()
        if trainer.total_updates > state['saved_updates']:
            save_checkpoint(trainer, checkpoint)
            state['saved_updates'] = trainer.total_updates
        state['phase'] = 'stopped'
    except Exception as error:
        state.update(phase='error', last_error=str(error))
        raise
    finally:
        publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['run', 'check'])
    parser.add_argument('worker_root', type=Path, nargs='?')
    parser.add_argument('--num-envs', type=int, default=NUM_ENVS)
    parser.add_argument('--rollout-steps', type=int, default=ROLLOUT_STEPS)
    parser.add_argument('--updates', type=int, default=0)
    parser.add_argument('--encoder', choices=ENCODERS, default=STRUCTURED)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    parser.add_argument('--eval-every', type=int, default=128)
    args = parser.parse_args()
    if args.operation == 'check':
        import numpy as np

        native = simulator()
        trainer = make_trainer(native, ROOT / 'checkpoints' / '.preflight', encoder=args.encoder, device=args.device)
        cases = []
        for character in native.CHARACTERS:
            env = native.Env()
            env.reset(123, 0, False, character)
            cases.append(env.observe())
        check_policy(native, trainer, np.stack(cases))
        print(json.dumps({'obs': native.OBS_SIZE, 'actions': native.N_ACTIONS, 'characters': native.CHARACTERS,
                          'encoder': trainer.encoder, 'device': str(trainer.device)}))
        return
    if not args.worker_root or not 2 <= args.num_envs <= 512 or args.rollout_steps < 2 or min(args.updates, args.eval_every) < 0:
        parser.error('run requires a worker root, 2–512 environments, ≥2 rollout steps and nonnegative update limits')
    from fleet import worker_roots

    root = args.worker_root.resolve()
    if root not in worker_roots().values():
        parser.error('worker root must be listed in fleet.json')
    os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
    with ProjectLock(root / LOCK):
        (root / STOP).unlink(missing_ok=True)
        train(root, args.num_envs, args.rollout_steps, args.updates,
              encoder=args.encoder, device=args.device, eval_every=args.eval_every)


if __name__ == '__main__':
    main()
