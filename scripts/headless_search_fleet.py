"""Run six fresh structured-v2 PPO policies with curriculum starts and an online search teacher."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supervisor import ProjectLock, atomic_json

REPORT = ROOT / 'reports' / 'search_training_v2'
TRAINING_REVISION = 5
ARMS = {
    'IRONCLAD_A': ('IRONCLAD', 'baseline'), 'THE_SILENT_A': ('THE_SILENT', 'baseline'),
    'DEFECT_A': ('DEFECT', 'baseline'), 'DEFECT_B': ('DEFECT', 'v2'),
    'WATCHER_A': ('WATCHER', 'baseline'), 'WATCHER_B': ('WATCHER', 'v2'),
}
SETTINGS = {
    'encoder': 'structured-v2', 'device': 'cpu', 'target': 1_000_000, 'num_envs': 32, 'horizon': 64,
    'start_share': 0.25, 'start_max': 5, 'thin_share': 0.15,
    'candidates': 3, 'lookahead_steps': 8, 'value_weight': 0.5, 'teacher_interval': 2, 'teacher_batch_size': 1,
    'distill_epochs': 1, 'distill_lr': 0.0001, 'report_games': 1000, 'eval_interval': 25000, 'eval_games': 64,
}


def load(path, default=None):
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_bytes())


def arm_settings(manifest, name):
    settings = dict(manifest['settings'])
    settings['device'] = manifest.get('arm_devices', {}).get(name, settings['device'])
    for key in ('learning_rate', 'strategic_lambda', 'kl_lr_target'):
        if key in settings:
            value = settings[key]
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not (0 <= value <= 1 if key == 'strategic_lambda' else value > 0)):
                raise ValueError(f'Invalid {key}: {value}')
    return settings


def publish_progress(path, row):
    """A Windows reader may temporarily block replacement of a disposable status file."""
    try:
        atomic_json(path, row)
    except PermissionError as error:
        print(f'Progress write deferred: {error}', file=sys.stderr, flush=True)
        return False
    return True


def feature_backend(native_features):
    """An old simulator build can still run using the Python feature packer."""
    from headless import MODULE_DIR

    if native_features is False:
        return None
    if native_features is not True and native_features != 'auto':
        raise ValueError('native_features must be true, false or "auto"')
    sys.path.insert(0, str(MODULE_DIR))
    try:
        import sts_features
        return sts_features
    except ModuleNotFoundError as error:
        if error.name != 'sts_features':
            raise
        if native_features is True:
            raise RuntimeError('Build sts_features with scripts/build_headless.ps1') from error
        return None
    finally:
        sys.path.pop(0)


class CpuRolloutPolicy:
    """Keep step-by-step inference on the CPU while the learner updates on CUDA."""

    def __init__(self, trainer, *, native_features=False):
        from copy import deepcopy
        import torch
        from headless import ATTENTIVE

        self.backend = feature_backend(native_features) if trainer.encoder == ATTENTIVE else None
        self.device = torch.device('cpu')
        self.encode = trainer.encode
        self.n_actions = trainer.n_actions
        self.gamma = trainer.gamma
        self.shared = deepcopy(trainer.shared).cpu().requires_grad_(False).eval()
        self.policy_head = deepcopy(trainer.policy_head).cpu().requires_grad_(False).eval()
        self.value_head = deepcopy(trainer.value_head).cpu().requires_grad_(False).eval()
        if trainer.device.type == 'cuda':
            # The only persistent state of these networks is their parameters.
            # Give the frozen copy one contiguous destination for all three modules.
            parameters = self._parameters(self)
            self.flat = torch.nn.utils.parameters_to_vector(parameters).pin_memory()
            torch.nn.utils.vector_to_parameters(self.flat, parameters)
            self.ready = torch.cuda.Event()
        self._refresh_lookups()

    @staticmethod
    def _parameters(policy):
        return [p for m in (policy.shared, policy.policy_head, policy.value_head) for p in m.parameters()]

    def _refresh_lookups(self):
        from spirerl.policy import EntityFeatures

        for module in self.shared.modules():
            if isinstance(module, EntityFeatures):
                module.refresh_lookup()
        if self.backend is not None:
            self.shared[0].refresh_native_encoder(self.backend)

    def begin_sync(self, trainer):
        """No rollout may read the snapshot until finish_sync returns."""
        import torch

        if hasattr(self, 'flat'):
            with torch.no_grad():
                weights = torch.nn.utils.parameters_to_vector(self._parameters(trainer))
                self.flat.copy_(weights, non_blocking=True)
                self.ready.record(torch.cuda.current_stream(trainer.device))
        else:
            self.shared.load_state_dict(trainer.shared.state_dict())
            self.policy_head.load_state_dict(trainer.policy_head.state_dict())
            self.value_head.load_state_dict(trainer.value_head.state_dict())

    def finish_sync(self):
        if hasattr(self, 'ready'):
            self.ready.synchronize()
        self._refresh_lookups()

    def sync(self, trainer):
        self.begin_sync(trainer)
        self.finish_sync()

    def features(self, observations):
        import torch

        return self.shared(torch.as_tensor(observations, dtype=torch.float32))


class SearchTeacher:
    def __init__(self, native, trainer, reward, config, settings, *, rollout_policy=None):
        import numpy as np
        from spirerl.policy import predict_head
        from spirerl.traversal import TraversalPolicy

        self.np = np
        self.trainer = trainer
        self.settings = settings
        self.batch_size = settings.get('teacher_batch_size', 1)
        if type(self.batch_size) is not int or self.batch_size not in (1, 2, 4, 8):
            raise ValueError('teacher_batch_size must be 1, 2, 4 or 8')
        self.pending = 0
        self.tick = self.next_slot = 0
        self.examples = []
        self.last_kl = None
        self.native_env = None
        self.search_seconds = 0.0
        self.in_combat = native.OBS_LAYOUT['global'][0] + 7
        self.input_state = native.OBS_LAYOUT['player'][0] + 7
        inference = rollout_policy if rollout_policy is not None else trainer

        def logits(obs):
            return predict_head(inference, obs).cpu().numpy()

        def values(obs):
            return predict_head(inference, obs, value=True).cpu().numpy()

        self.planner = TraversalPolicy(
            native, logits, candidates=settings['candidates'], rollout_steps=settings['lookahead_steps'],
            discard_limit=config.get('fixed_discard_adjustment_limit'), predict_values=values,
            reward=reward, gamma=trainer.gamma, value_weight=settings['value_weight'],
        )

    def __call__(self, obs, masks, logits):
        self.tick += 1
        if self.tick % self.settings['teacher_interval']:
            return
        # Accrue one opportunity at the original interval. Only a count can
        # cross rollout boundaries. Never keep states or logits across updates.
        opportunities = self.settings.get('teacher_opportunities', 1)
        self.planner.stats['teacher_budget'] += opportunities
        self.pending += opportunities
        size = min(self.batch_size, len(obs))
        if self.pending < size:
            return
        # Unfilled attempts expire. In particular, switching to the single
        # final environment must not cause multiple interventions in one game.
        self.pending = 0
        slots = self.np.flatnonzero((obs[:, self.in_combat] == 1) & (obs[:, self.input_state] == 1)
                                    & (masks.sum(axis=1) > 1))
        if not len(slots):
            return
        first = slots.searchsorted(self.next_slot)
        selected = slots[(first + self.np.arange(min(size, len(slots)))) % len(slots)]
        self.next_slot = (int(selected[-1]) + 1) % len(obs)
        self.planner.stats.update(teacher_batches=1, teacher_attempts=len(selected))
        scores = logits.detach().cpu().numpy()[selected]
        legal = masks[selected]
        start = time.perf_counter()
        actions, searched = self.planner.choose_many(self.native_env, selected, scores, legal, return_searched=True)
        self.search_seconds += time.perf_counter() - start
        for i, (slot, action, used) in enumerate(zip(selected, actions, searched, strict=True)):
            if not used:
                continue
            if not 0 <= action < len(legal[i]) or not legal[i, action]:
                raise RuntimeError('Search teacher returned an illegal action')
            greedy = self.np.where(legal[i], scores[i], -self.np.inf).argmax()
            # Advanced indexing above copied the original masks and priors.
            self.examples.append((obs[slot].copy(), legal[i], action, action != greedy, scores[i]))
            # Only real searches force the action and suppress PPO policy gradients.
            masks[slot] = False
            masks[slot, action] = True

    def teach(self):
        self.last_kl = None
        if not self.examples:
            return 0, None
        rows = self.examples
        obs, masks, actions, changed, prior = [self.np.asarray(col) for col in zip(*rows)]
        weights = 1.0 + changed.astype(self.np.float32)
        loss, self.last_kl = self.trainer.teach_online(
            obs, masks, actions, weights, prior, epochs=self.settings['distill_epochs'],
            anchor_weight=self.settings.get('anchor_weight', 2.0), learning_rate=self.settings['distill_lr'])
        if not math.isfinite(loss) or not math.isfinite(self.last_kl):
            raise RuntimeError('Non-finite distillation loss')
        self.examples = []
        return len(rows), loss


def count_episodes(episodes):
    counts = Counter()
    for game in episodes:
        counts.update(games=1, floors=int(game['floor']), act2=int(game['act'] >= 2), act3=int(game['act'] >= 3),
                      wins=int(game['won']), truncated=int(game['truncated']),
                      extra_cards=int(bool(game.get('start_cards'))), thin=int(bool(game.get('start_thin'))))
    return counts


def add_openings(totals, episodes):
    for game in episodes:
        kind = 'extra' if game.get('start_cards') else 'thin' if game.get('start_thin') else 'standard'
        totals[kind].update(games=1, act2=int(game['act'] >= 2), act3=int(game['act'] >= 3),
                            wins=int(game['won']), truncated=int(game['truncated']))


def opening_totals(dest, commit):
    from seed_history import read_records

    saved = commit.get('openings')
    totals = {kind: Counter((saved or {}).get(kind, {})) for kind in ('standard', 'extra', 'thin')}
    if not saved:
        # Migrate pre-revision-2 summaries from committed prefixes only.
        for session, journal in commit.get('journals', {}).items():
            records = read_records(dest / 'sessions' / session / 'episodes')
            add_openings(totals, islice(records, journal['episodes']))
    if sum(group['games'] for group in totals.values()) != commit.get('counts', {}).get('games', 0):
        raise RuntimeError('Opening counts disagree with the saved checkpoint')
    return totals


def train(directory, name):
    import numpy as np
    import torch
    from fleet import worker_roots
    from headless import check_policy, make_trainer, rollout, save_checkpoint, simulator, training_environment, update_ppo
    from headless_reward_ab import evaluate, summarize
    from headless_reward_fleet import evaluation_panel
    from spirerl.rewards import get_reward
    from seed_history import SeedHistory, count_closed_records

    manifest = load(directory / 'manifest.json')
    settings = arm_settings(manifest, name)
    if min(settings['distill_epochs'], settings['teacher_interval']) < 1 or settings['horizon'] < 2:
        raise ValueError('Require positive distillation epochs and teacher interval, and a horizon of at least 2')
    character, variant = manifest['arms'][name]
    target = settings['target']
    root = worker_roots()[character]
    config = load(root / 'project.json')['initial_experiment']
    config.update({k: settings[k] for k in ('start_share', 'start_max', 'thin_share')})
    if character == 'THE_SILENT':
        config['fixed_discard_adjustment_limit'] = 5
    os.environ['SPIRE_CHARACTER'] = character
    native = simulator()
    dest = directory / name
    commit_path = dest / 'commit.json'
    commit = load(commit_path, {})
    counts = Counter(commit.get('counts', {}))
    search_totals = Counter(commit.get('search', {}))
    window = Counter(commit.get('window', {}))
    history = commit.get('history', [])
    saved = counts['games']
    resumed_games = saved
    prior_sessions = list((dest / 'sessions').glob('*'))
    resumed_starts = sum(count_closed_records(p / 'starts') for p in prior_sessions)
    prior_endings = sum(count_closed_records(p / 'episodes') for p in prior_sessions)
    counts['seed_starts'] = resumed_starts
    counts['seed_endings'] = prior_endings
    counts['rolled_back_episodes'] = prior_endings - saved
    if prior_endings < saved:
        raise RuntimeError('Missing episode records for committed games')
    journals = commit.get('journals', {})
    openings = opening_totals(dest, commit)
    for session_id, committed in journals.items():
        for kind in ('starts', 'episodes'):
            if count_closed_records(dest / 'sessions' / session_id / kind) < committed[kind]:
                raise RuntimeError(f'Missing committed {kind} for {session_id}')
    last_seed = commit.get('last_seed')
    role_number = list(worker_roots()).index(character)
    generation_file = dest / 'generation.json'
    generation = load(generation_file, {'next': 0})['next']
    # Reserve a disjoint seed range even if a process dies before its first checkpoint.
    atomic_json(generation_file, {'next': generation + 1})
    seed = (1 << 50) + list(ARMS).index(name) * (1 << 46) + generation * (1 << 32)
    torch.manual_seed(1009 * role_number + generation)
    np.random.seed((1009 * role_number + generation) % (2**32))
    model = dest / (commit['checkpoint'] if commit else 'initial.pt')
    if commit and not model.is_file():
        raise RuntimeError(f'Missing committed model: {model}')
    trainer = make_trainer(native, model, encoder=settings['encoder'], device=settings['device'],
                           character=character, resume_training=True)
    if trainer.total_updates != commit.get('updates', 0):
        raise RuntimeError('Model update disagrees with the saved counters')
    if 'learning_rate' in settings:
        trainer.set_lr(settings['learning_rate'])
    ppo_options = {k: settings[k] for k in ('strategic_lambda', 'kl_lr_target') if k in settings}
    ppo_settings = dict(learning_rate=trainer.get_lr(), **ppo_options)
    trainer.cuda_graph_ppo = trainer.device.type == 'cuda' and settings.get('cuda_graph_ppo', True)
    use_native = settings.get('native_features', 'auto')
    cpu_policy = (CpuRolloutPolicy(trainer, native_features=use_native)
                  if trainer.device.type == 'cuda' or use_native is True else None)
    native_features = cpu_policy is not None and cpu_policy.backend is not None
    rollout_policy = cpu_policy if cpu_policy is not None else trainer
    reward = get_reward(variant, native)
    teacher = SearchTeacher(native, trainer, reward, config, settings, rollout_policy=rollout_policy)
    held_out = evaluation_panel(root, config, settings['eval_games'])
    panel_path = dest / 'evaluation_seeds.json'
    if panel_path.exists():
        if load(panel_path) != held_out:
            raise RuntimeError('Held-out seeds changed since this experiment started')
    else:
        atomic_json(panel_path, held_out)
    last_eval = commit.get('evaluation')
    previous_step = counts['decisions']
    started = time.monotonic()
    diagnostics = commit.get('diagnostics', {})
    timings = {}
    stop = lambda: (directory / 'stop').exists() or (dest / 'stop').exists()

    def status(phase):
        publish_progress(dest / 'progress.json', {
            'training_revision': TRAINING_REVISION, 'generation': generation, 'teacher_batch_size': teacher.batch_size,
            'openings': openings, 'ppo': ppo_settings,
            'phase': phase, 'character': character, 'reward': variant, 'pid': os.getpid(), 'heartbeat_at': time.time(),
            'device': str(trainer.device), 'rollout_device': str(rollout_policy.device),
            'cuda_graph_ppo': getattr(trainer, '_gradient_graph', None) is not None,
            'target': target, 'saved': saved, 'updates': trainer.total_updates, 'counts': dict(counts),
            'window': dict(window), 'last_seed': last_seed,
            'timings_ms': timings,
            'native_features': native_features,
            'search': dict(search_totals + teacher.planner.stats), 'diagnostics': diagnostics, 'evaluation': last_eval,
            'steps_s': round((counts['decisions'] - previous_step) / max(0.001, time.monotonic() - started)),
        })

    def checkpoint():
        nonlocal saved, commit
        start = time.perf_counter()
        filename = 'policy_1.pt' if commit.get('checkpoint') == 'policy_0.pt' else 'policy_0.pt'
        save_checkpoint(trainer, dest / filename)
        commit = {'checkpoint': filename, 'updates': trainer.total_updates, 'counts': dict(counts),
                  'training_revision': TRAINING_REVISION, 'teacher_batch_size': teacher.batch_size,
                  'native_features': native_features, 'openings': openings,
                  'search': dict(search_totals + teacher.planner.stats), 'window': dict(window),
                  'history': history, 'evaluation': last_eval, 'diagnostics': diagnostics,
                  'journals': journals, 'last_seed': last_seed}
        atomic_json(commit_path, commit)
        saved = counts['games']
        timings['checkpoint'] = round(1000 * (time.perf_counter() - start), 2)

    def assess():
        status('evaluating')
        snapshot = dest / 'evaluations' / f'{generation:06}-{trainer.total_updates:08}.pt'
        save_checkpoint(trainer, snapshot)
        start = time.perf_counter()
        rows = evaluate(native, config, trainer, held_out, multiselect_guard=True)
        elapsed = time.perf_counter() - start
        active = sum(row['steps'] for row in rows)
        atomic_json(snapshot.with_suffix('.json'), rows)
        return {**summarize(rows), 'act3': sum(r['act'] >= 3 for r in rows),
                'seconds': round(elapsed, 3), 'decisions': active,
                'skipped_slots': len(rows) * max(row['steps'] for row in rows) - active,
                'training_revision': TRAINING_REVISION, 'checkpoint': snapshot.relative_to(dest).as_posix(),
                'checkpoint_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                'attempted': counts['games'], 'update': trainer.total_updates}

    status('starting')
    with ExitStack() as stack:
        session = dest / 'sessions' / f'{generation:06}'
        starts = stack.enter_context(SeedHistory(session / 'starts', name))
        endings = stack.enter_context(SeedHistory(session / 'episodes', name))
        env = None
        while counts['games'] < target and not stop():
            remaining = target - counts['games']
            n = settings['num_envs'] if remaining >= settings['num_envs'] else 1
            if env is None or len(env.obs) != n:
                base = seed if env is None else seed + (1 << 31)
                env = training_environment(native, config, n, base, starts, multiselect_guard=True)
                teacher.native_env = env.env.env
                check_policy(native, rollout_policy, env.obs)
            teacher.search_seconds = 0.0
            # Construction already copied the first snapshot. Later copies
            # finish before the end of the preceding iteration.
            t1 = time.perf_counter()
            batch, episodes = rollout(env, rollout_policy, settings['horizon'], native.OBS_LAYOUT['global'][0], stop,
                                      reward=reward, episode_limit=remaining - n + 1, search_teacher=teacher,
                                      pin_observations=trainer.device.type == 'cuda')
            t2 = time.perf_counter()
            if len(batch) >= 2:
                stats = update_ppo(trainer, batch, **ppo_options)
                t3 = time.perf_counter()
                examples, loss = teacher.teach()
                t4 = time.perf_counter()
                if cpu_policy is not None:
                    cpu_policy.begin_sync(trainer)
                submitted = time.perf_counter()
                timings.update(sync=0.0, rollout=round(1000 * (t2 - t1), 2),
                               search=round(1000 * teacher.search_seconds, 2), ppo=round(1000 * (t3 - t2), 2),
                               distill=round(1000 * (t4 - t3), 2))
                diagnostics = {k: float(stats[k]) for k in (
                    'pg_loss', 'vf_loss', 'approx_kl', 'normalized_entropy', 'clip_fraction',
                    'lr', 'early_stop', 'peak_choice_kl', 'min_lr_scale') if k in stats}
                if loss is not None:
                    diagnostics.update(distill_loss=loss, distill_kl=teacher.last_kl)
            else:
                # A final game or a stop can land on the first step of a single-slot rollout.
                teacher.examples.clear()
                examples, loss = 0, None
                counts['untrained_decisions'] += len(batch)
            endings.append_records([{k: r[k] for k in ('seed', 'floor', 'act', 'steps', 'won', 'lost',
                                                       'truncated', 'start_cards', 'start_thin') if k in r} for r in episodes])
            delta = count_episodes(episodes)
            add_openings(openings, episodes)
            counts.update(delta)
            if episodes:
                last_seed = str(episodes[-1]['seed'])
            counts['seed_starts'] = resumed_starts + starts.total_records
            counts['seed_endings'] = prior_endings + endings.total_records
            if endings.total_records != counts['games'] - resumed_games:
                raise RuntimeError('Episode seed journal disagrees with the training count')
            journals[session.name] = {'starts': starts.total_records, 'episodes': endings.total_records,
                                      'training_revision': TRAINING_REVISION, 'teacher_batch_size': teacher.batch_size,
                                      'native_features': native_features, 'ppo': ppo_settings}
            window.update(delta)
            counts.update(decisions=len(batch), distill_examples=examples, distill_updates=int(examples > 0))
            if cpu_policy is not None and len(batch) >= 2:
                # Episode logging above does not read either model. Fence the
                # copy before cached features, evaluation or a new rollout.
                waiting = time.perf_counter()
                cpu_policy.finish_sync()
                timings['sync'] = round(1000 * (submitted - t4 + time.perf_counter() - waiting), 2)
            if counts['games'] > target:
                raise RuntimeError('Training exceeded the episode target')
            record_window = window['games'] >= settings['report_games'] or counts['games'] == target
            eval_at = last_eval['attempted'] if last_eval else 0
            if (counts['games'] == target or (not last_eval and record_window)
                    or counts['games'] // settings['eval_interval'] > eval_at // settings['eval_interval']):
                last_eval = assess()
                record_window = True
            if record_window:
                history.append({'attempted': counts['games'], 'update': trainer.total_updates,
                                **dict(window), 'distill_loss': loss,
                                'evaluation': last_eval if last_eval and last_eval['attempted'] == counts['games'] else None})
                window.clear()
            if trainer.total_updates == 1 or trainer.total_updates % 16 == 0 or record_window:
                checkpoint()
            status('training')
    if commit.get('updates') != trainer.total_updates or commit.get('counts', {}).get('decisions') != counts['decisions']:
        checkpoint()
    status('complete' if counts['games'] == target else 'stopped')


def run(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with ProjectLock(directory / 'coordinator.lock'):
        path = directory / 'manifest.json'
        if not path.exists():
            atomic_json(path, {'created': time.time(), 'settings': SETTINGS, 'arms': ARMS})
        manifest = load(path)
        processes = {}
        failures = Counter()
        launched_at_update = {}
        while True:
            stop = (directory / 'stop').exists()
            done = 0
            for name in manifest['arms']:
                dest = directory / name
                dest.mkdir(exist_ok=True)
                child = processes.get(name)
                if child and child.poll() is None:
                    continue
                if child:
                    committed = load(dest / 'commit.json', {})
                    if committed.get('updates', 0) > launched_at_update[name] or not child.returncode:
                        failures[name] = 0
                    if child.returncode:
                        failures[name] += 1
                    processes.pop(name)
                elif (dest / 'worker.lock').exists():
                    # A worker can survive its coordinator. Let it retain ownership and finish its journal.
                    try:
                        with ProjectLock(dest / 'worker.lock'):
                            pass
                    except RuntimeError:
                        continue
                progress = load(dest / 'progress.json', {})
                committed = load(dest / 'commit.json', {})
                if committed.get('counts', {}).get('games', 0) >= manifest['settings']['target']:
                    if progress.get('phase') != 'complete':
                        publish_progress(dest / 'progress.json', {
                            **progress, 'phase': 'complete', 'heartbeat_at': time.time(),
                            'counts': committed['counts'], 'saved': committed['counts']['games'],
                            'updates': committed['updates'], 'evaluation': committed.get('evaluation')})
                    done += 1
                    continue
                if failures[name] >= 3 and progress.get('phase') != 'failed':
                    publish_progress(dest / 'progress.json', {**progress, 'phase': 'failed', 'heartbeat_at': time.time(),
                                                         'error': '训练进程连续异常退出，请查看 worker.log'})
                if stop or (dest / 'stop').exists() or failures[name] >= 3:
                    done += 1
                    continue
                launched_at_update[name] = committed.get('updates', 0)
                with (dest / 'worker.log').open('a', encoding='utf-8') as log:
                    processes[name] = subprocess.Popen(
                        [sys.executable, '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                         '--directory', str(directory), '--worker', name], cwd=ROOT,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if done == len(manifest['arms']):
                return
            time.sleep(4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=REPORT)
    parser.add_argument('--worker', choices=ARMS)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.worker:
        dest = directory / args.worker
        settings = arm_settings(load(directory / 'manifest.json'), args.worker)
        cuda_python = ROOT / '.venv-cuda/Scripts/python.exe'
        if settings['device'] == 'cuda' and Path(sys.executable).resolve() != cuda_python.resolve():
            # The existing coordinator can keep supervising the worker from the CPU environment.
            if not cuda_python.is_file():
                raise RuntimeError(f'Missing CUDA environment: {cuda_python}')
            child = subprocess.run(
                [str(cuda_python), '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                 '--directory', str(directory), '--worker', args.worker], cwd=ROOT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            raise SystemExit(child.returncode)
        with ProjectLock(dest / 'worker.lock'):
            try:
                train(directory, args.worker)
            except Exception as error:
                row = load(dest / 'progress.json', {})
                publish_progress(dest / 'progress.json', {**row, 'phase': 'failed', 'error': str(error),
                                                     'heartbeat_at': time.time()})
                raise
    else:
        run(directory)
