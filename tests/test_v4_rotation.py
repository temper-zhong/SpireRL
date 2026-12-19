"""Exercise V4 turn limits and failure recovery without touching the real GPU/experiments."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dashboard.server import Reports
from scripts import v4_rotation as rotation
from scripts.train_v4 import configuration
from spirerl.pipeline import Pipeline
from supervisor import atomic_json, read_json


class RotationTests(unittest.TestCase):
    def test_probe_turn_persistence_and_exact_fifty_thousand(self):
        counts = {'DEFECT': 1769, 'WATCHER': 4013}
        s = rotation.new_state()
        self.assertEqual(rotation.next_role(s, counts, 50000, set()), 'DEFECT')
        self.assertEqual(s['limits'], {'DEFECT': 3769})
        counts['DEFECT'] += 812
        s = json.loads(json.dumps(s))
        self.assertEqual(rotation.next_role(s, counts, 50000, set()), 'DEFECT')
        self.assertEqual(s['limits']['DEFECT'], 3769)
        s['verified'] = True
        turns = []
        while True:
            role = rotation.next_role(s, counts, 50000, set())
            if not role:
                break
            end = s['limits'][role]
            turns.append((role, end))
            self.assertTrue(0 < end - counts[role] <= 2000)
            counts[role] = end
        self.assertEqual(turns[:3], [('DEFECT', 3769), ('WATCHER', 6013), ('DEFECT', 5769)])
        self.assertEqual(counts, dict(DEFECT=50000, WATCHER=50000))

    def test_idle_timer_is_driven_by_progress(self):
        watch = rotation.Progress(203, 100)
        self.assertEqual(watch.observe(204, 120), 'running')
        self.assertEqual(watch.observe(204, 419), 'running')
        self.assertEqual(watch.observe(204, 420), 'warning')
        self.assertEqual(watch.observe(204, 421), 'stale')
        self.assertEqual(watch.observe(204, 720), 'recover')
        self.assertEqual(watch.observe(204, 749), 'draining')
        self.assertEqual(watch.observe(204, 750), 'terminate')
        resumed = rotation.Progress(204, 0)
        resumed.observe(206, 5)
        self.assertEqual(resumed.observe(206, 305), 'warning')
        self.assertEqual(resumed.observe(207, 309), 'running')
        self.assertEqual(resumed.update-resumed.baseline, 1)

    def test_prefetch_is_suppressed_for_fixed_seed_evaluations(self):
        actor = SimpleNamespace(version=7, sync=lambda t: self.fail('unexpected overlap'))
        trainer = SimpleNamespace(total_updates=7, _gradient_graph=True)
        with Pipeline(None, actor, None, 128, 1) as p:
            p._collect = lambda *args: SimpleNamespace(done=False, version=7, episodes=[1])
            p.next(trainer, lambda: False, before_evaluation=lambda data: bool(data.episodes))
            self.assertIsNone(p.future)

    def test_dashboard_warns_only_for_active_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'reports/search_training_v4'
            atomic_json(d/'manifest.json', configuration())
            atomic_json(d/'rotation.json', dict(rotation.new_state(), phase='warning'))
            atomic_json(d/'DEFECT/progress.json', dict(phase='training'))
            def held(path):
                return path.name == 'coordinator.lock' or path.parent.name == 'DEFECT'
            with patch('dashboard.server.is_lock_held', side_effect=held):
                result = Reports(Path(tmp)).v4_training()
            self.assertEqual([r['phase'] for r in result['lanes']], ['queued', 'stale'])
            self.assertEqual(result['rotation']['reserve_mib'], 1536)


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.mem = stack.enter_context(patch.object(rotation, 'free_memory', return_value=4000))
        self.locked = stack.enter_context(patch.object(rotation, 'locked', return_value=False))
        self.sleep = stack.enter_context(patch.object(rotation.time, 'sleep'))
        self.spawn = stack.enter_context(patch.object(rotation.subprocess, 'Popen'))
        self.config = configuration()
        self.path = self.root / 'rotation.json'

    def commit(self, role, games, updates):
        folder = self.root / role
        folder.mkdir(exist_ok=True)
        (folder/'policy.pt').write_bytes(b'checkpoint')
        atomic_json(folder/'commit.json', dict(encoder='structured-v4', checkpoint='policy.pt',
                    sha256=hashlib.sha256(b'checkpoint').hexdigest(), updates=updates, counts=dict(games=games)))

    def test_probe_commits_before_switching_and_preserves_limit(self):
        self.commit('DEFECT', 1769, 203)
        self.commit('WATCHER', 4013, 342)
        launches = []
        def launch(args, **kwargs):
            s = read_json(self.path)
            role = args[args.index('--worker')+1]
            launches.append((role, s['turn_end']))
            if role == 'WATCHER':
                self.assertTrue(s['verified'])
                (self.root/'stop').touch()
                return SimpleNamespace(poll=lambda: 0, returncode=0)
            self.assertFalse(s['verified'])
            p = SimpleNamespace(returncode=None)
            p.poll = lambda: p.returncode
            def wait(timeout):
                self.assertTrue(read_json(self.path)['verified'])
                self.commit(role, 3769, 448)
                p.returncode = 0
            self.commit(role, 2581, 303)
            atomic_json(self.root/role/'progress.json', dict(learner=dict(run_id=s['run_id']), updates=303))
            p.wait = wait
            return p
        self.spawn.side_effect = launch
        rotation.supervise(self.root, self.config)
        self.assertEqual(launches, [('DEFECT', 3769), ('WATCHER', 6013)])
        self.assertEqual(read_json(self.path)['phase'], 'paused')

    def test_second_process_and_low_memory_are_blocked(self):
        for busy in (True, False):
            self.locked.return_value = busy
            self.mem.return_value = 1535
            self.sleep.side_effect = lambda _: (self.root/'stop').touch()
            rotation.supervise(self.root, self.config)
            self.spawn.assert_not_called()
            (self.root/'stop').unlink()

    def test_stalled_worker_drains_then_is_retried_from_commit(self):
        self.commit('DEFECT', 1769, 203)
        requested = self.root / 'DEFECT/recover.request'
        timers = iter([0, 301, 601, 632])
        def launch(args, **kwargs):
            s = read_json(self.path)
            if self.spawn.call_count > 1:
                self.assertEqual(s['start_games'], 1769)
                self.assertEqual(s['verify_at'], 303)
                self.assertFalse(requested.exists())
                (self.root/'stop').touch()
                return SimpleNamespace(poll=lambda: 0, returncode=0)
            p = SimpleNamespace(returncode=None)
            p.poll = lambda: p.returncode
            def delay(timeout):
                raise subprocess.TimeoutExpired('worker', timeout)
            p.wait = delay
            return p
        def terminate(child, pid):
            self.assertTrue(requested.exists())
            child.returncode = 1
        self.spawn.side_effect = launch
        with patch.object(rotation.time, 'monotonic', side_effect=lambda: next(timers, 633)), \
                patch.object(rotation, 'stop_owned', side_effect=terminate) as stop:
            rotation.supervise(self.root, self.config)
        stop.assert_called_once()
        events = [json.loads(x)['event'] for x in (self.root/'events.jsonl').read_text().splitlines()]
        self.assertEqual(events.count('warning'), 1)
        self.assertIn('recovery_requested', events)
        self.assertIn('retry', events)
        self.assertTrue(any((self.root/'diagnostics').glob('DEFECT*.json')))

    def test_three_failed_recoveries_stop_the_role(self):
        self.spawn.return_value = SimpleNamespace(poll=lambda: 1, returncode=1)
        rotation.supervise(self.root, self.config)
        self.assertEqual(self.spawn.call_count, 4)  # initial attempt + 3 recovery attempts
        self.assertEqual(read_json(self.path)['disabled'], ['DEFECT'])
        self.assertEqual(read_json(self.path)['phase'], 'blocked')

    def test_invalid_checkpoint_never_restarts_from_zero(self):
        self.commit('DEFECT', 1769, 203)
        (self.root/'DEFECT/policy.pt').write_bytes(b'wrong')
        with self.assertRaisesRegex(RuntimeError, 'checkpoint validation failed'):
            rotation.supervise(self.root, self.config)
        self.spawn.assert_not_called()
