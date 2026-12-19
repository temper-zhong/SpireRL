import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from dashboard.server import Handler, Reports, TrainingManager, diagnostic_csv, episode_metrics


class DashboardTests(unittest.TestCase):
    def test_transformer_lanes_are_separate_from_paused_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'reports/search_training_v2'
            new = root / 'reports/search_training_v3'
            old.mkdir(parents=True)
            (old / 'stop').touch()
            (old / 'manifest.json').write_text(json.dumps({'arms': {'DEFECT_A': ['DEFECT', 'baseline']}}))
            reports = Reports(root)
            self.assertIsNone(reports.search_training()['v3'])
            (new / 'WATCHER').mkdir(parents=True)
            (new / 'manifest.json').write_text(json.dumps({'roles': ['WATCHER', 'DEFECT'],
                                                           'shared_games': 2, 'target': 50000}))
            (new / 'WATCHER/progress.json').write_text(json.dumps({
                'phase': 'training', 'heartbeat_at': time.time(), 'counts': {'games': 25}}))
            with patch('dashboard.server.is_lock_held', side_effect=lambda p: new in p.parents):
                result = reports.search_training()
            self.assertEqual([a['phase'] for a in result['arms']], ['stopped'])
            self.assertTrue(result['stop_requested'])
            self.assertEqual(result['v3']['target'], 50000)
            self.assertEqual(result['v3']['lanes'][0]['phase'], 'training')
            self.assertEqual(result['v3']['lanes'][0]['counts']['games'], 25)

    def test_snapshot_exposes_daily_held_out_metrics_without_historical_experiments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'characters/defect/reports'
            directory.mkdir(parents=True)
            (root / 'fleet.json').write_text(json.dumps({'workers': {'DEFECT': 'characters/defect'}}))
            latest = {'update': 512, 'games': 64, 'act2_reached': 15, 'plateau_warning': True}
            (directory / 'headless_structured-v1_evaluation.json').write_text(json.dumps({'latest': latest}))
            snapshot = Reports(root).snapshot()
            self.assertEqual(snapshot['groups'], [])
            self.assertEqual(snapshot['daily_evaluations'], [{'name': '故障机器人', **latest}])

    def test_continuation_replaces_early_counts_and_preserves_evaluations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'reports/headless_lr_ab_example'
            extension = run / 'to_500000_games'
            final = extension / 'final_evaluation_10000'
            final.mkdir(parents=True)
            name = 'lr_0.001'
            early_eval = {'games': 100, 'mean_floor': 9, 'act2_reached': 3, 'wins': 0}
            late_eval = {**early_eval, 'mean_floor': 15, 'act3_reached': 1}
            sources = {
                run / 'manifest.json': {'arms': {name: .001}},
                run / 'summary.json': {'arms': {name: {'attempted': 10, 'evaluation': early_eval}}},
                extension / 'manifest.json': {'arms': {name: {'character': 'DEFECT', 'arm': name}},
                                              'final_attempt_targets': {name: 500000}},
                extension / 'summary.json': {'arms': {name: {'phase': 'complete', 'attempted': 500000}}},
                final / 'summary.json': {'phase': 'complete', 'arms': {name: {
                    'training': {'attempted': 500000}, 'final_evaluation': late_eval}}},
            }
            for path, values in sources.items():
                path.write_text(json.dumps(values), encoding='utf-8')
            reports = Reports(root)
            group, = reports.snapshot()['groups']
            arm, = group['arms']
            self.assertEqual((arm['attempted'], arm['target']), (500000, 500000))
            self.assertEqual(group['evals'][name]['early']['act2'], 3)
            self.assertIsNone(group['evals'][name]['early']['act3'])
            self.assertEqual(group['evals'][name]['final']['act3'], 1)
            # A transient incomplete write should preserve the last readable counters.
            (extension / 'summary.json').write_text('{', encoding='utf-8')
            self.assertEqual(reports.snapshot()['groups'][0]['arms'][0]['attempted'], 500000)

    def test_training_curve_counts_only_the_committed_prefix_after_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run, floors in [('first', [9, 47]), ('resumed', [20])]:
                (root / run).mkdir()
                rows = [json.dumps({'floor': n, 'act': 2 if n >= 17 else 1, 'steps': 12}) for n in floors]
                (root / run / 'seeds-00000001.jsonl').write_text('\n'.join(rows)+'\n', encoding='utf-8')
            row = episode_metrics(root, [('first', 1), ('resumed', 1)])
            self.assertEqual((row['mean_floor'], row['act2'], row['max_floor']), (14.5, 1, 20))
            with self.assertRaises(ValueError):
                episode_metrics(root, [('resumed', 2)])

    def test_old_and_extended_live_csv_rows_keep_entropy_and_kl_aligned(self):
        data = io.StringIO('total_updates,vf_loss,entropy,approx_kl\n'
                           '1,10,0.5,0.01\n'
                           '2,12,legacy,0,0,0,0,0,0,0.6,0.02\n'
                           '3,4\n')
        rows = diagnostic_csv(data)
        self.assertEqual([(r['entropy'], r['approx_kl']) for r in rows], [(0.5, 0.01), (0.6, 0.02)])

    def test_speed_requires_distinct_recent_heartbeats(self):
        reports = Reports(Path('.'))
        first = dict(phase='training', heartbeat_at=100, decisions=1000, attempted=10)
        self.assertEqual(reports.speed('a', first, 100), {})
        self.assertEqual(reports.speed('a', first, 110), {})
        second = dict(first, heartbeat_at=110, decisions=2000, attempted=13)
        self.assertEqual(reports.speed('a', second, 110), {'steps_s': 100, 'games_min': 18})
        self.assertEqual(reports.speed('a', second, 500), {})

    def test_newer_progress_json_overrides_stale_summary_and_stopped_fleet_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'reports/headless_continuous_example'
            arm_dir = run / 'IRONCLAD_A'
            arm_dir.mkdir(parents=True)
            now = time.time()
            (run / 'manifest.json').write_text(json.dumps({
                'milestone_games': 50000,
                'arms': {'IRONCLAD_A': {'character': 'IRONCLAD', 'arm': 'A', 'reward': 'baseline', 'snapshot': 'IRONCLAD_A/start.pt'}},
                'final_attempt_targets': {'IRONCLAD_A': 1000000},
            }), encoding='utf-8')
            (run / 'summary.json').write_text(json.dumps({
                'phase': 'stopped',
                'heartbeat_at': now - 600,
                'arms': {'IRONCLAD_A': {'phase': 'complete', 'attempted': 1000000, 'heartbeat_at': now - 600}},
            }), encoding='utf-8')
            (arm_dir / 'progress.json').write_text(json.dumps({
                'phase': 'training', 'attempted': 1000500, 'heartbeat_at': now,
            }), encoding='utf-8')

            reports = Reports(root, trainer=TrainingManager(root))
            arm = reports.snapshot()['groups'][0]['arms'][0]
            self.assertEqual(arm['attempted'], 1000500)
            self.assertEqual(arm['phase'], 'training')
            self.assertTrue(arm['can_train'])
            self.assertFalse(arm['training_active'])

    def test_http_training_api_starts_and_stops_branch_worker(self):
        def call_handler(server, method, path, body=None):
            raw = json.dumps(body).encode() if body is not None else b''
            handler = Handler.__new__(Handler)
            handler.path = path
            handler.headers = {'Content-Length': str(len(raw))} if body is not None else {}
            handler.rfile = io.BytesIO(raw)
            handler.wfile = io.BytesIO()
            handler.server = server
            status = {}
            handler.send_response = lambda code, message=None: status.setdefault('code', code)
            handler.send_header = lambda k, v: None
            handler.end_headers = lambda: None
            handler.send_error = lambda code, message=None: status.setdefault('code', code)
            handler.log_error = lambda *args: None
            getattr(handler, f'do_{method}')()
            text = handler.wfile.getvalue().decode('utf-8')
            return status['code'], json.loads(text) if text else None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'reports/headless_continuous_example'
            arm_dir = run / 'IRONCLAD_A'
            arm_dir.mkdir(parents=True)
            (run / 'manifest.json').write_text(json.dumps({
                'milestone_games': 50000,
                'arms': {'IRONCLAD_A': {'character': 'IRONCLAD', 'arm': 'A', 'reward': 'baseline', 'snapshot': 'IRONCLAD_A/start.pt'}},
                'final_attempt_targets': {'IRONCLAD_A': 1000000},
            }), encoding='utf-8')
            (run / 'summary.json').write_text(json.dumps({
                'phase': 'complete',
                'arms': {'IRONCLAD_A': {'phase': 'complete', 'attempted': 1000000, 'heartbeat_at': time.time() - 500}},
            }), encoding='utf-8')

            trainer = TrainingManager(root)
            reports = Reports(root, trainer=trainer)
            server = types.SimpleNamespace(trainer=trainer, reports=reports)

            def fake_spawn(directory, arm_name, log_path):
                code = (
                    "import sys, time\n"
                    "from pathlib import Path\n"
                    f"sys.path.insert(0, {repr(str(Path(__file__).resolve().parents[1]))})\n"
                    "from supervisor import ProjectLock, atomic_json\n"
                    "arm_dir = Path(sys.argv[1]) / sys.argv[2]\n"
                    "with ProjectLock(arm_dir / 'worker.lock'):\n"
                    "    atomic_json(arm_dir / 'progress.json', {'phase': 'training', 'attempted': 1000010, 'heartbeat_at': time.time()})\n"
                    "    while not (arm_dir / 'stop').exists():\n"
                    "        time.sleep(0.05)\n"
                    "    atomic_json(arm_dir / 'progress.json', {'phase': 'stopped', 'attempted': 1000020, 'heartbeat_at': time.time()})\n"
                )
                return subprocess.Popen([sys.executable, '-c', code, str(directory), arm_name])

            try:
                with patch.object(trainer, '_spawn_worker', side_effect=fake_spawn):
                    code, started = call_handler(
                        server, 'POST', '/api/training',
                        {'group': 'main', 'arm': 'IRONCLAD_A', 'action': 'start'},
                    )
                    self.assertEqual(code, 200)
                    self.assertTrue(started['ok'])
                    self.assertEqual(started['status'], 'starting')

                    deadline = time.monotonic() + 5
                    arm = None
                    while time.monotonic() < deadline:
                        _, snap = call_handler(server, 'GET', '/api/snapshot')
                        arm = snap['groups'][0]['arms'][0]
                        if arm['phase'] == 'training':
                            break
                        time.sleep(0.05)
                    self.assertEqual(arm['phase'], 'training')
                    self.assertTrue(arm['training_active'])
                    self.assertEqual(arm['attempted'], 1000010)

                    code, stopped = call_handler(
                        server, 'POST', '/api/training',
                        {'group': 'main', 'arm': 'IRONCLAD_A', 'action': 'stop'},
                    )
                    self.assertEqual(code, 200)
                    self.assertTrue(stopped['ok'])
                    self.assertEqual(stopped['status'], 'stopped')

                    _, after_snap = call_handler(server, 'GET', '/api/snapshot')
                    after = after_snap['groups'][0]['arms'][0]
                    self.assertEqual(after['phase'], 'stopped')
                    self.assertFalse(after['training_active'])
                    self.assertEqual(after['attempted'], 1000020)

                    bad_code, bad_body = call_handler(
                        server, 'POST', '/api/training',
                        {'group': 'main', 'arm': 'UNKNOWN', 'action': 'start'},
                    )
                    self.assertEqual(bad_code, 400)
                    self.assertFalse(bad_body['ok'])
            finally:
                for entry in list(trainer.processes.values()):
                    if entry['process'].poll() is None:
                        entry['process'].kill()
                        entry['process'].wait()

    def test_continuous_flag_ignores_target_and_respects_arm_stop(self):
        scripts_dir = str(Path(__file__).resolve().parents[1] / 'scripts')
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import headless_continuous_fleet as fleet_runner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm_dir = root / 'IRONCLAD_A'
            stage1 = arm_dir / '000001'
            stage1.mkdir(parents=True)
            (arm_dir / 'start.pt').write_bytes(b'init')
            (stage1 / 'policy_0.pt').write_bytes(b'done')
            (stage1 / 'complete.json').write_text(json.dumps({
                'counts': {'attempted': 100, 'completed': 100, 'truncated': 0, 'wins': 0, 'decisions': 500},
                'update': 10,
                'checkpoint': 'IRONCLAD_A/000001/policy_0.pt',
                'slot': 0,
                'histories': [],
                'phase': 'complete',
                'milestone': 1,
                'previous_counts': {'attempted': 50, 'completed': 50, 'truncated': 0, 'wins': 0, 'decisions': 250},
                'target_attempted': 100,
                'completed_at': 100.0,
                'checkpoint_sha256': 'x',
            }), encoding='utf-8')
            (root / 'manifest.json').write_text(json.dumps({
                'arms': {
                    'IRONCLAD_A': {
                        'character': 'IRONCLAD', 'arm': 'A', 'reward': 'baseline',
                        'initial_counts': {'attempted': 50, 'completed': 50, 'truncated': 0, 'wins': 0, 'decisions': 250},
                        'initial_updates': 5, 'snapshot': 'IRONCLAD_A/start.pt', 'seed_base': 1 << 40,
                    },
                },
                'milestone_games': 50,
                'final_attempt_targets': {'IRONCLAD_A': 100},
            }), encoding='utf-8')

            calls = []

            def fake_train(native, config, start, output, variant, seed, **kwargs):
                calls.append({'games': kwargs['games'], 'start': start})
                kwargs['stop_requested']()
                (arm_dir / 'stop').write_text('{}', encoding='utf-8')
                trainer = types.SimpleNamespace(total_updates=12)
                metrics = {
                    'start_updates': 10, 'end_updates': 12, 'decisions': 20, 'attempted': 5,
                    'completed': 5, 'truncated': 0, 'wins': 0, 'seed_history': 'h/s', 'episode_history': 'h/e',
                    'seed_run_id': 'run1',
                }
                kwargs['commit_checkpoint'](trainer, metrics)
                return trainer, metrics

            with patch.object(fleet_runner, 'worker_roots', return_value={'IRONCLAD': root}), \
                 patch.object(fleet_runner, 'simulator', return_value=object()), \
                 patch.object(fleet_runner, 'save_checkpoint', lambda trainer, path: path.write_bytes(b'ckpt')), \
                 patch.object(fleet_runner, 'train_branch', side_effect=fake_train):
                (root / 'project.json').write_text(json.dumps({'initial_experiment': {'character': 'IRONCLAD'}}), encoding='utf-8')
                fleet_runner.train_forever(root, 'IRONCLAD_A', continuous=True)

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['games'], 50)
            self.assertEqual(calls[0]['start'], stage1 / 'policy_0.pt')
            progress = json.loads((arm_dir / 'progress.json').read_text(encoding='utf-8'))
            self.assertEqual(progress['phase'], 'stopped')
            self.assertEqual(progress['attempted'], 105)


if __name__ == '__main__':
    unittest.main()
