import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from dashboard.server import Handler, LocalServer, Reports, TrainingManager, V6_BASE, V6_HOLDOUT, V6_RUNS


class V6DashboardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.trainer = TrainingManager(self.root)
        self.reports = Reports(self.root, self.trainer)
        for path in (V6_BASE, Path('.venv-cuda/Scripts/python.exe')):
            (self.root / path).parent.mkdir(parents=True)
            (self.root / path).write_bytes(b'base')

    def test_report_uses_matching_weights_and_independent_seeds(self):
        self.assertEqual(self.reports.v6_training()['runs'], [])
        directory = self.root / V6_HOLDOUT
        directory.mkdir()
        order = self.root / 'reports/spirenet_watcher_20261218/watcher_order.pt'
        order.parent.mkdir()
        order.write_bytes(b'order')
        sha = hashlib.sha256(b'order').hexdigest()
        manifest = dict(parent_sha256=hashlib.sha256(b'base').hexdigest(),
                        training_seeds=[1, 2], seeds=[3, 4], epochs=24)
        (directory / 'manifest.json').write_text(json.dumps(manifest))
        (directory / 'fit.json').write_text(json.dumps(dict(sha256=sha, epoch=20)))
        (directory / 'summary.json').write_text(json.dumps(dict(
            sha256=sha, parent=dict(games=2), student=dict(games=2, wins=0), changes=dict(n=2))))
        run, = self.reports.v6_training()['runs']
        self.assertTrue(run['original'] and run['weights_ok'])
        self.assertEqual(run['fit']['epoch'], 20)
        self.assertEqual(run['summary']['student']['wins'], 0)
        self.assertNotIn('verification', run)
        self.assertNotIn('training_seeds', run)
        order.write_bytes(b'replaced')
        self.assertFalse(self.reports.v6_training()['runs'][0]['weights_ok'])
        manifest.update(training_seeds=[1, 2, 3])
        (directory / 'manifest.json').write_text(json.dumps(manifest))
        bad, = self.reports.v6_training()['runs']
        self.assertIn('error', bad)
        self.assertNotIn('summary', bad)

    def test_v6_http_control_is_local_and_does_not_modify_previous_runs(self):
        server = LocalServer(('127.0.0.1', 0), Handler)
        server.trainer, server.reports = self.trainer, self.reports
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def call(action=None, origin=None):
            conn = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
            try:
                headers = {'Content-Type': 'application/json'}
                if origin:
                    headers['Origin'] = origin
                conn.request('POST' if action else 'GET', '/api/v6-training',
                             json.dumps(dict(action=action)) if action else None, headers)
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        with patch('dashboard.server.subprocess.Popen') as spawn:
            spawn.return_value.poll.return_value = None
            self.assertIsNone(call()[1]['running'])
            self.assertEqual(call('start', 'https://example.org')[0], 403)
            self.assertEqual(call('resume')[0], 400)
            spawn.assert_not_called()
            self.assertEqual(call('start')[0], 200)
            cmd = spawn.call_args.args[0]
            output = Path(cmd[cmd.index('--output') + 1])
            self.assertEqual(output.parent, self.root / V6_RUNS)
            self.assertEqual(cmd[cmd.index('--eval-games') + 1], '512')
            self.assertLess(int(cmd[cmd.index('--train-seed') + 1]) + 512, 5_400_000_000)
            self.assertEqual(call('start')[0], 409)
            self.assertFalse(call()[1]['can_stop'])
            output.mkdir()
            (output / 'manifest.json').write_text('{}')
            (output / 'progress.json').write_text('{"phase":"labels","done":80,"total":512}')
            current = call()[1]
            self.assertEqual(current['running'], output.name)
            self.assertEqual(current['runs'][0]['progress']['done'], 80)
            self.assertEqual(call('stop')[0], 200)
            self.assertTrue((output / 'stop').is_file())
            self.assertTrue(call()[1]['stop_requested'])
            spawn.return_value.poll.return_value = 0
            self.assertIsNone(call()[1]['running'])
            self.assertFalse((self.root / V6_HOLDOUT).exists())
            self.assertFalse((self.root / 'reports/search_training_v5').exists())
            spawn.assert_called_once()

    def test_server_restart_recognizes_a_live_v6_job(self):
        folder = self.root / V6_RUNS / '20261219-012345'
        folder.mkdir(parents=True)
        lock = folder / 'run.lock'
        lock.touch()
        with patch('dashboard.server.is_lock_held', side_effect=lambda path: path == lock):
            self.assertEqual(self.reports.v6_training()['running'], folder.name)
            with self.assertRaises(RuntimeError):
                self.trainer.control_v5('start')
            self.trainer.control_v6('stop')
            self.assertTrue((folder / 'stop').exists())
