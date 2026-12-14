import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np

from headless import SeedRecordingEnv
from seed_history import CHUNK_SIZE, SeedHistory, count_closed_records, read_records


class SeedHistoryTests(unittest.TestCase):
    def test_chunks_retain_exact_order_across_runs_and_recover_a_partial_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with SeedHistory(path, 'first') as history:
                history.append(range(CHUNK_SIZE - 1))
            pending = path / 'seeds-00000001.jsonl'
            with pending.open('ab') as stream:
                stream.write(b'{"run_id":"interrupted"')
            self.assertEqual(count_closed_records(path), CHUNK_SIZE - 1)
            with SeedHistory(path, 'second') as history:
                history.append([2**64 - 1, '00ABC', '00ABC'])
                self.assertEqual(history.total_records, CHUNK_SIZE + 2)

            archive = path / 'seeds-00000001.jsonl.gz'
            self.assertEqual(gzip.decompress(archive.read_bytes()).count(b'\n'), CHUNK_SIZE)
            self.assertFalse(pending.exists())
            rows = list(read_records(path))
            self.assertEqual(count_closed_records(path), len(rows))
            self.assertEqual(rows[:-3], [{'run_id': 'first', 'seed': seed} for seed in range(CHUNK_SIZE - 1)])
            self.assertEqual(rows[-3:], [{'run_id': 'second', 'seed': seed} for seed in (2**64 - 1, '00ABC', '00ABC')])

    def test_reopens_if_interrupted_after_publishing_a_chunk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with SeedHistory(path, 'first') as history:
                history.append(range(CHUNK_SIZE))
            pending = path / 'seeds-00000001.jsonl'
            pending.write_bytes(gzip.decompress((path / 'seeds-00000001.jsonl.gz').read_bytes()))
            self.assertEqual(len(list(read_records(path))), CHUNK_SIZE)

            with SeedHistory(path, 'second') as history:
                history.append([5])
            self.assertFalse(pending.exists())
            self.assertEqual(len(list(read_records(path))), CHUNK_SIZE + 1)
            self.assertTrue((path / 'seeds-00000002.jsonl').exists())

    def test_simulator_records_each_slots_first_decision_and_excludes_unused_resets(self):
        class Simulator:
            def __init__(self):
                self.seed = np.array([40, 41], dtype=np.uint64)
                self.steps = iter([(1, 0), (0, 0), (0, 1)])

            def step(self, actions):
                terminated, truncated = next(self.steps)
                self.terminated = np.array([terminated, 0], dtype=np.uint8)
                self.truncated = np.array([0, truncated], dtype=np.uint8)
                self.seed += 2 * (self.terminated | self.truncated)
                return 0

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with SeedHistory(path, 'simulation') as history:
                env = SeedRecordingEnv(Simulator(), history)
                for _ in range(3):
                    env.step([1, 1])
            self.assertEqual([row['seed'] for row in read_records(path)], [40, 41, 42])
