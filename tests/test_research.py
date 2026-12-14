import json
import unittest
from xml.etree import ElementTree

from scripts.analyze_batching import DATA, compare
from scripts.plot_results import FOLDER, render


class ResearchTests(unittest.TestCase):
    def test_figures_match_public_data(self):
        for filename, svg in render().items():
            with self.subTest(filename=filename):
                ElementTree.fromstring(svg)
                self.assertEqual((FOLDER / filename).read_text(encoding='utf-8'), svg)

    def test_checkpoint_panels(self):
        data = json.loads((FOLDER / 'checkpoints.json').read_bytes())
        games = 0
        for arm, rows in data['series'].items():
            role, reward = arm.rsplit('_', 1)
            self.assertIn(reward, data['arms'])
            count = data['panels'][role][1]
            games += count
            self.assertEqual(len(rows), 19)
            previous = 0
            for row in rows:
                result = dict(zip(data['columns'], row, strict=True))
                self.assertGreater(result['train_attempts'], previous)
                previous = result['train_attempts']
                self.assertTrue(0 <= result['eval_wins'] <= result['eval_act3'] <= result['eval_act2'] <= count)
                self.assertTrue(0 <= result['eval_truncations'] <= count - result['eval_wins'])
            self.assertEqual(previous, 1_000_000)
        self.assertEqual(games, 42_000)

    def test_paired_results_match_research_notes(self):
        result = compare(json.loads(DATA.read_bytes()))
        self.assertEqual(result['rollout_time_reduction_pct'], 21.3)
        self.assertEqual([result[key] for key in ('higher', 'tied', 'lower')], [85, 94, 77])
        self.assertEqual(round(result['floor_delta'], 2), 0.36)
        self.assertEqual([round(value, 2) for value in result['floor_delta_interval_95']], [-0.57, 1.29])
