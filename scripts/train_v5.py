"""From-scratch STS1 V5 training. One GPU worker, independent checkpoints."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from headless import STS1_V5
from scripts.train_v4 import configuration as base_configuration, main

REPORT = ROOT / 'reports/search_training_v5'


def configuration(target=50_000, device='cuda', epochs=3, eval_games=64):
    config = base_configuration(target, device, epochs, eval_games)
    config.update(encoder=STS1_V5, sts1_fixes=True, ascension=0, final_act=False,
                  training_seeds={'WATCHER': 840_000_000, 'DEFECT': 940_000_000},
                  initialization_seeds={'WATCHER': 505, 'DEFECT': 504},
                  practice=dict(capacity=48, roots=4, interval=1))
    return config


if __name__ == '__main__':
    main(build=configuration, report=REPORT, v5=True)
