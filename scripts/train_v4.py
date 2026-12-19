"""Run only the two structured-v4 lanes. V2/V3 artifacts are never inputs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from headless import TACTICAL
from scripts.continue_v3 import ROLES, worker
from scripts.v4_rotation import GPU_LOCK, supervise
from supervisor import ProjectLock, atomic_json, read_json

REPORT = ROOT / 'reports/search_training_v4'


def configuration(target=50_000, device='cuda', epochs=3, eval_games=64):
    if not (1 <= target < 2**26 and 1 <= eval_games <= 256 and 1 <= epochs <= 4):
        raise ValueError('Invalid game, evaluation or optimizer budget')
    return dict(encoder=TACTICAL, revision=1, initialization='random', roles=list(ROLES),
                target=target, device=device, accelerated=device == 'cuda',
                training_seeds={'WATCHER': 640_000_000, 'DEFECT': 640_000_000 + 2**32},
                initialization_seeds={'WATCHER': 405, 'DEFECT': 404},
                evaluation_seeds={k: list(range(start, start+eval_games))
                                  for k, start in [('WATCHER', 23_000_000), ('DEFECT', 22_000_000)]},
                first_eval=64, eval_interval=1000, window_games=250,
                num_envs=16, horizon=128, batch_size=128, epochs=epochs, graph_tokens=144,
                search=dict(teacher_interval=3, teacher_batch_size=4, teacher_opportunities=4,
                            candidates=3, lookahead_steps=8, value_weight=.35, distill_lr=.00005,
                            anchor_weight=1.5))


def main(*, build=configuration, report=REPORT, v5=False):
    parser = argparse.ArgumentParser(description='Train independent STS1 V5 policies' if v5 else __doc__)
    parser.add_argument('--output', type=Path, default=report)
    parser.add_argument('--target', type=int, default=50_000)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--eval-games', type=int, default=64)
    if not v5:
        parser.add_argument('--sts1-fixes', action='store_true',
                            help='Use corrected STS1 features and reward-screen labels in a separate experiment')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--worker', choices=ROLES)
    parser.add_argument('--run-id')
    args = parser.parse_args()
    directory = args.output.resolve()
    manifest = directory / 'manifest.json'
    if directory in (REPORT, ROOT / 'reports/search_training_v5') and directory != report:
        raise ValueError('Cannot mix V4 and V5 training directories')
    if args.worker:
        config = json.loads(manifest.read_bytes())
        if config.get('encoder') != build()['encoder']:
            raise ValueError('Wrong experiment version')
        folder = directory / args.worker
        with ProjectLock(GPU_LOCK), ProjectLock(folder / 'worker.lock'):
            rotation = read_json(directory / 'rotation.json')
            if (not args.run_id or rotation.get('run_id') != args.run_id
                    or rotation.get('role') != args.worker):
                raise ValueError('Workers require an active single-role turn')
            if (directory / 'stop').exists() or (folder / 'stop').exists():
                return
            try:
                worker(folder, args.worker, config, v4=not v5, v5=v5, turn_end=rotation['turn_end'],
                       run_id=args.run_id, verify_at=rotation.get('verify_at'))
            except BaseException as exc:
                path = folder / 'progress.json'
                atomic_json(path, {**read_json(path), 'phase': 'failed', 'error': str(exc)})
                raise
        return

    config = build(args.target, args.device, args.epochs, args.eval_games)
    if not v5 and args.sts1_fixes:
        config.update(revision=2, sts1_fixes=True)
    if directory == report and config != build():
        raise ValueError('Use a separate --output directory for experiments')
    if manifest.exists() and read_json(manifest) != config:
        raise ValueError('Different experiment in the requested directory')
    with ProjectLock(ROOT / 'artifacts/rotation.lock'), ProjectLock(directory / 'coordinator.lock'):
        if not manifest.exists():
            if any((directory / r / 'commit.json').exists() for r in ROLES):
                raise RuntimeError('Missing manifest for existing checkpoints')
            atomic_json(manifest, config)
        if read_json(manifest) != config:
            raise ValueError('Existing experiment parameters differ')
        if (directory / 'stop').exists():
            raise RuntimeError('Training paused. Resume using the dashboard.')
        supervise(directory, config)


if __name__ == '__main__':
    main()
