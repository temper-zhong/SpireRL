"""Start, inspect or stop the four independent character training processes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
CHARACTER_NAMES = {'IRONCLAD': '铁甲战士', 'THE_SILENT': '静默猎手', 'DEFECT': '故障机器人', 'WATCHER': '观者'}


def worker_roots(root=ROOT):
    from supervisor import read_json
    manifest = read_json(Path(root) / 'fleet.json')
    if not manifest:
        return {'IRONCLAD': Path(root)}
    result = {}
    for character, relative in manifest['workers'].items():
        path = (Path(root) / relative).resolve()
        path.relative_to(Path(root).resolve())
        result[character] = path
    return result


def worker_directory(value):
    directory = Path(value).resolve()
    if directory not in worker_roots().values():
        raise argparse.ArgumentTypeError('Worker directory must be listed in fleet.json')
    return directory


def status(root=ROOT):
    from supervisor import read_json, supervisor_status
    result = []
    for character, directory in worker_roots(root).items():
        state = supervisor_status(directory)
        health = read_json(directory / 'artifacts/health.json')
        health_current = health.get('run_id') == state.get('run_id') and bool(state.get('run_id'))
        result.append({'character': character, 'name': CHARACTER_NAMES[character], 'directory': str(directory),
                       'supervisor_alive': state['alive'], 'phase': state.get('phase'),
                       'learning_phase': state.get('learning_phase'), 'updates': state.get('total_updates', 0),
                       'batch': state.get('batch_count'), 'last_error': state.get('last_error'),
                       'observed_character': health.get('character') if health_current else None,
                       'floor': health.get('floor') if health_current else None,
                       'hp': health.get('hp') if health_current else None,
                       'messages': health.get('messages_received', 0) if health_current else 0,
                       'health_age_seconds': round(time.time() - health.get('updated_at', 0)) if health_current else None,
                       'checkpoint': str(directory / 'checkpoints/policy.pt')})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['start', 'status', 'stop'])
    parser.add_argument('--backend', choices=['headless', 'live'])
    parser.add_argument('--batch-games', type=int, default=10)
    parser.add_argument('--encoder', choices=['structured-v1', 'structured-v2', 'legacy'], default='structured-v1')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    parser.add_argument('--num-envs', type=int, default=16)
    args = parser.parse_args()
    if args.batch_games < 1:
        parser.error('batch-games must be positive')
    from supervisor import read_json, request_stop, start_background
    roots = worker_roots()
    backend = args.backend or read_json(ROOT / 'fleet.json').get('training_backend', 'live')
    if backend == 'headless':
        import headless

        if args.operation == 'start':
            if not 2 <= args.num_envs <= 512:
                parser.error('--num-envs must be between 2 and 512')
            headless.simulator()
            for character, directory in roots.items():
                state = headless.start_background(directory, encoder=args.encoder, device=args.device,
                                                  num_envs=args.num_envs)
                print(json.dumps({'character': character, 'backend': backend, 'pid': state['pid'],
                                  'encoder': state.get('encoder', 'legacy'), 'device': state.get('device', 'cpu'),
                                  'num_envs': state.get('num_envs')}), flush=True)
        elif args.operation == 'stop':
            for directory in roots.values():
                headless.request_stop(directory)
        else:
            states = [{'character': character, **headless.status(directory)}
                      for character, directory in roots.items()]
            print(json.dumps(states, ensure_ascii=False, indent=2))
        return
    if args.operation == 'start':
        for character, directory in roots.items():
            state = start_background(args.batch_games, directory)
            print(json.dumps({'character': character, 'pid': state['pid'],
                              'already_running': state.get('already_running', False)}), flush=True)
    elif args.operation == 'stop':
        # Set every stop flag before terminating any game, so none can restart.
        for directory in roots.values():
            request_stop(directory)
        from spire import stop
        for directory in roots.values():
            stop(request_supervisor=False, root=directory)
    else:
        print(json.dumps(status(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
