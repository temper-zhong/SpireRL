"""Read-only machine/game preflight for SpireRL.

Does not launch the game, change Steam files, subscribe to mods, or train a model.
Usage: python scripts/doctor.py --hash-game --output artifacts/environment_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_GAME_HASH = 'cfad868ac8d65a88e71a0bf096fb09f78811e553effe0787c5309a655e081673'


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=20,
                                creationflags=(subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0))
        return {'returncode': result.returncode,
                'output': (result.stdout + result.stderr).strip()[:2000]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'returncode': None, 'error': str(error)}


def inspect_mods(workshop):
    found = []
    if not workshop.is_dir():
        return found
    for jar in sorted(workshop.glob('*/*.jar')):
        entry = {'file': str(jar), 'filename': jar.name}
        try:
            with zipfile.ZipFile(jar) as archive:
                if 'ModTheSpire.json' in archive.namelist():
                    metadata = json.loads(archive.read('ModTheSpire.json').decode('utf-8-sig'))
                    entry.update({key: metadata.get(key) for key in ('modid', 'name', 'version')})
        except (OSError, zipfile.BadZipFile, UnicodeError, json.JSONDecodeError) as error:
            entry['metadata_error'] = str(error)
        found.append(entry)
    return found


def game_paths(config):
    local = ROOT / 'project.local.json'
    settings = json.loads(local.read_bytes()) if local.is_file() else config
    steamapps = Path(os.environ.get('ProgramFiles(x86)', 'C:/Program Files (x86)')) / 'Steam/steamapps'
    game = Path(settings.get('game_directory', steamapps / 'common/SlayTheSpire'))
    workshop = Path(settings.get('workshop_directory', steamapps / 'workshop/content' / str(config['steam_app_id'])))
    return game, workshop


def inspect_project(hash_game=False, probe_torch=False, worker_root=ROOT):
    config = json.loads((ROOT / 'project.json').read_text(encoding='utf-8'))
    game, workshop = game_paths(config)
    jar = game / 'desktop-1.0.jar'
    mods = inspect_mods(workshop)
    mod_names = ' '.join(str(m.get(key, '')) for m in mods for key in ('filename', 'modid', 'name')).lower()
    requirements = {
        'game_jar': jar.is_file(),
        'bundled_java': (game / 'jre/bin/java.exe').is_file(),
        'mod_the_spire': any(m['filename'].lower() == 'modthespire.jar' for m in mods),
        'base_mod': 'basemod' in mod_names,
        'communication_mod': ('communicationmod' in mod_names or 'communication mod' in mod_names
                              or (worker_root / 'runtime/game/mods/CommunicationMod.jar').is_file()),
    }
    python_packages = {name: importlib.util.find_spec(name) is not None
                       for name in ('numpy', 'torch', 'gymnasium', 'matplotlib', 'psutil')}
    gpu = command_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'])
    report = {
        'game': config['game'], 'game_directory': str(game),
        'backend': config['backend'], 'platform': platform.platform(),
        'python': {'executable': sys.executable, 'version': platform.python_version(), 'packages': python_packages},
        'gpu': gpu, 'requirements': requirements, 'installed_mods': mods,
        'compiler_tools': {name: shutil.which(name) for name in ('cmake', 'cl', 'g++', 'ninja')},
        'training_started': (worker_root / 'artifacts/training_seed_cursor.json').is_file(),
        'checkpoint_exists': (worker_root / 'checkpoints/policy.pt').is_file(),
        'notes': [
            'This is an installation report, not evidence of model training or game-playing performance.',
            'Additional gameplay mods must not be enabled in the standard-rule training experiment.',
            'A full simulator needs separate validation against the installed game before transferring performance claims.'
        ],
    }
    if hash_game and jar.is_file():
        digest = sha256(jar)
        report['game_jar_sha256'] = digest
        report['matches_lightspeed_toolkit_v234_target'] = digest == EXPECTED_GAME_HASH
    if probe_torch and python_packages['torch']:
        import torch
        report['pytorch'] = {'version': torch.__version__, 'cuda_available': torch.cuda.is_available(),
                             'cuda_runtime': torch.version.cuda,
                             'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hash-game', action='store_true')
    parser.add_argument('--probe-torch', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker-root', type=Path, default=ROOT)
    args = parser.parse_args()
    report = inspect_project(args.hash_game, args.probe_torch, args.worker_root)
    if args.output:
        destination = args.output if args.output.is_absolute() else ROOT / args.output
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'installed_mods'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
