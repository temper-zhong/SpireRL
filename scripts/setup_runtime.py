"""Set up a project-local Python environment and an isolated copy of STS1.

Original Steam game files, saves, preferences and global ModTheSpire config are
read only. Runtime game assets are local-only and are not shareable project code.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

if __package__:
    from .doctor import game_paths
else:
    from doctor import game_paths

ROOT = Path(__file__).resolve().parents[1]
COMM_URL = 'https://github.com/ForgottenArbiter/CommunicationMod/releases/download/v1.2.1/CommunicationMod.jar'
COMM_SHA = '12b99249eccfd5245ddb0b6b7575e1a1dfba0ce0ed6fad5bd5bbd4a303897ef5'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def run(command):
    print('+', ' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, cwd=ROOT)


def prepare_upstream(root, upstream):
    dependency = root / 'external' / 'AscensionAI'
    if not dependency.exists():
        dependency.parent.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone', '--no-checkout', upstream['repository'] + '.git', dependency])
        subprocess.run(['git', 'checkout', '--detach', upstream['commit']], cwd=dependency, check=True)
    if (dependency / '.git').exists():
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=dependency, text=True).strip()
        if revision != upstream['commit']:
            raise RuntimeError(f'Expected AscensionAI {upstream["commit"]} in {dependency}')
    patch = ROOT / 'scripts' / 'ascensionai.patch'
    env = {**os.environ, 'GIT_CEILING_DIRECTORIES': str(dependency.parent.resolve())}
    check = subprocess.run(['git', 'apply', '--reverse', '--check', patch], cwd=dependency,
                           env=env, stderr=subprocess.PIPE)
    if check.returncode:
        subprocess.run(['git', 'apply', '--check', patch], cwd=dependency, env=env, check=True)
        subprocess.run(['git', 'apply', patch], cwd=dependency, env=env, check=True)
    print(f'AscensionAI ready in {dependency}')


def setup(install=True, character='IRONCLAD', upstream_only=False):
    config = json.loads((ROOT / 'project.json').read_text(encoding='utf-8'))
    workers = json.loads((ROOT / 'fleet.json').read_text(encoding='utf-8'))['workers']
    root = (ROOT / workers[character]).resolve()
    root.relative_to(ROOT)
    prepare_upstream(root, config['upstream'])
    if upstream_only:
        return
    experiment = json.loads((root / 'project.json').read_text(encoding='utf-8'))['initial_experiment']
    source, workshop = game_paths(config)
    if not (source / 'desktop-1.0.jar').is_file() or not workshop.is_dir():
        raise FileNotFoundError('Check game_directory and workshop_directory in project.local.json. '
                                'See docs/training_guide_zh.md')
    game = root / 'runtime' / 'game'
    game.mkdir(parents=True, exist_ok=True)
    for name in ['desktop-1.0.jar']:
        target = game / name
        if not target.exists():
            shutil.copy2(source / name, target)
    if not (game / 'jre').exists():
        shutil.copytree(source / 'jre', game / 'jre')
    if not (game / 'preferences').exists():
        shutil.copytree(source / 'preferences', game / 'preferences',
                        ignore=shutil.ignore_patterns('steam_autocloud.vdf', '*.backUp'))
    preferences = game / 'preferences' / 'STSGameplaySettings'
    values = json.loads(preferences.read_text(encoding='utf-8'))
    values.update({'Fast Mode': 'true', 'LANGUAGE': 'ENG', 'Controller Enabled': 'false',
                   'Upload Data': 'false', 'Hand Confirmation': 'false', 'Screen Shake': 'false',
                   'Ascension Mode Default': 'false'})
    preferences.write_text(json.dumps(values, indent=2), encoding='utf-8')
    (game / 'info.displayconfig').write_text('1280\n720\n60\nfalse\nfalse\ntrue\n', encoding='utf-8')
    (game / 'steam_appid.txt').write_text('646570\n', encoding='ascii')
    (game / 'preferences' / 'STSSound').write_text(json.dumps({
        'Ambience On': 'false', 'Mute in Bg': 'true', 'Master Volume': '0.0'}), encoding='utf-8')

    mods = game / 'mods'
    mods.mkdir(exist_ok=True)
    shutil.copy2(workshop / '1605060445' / 'ModTheSpire.jar', game / 'ModTheSpire.jar')
    shutil.copy2(workshop / '1605833019' / 'BaseMod.jar', mods / 'BaseMod.jar')
    communication = mods / 'CommunicationMod.jar'
    if character != 'IRONCLAD':
        bridge = ROOT / 'mods/CommunicationMod-multicharacter.jar'
        if not bridge.is_file():
            raise FileNotFoundError('Build the multi-character bridge first. See mods/README.md')
        shutil.copy2(bridge, communication)
    elif not communication.exists():
        print('Downloading the pinned CommunicationMod v1.2.1 release...', flush=True)
        with urllib.request.urlopen(COMM_URL, timeout=90) as response, communication.open('wb') as handle:
            shutil.copyfileobj(response, handle)
    communication_sha = digest(communication)
    if character == 'IRONCLAD' and communication_sha != COMM_SHA:
        raise RuntimeError('CommunicationMod release SHA256 mismatch; launch refused')
    for directory in ['artifacts', 'checkpoints', 'data', 'logs', 'seeds', 'runtime/profile/AppData/Local',
                      'runtime/profile/AppData/Roaming']:
        (root / directory).mkdir(parents=True, exist_ok=True)
    panel = root / 'seeds' / 'eval_100.txt'
    if not panel.exists():
        panel.write_text('\n'.join(str(experiment['evaluation_seed_start'] + index)
                                   for index in range(experiment['evaluation_games'])) + '\n', encoding='utf-8')

    python = ROOT / '.venv' / 'Scripts' / 'python.exe'
    if install:
        if not python.exists():
            print('Creating an isolated Python environment...', flush=True)
            venv.EnvBuilder(with_pip=True, system_site_packages=True).create(ROOT / '.venv')
        # Small live-game network; start with CPU PyTorch, no multi-GB CUDA install.
        run([python, '-m', 'pip', 'install', 'torch==2.15.0+cpu', '--index-url',
             'https://download.pytorch.org/whl/cpu', '--disable-pip-version-check'])
        run([python, '-m', 'pip', 'install', 'gymnasium==1.3.0', 'psutil>=5.9',
             '--disable-pip-version-check'])
        run([python, '-m', 'pip', 'install', '-e',
             root / 'external' / 'AscensionAI' / 'external' / 'spirecomm',
             '--disable-pip-version-check'])
        run([python, ROOT / 'scripts' / 'doctor.py', '--worker-root', root, '--probe-torch', '--output',
             root / 'artifacts' / 'environment_report.json'])
    manifest = {'runtime_game': str(game), 'original_game': str(source),
                'original_saves_copied': False, 'original_game_modified': False,
                'communication_mod_sha256': communication_sha, 'python': str(python),
                'training_device': 'cpu', 'cuda_runtime_installed': False}
    (root / 'artifacts' / 'runtime_manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-install', action='store_true')
    parser.add_argument('--upstream-only', action='store_true', help='Prepare AscensionAI without the game or pip')
    parser.add_argument('--character', choices=['IRONCLAD', 'THE_SILENT', 'DEFECT', 'WATCHER'], default='IRONCLAD')
    args = parser.parse_args()
    setup(install=not args.skip_install, character=args.character, upstream_only=args.upstream_only)
