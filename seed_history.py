"""Keep a lossless training-seed history and export it as JSON Lines."""

import argparse
import gzip
import json
from pathlib import Path

from supervisor import ProjectLock


CHUNK_SIZE = 10_000


def _chunk_paths(directory):
    names = {path.name.removesuffix('.gz') for pattern in ('seeds-*.jsonl', 'seeds-*.jsonl.gz')
             for path in directory.glob(pattern)}
    return [directory / name for name in sorted(names)]


def _compressed_path(path):
    return path.with_suffix('.jsonl.gz')


def count_closed_records(directory):
    """Count complete records in an inactive journal, including a partially written last chunk."""
    return sum(CHUNK_SIZE if _compressed_path(path).exists() else path.read_bytes().count(b'\n')
               for path in _chunk_paths(directory))


class SeedHistory:
    def __init__(self, directory, run_id):
        self.directory = directory
        self.run_id = run_id
        self.lock = ProjectLock(directory / 'writer.lock')

    def __enter__(self):
        self.lock.__enter__()
        try:
            self._resume()
        except BaseException:
            self.lock.__exit__()
            raise
        return self

    def __exit__(self, *args):
        self.lock.__exit__(*args)

    @property
    def _path(self):
        return self.directory / f'seeds-{self.index:08d}.jsonl'

    @property
    def total_records(self):
        return (self.index - 1) * CHUNK_SIZE + self.count

    def _resume(self):
        paths = _chunk_paths(self.directory)
        self.index = int(paths[-1].stem.split('-')[-1]) if paths else 1
        self.count = 0
        if _compressed_path(self._path).exists():
            # Both files may survive an interruption after publishing gzip.
            self._path.unlink(missing_ok=True)
            self.index += 1
        elif self._path.exists():
            with self._path.open('r+b') as pending:
                data = pending.read()
                complete = data.rfind(b'\n') + 1
                if complete < len(data):
                    pending.truncate(complete)
                self.count = data.count(b'\n')
            if self.count == CHUNK_SIZE:
                self._seal()

    def _seal(self):
        archive = _compressed_path(self._path)
        temporary = archive.with_suffix('.tmp')
        temporary.write_bytes(gzip.compress(self._path.read_bytes(), compresslevel=6, mtime=0))
        temporary.replace(archive)
        self._path.unlink()
        self.index += 1
        self.count = 0

    def append(self, seeds):
        self.append_records([{'seed': seed} for seed in seeds])

    def append_records(self, records):
        offset = 0
        while offset < len(records):
            batch = records[offset:offset + CHUNK_SIZE - self.count]
            lines = [json.dumps({'run_id': self.run_id, **record}, separators=(',', ':')) + '\n'
                     for record in batch]
            with self._path.open('ab') as pending:
                pending.write(''.join(lines).encode('utf-8'))
            self.count += len(batch)
            offset += len(batch)
            if self.count == CHUNK_SIZE:
                self._seal()


def read_records(directory):
    for path in _chunk_paths(directory):
        archive = _compressed_path(path)
        try:
            data = gzip.decompress(archive.read_bytes())
        except FileNotFoundError:
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                # A writer may have just compressed this chunk.
                data = gzip.decompress(archive.read_bytes())
        for line in data.split(b'\n')[:-1]:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='directory containing one seed history')
    parser.add_argument('--run-id', help='export only this training run')
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error('seed history directory does not exist')
    for record in read_records(args.directory):
        if args.run_id is None or record['run_id'] == args.run_id:
            print(json.dumps(record, ensure_ascii=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
