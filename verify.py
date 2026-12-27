"""Offline replay of the AdaCoalition numerical release (Python 3.11+)."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'study'
TESTS = ('test_study', 'test_validation', 'test_matched')
ANALYSES = ('analyze', 'sender_stats', 'alignment', 'robustness', 'matched')


def check_manifest():
    entries = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for entry in entries:
        expected, name = entry.split('  ', 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Missing or changed reference file: {name}')
    print(f'Checked {len(entries)} study files.', flush=True)


def run(name, *args):
    print(f'Running {name}.py', flush=True)
    subprocess.run([sys.executable, '-I', '-B', str(STUDY / (name + '.py')), *args],
                   cwd=STUDY, check=True, stdout=subprocess.DEVNULL if args else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='copy verified results to a new directory')
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error('choose a new output path; existing files are not overwritten')
    check_manifest()
    for name in TESTS:
        run(name)
    with tempfile.TemporaryDirectory() as folder:
        generated = Path(folder).resolve() / 'tables'
        for name in ANALYSES:
            run(name, str(generated))
        expected = STUDY / 'tables'
        files = {f.name for f in expected.iterdir() if f.suffix in ('.tex', '.json')}
        actual = {f.name for f in generated.iterdir()}
        if files != actual:
            raise SystemExit(f'Unexpected or missing output names: {sorted(files ^ actual)}')
        mismatches = [n for n in sorted(files)
                      if (generated / n).read_bytes() != (expected / n).read_bytes()]
        if mismatches:
            raise SystemExit(f'Output mismatch: {mismatches}. Check NumPy and platform versions.')
        print(f'Verified {len(files)} outputs byte-for-byte. No model calls were made.')
        if args.output:
            shutil.copytree(generated, args.output)
            print(f'Saved verified outputs in {args.output}')


if __name__ == '__main__':
    main()
