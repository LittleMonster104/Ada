"""Verify the archived AdaCoalition results without model inference."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'study'
TESTS = (
    'test_study', 'test_validation', 'test_matched', 'test_hybrid', 'test_flex',
    'test_partners', 'test_bridge', 'test_main_panel', 'test_routing', 'test_depth',
    'test_chain', 'test_chain_search', 'test_set', 'test_set_search',
    'test_span', 'test_span_search',
)


def check_manifest():
    entries = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for entry in entries:
        expected, name = entry.split('  ', 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f'Invalid or missing release file: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Changed release file: {name}')
    print(f'Checked {len(entries)} release files.', flush=True)


def run(name, *args):
    print(f'Running {name}.py', flush=True)
    return subprocess.check_output([sys.executable, '-I', '-B', str(STUDY / (name + '.py')), *args])


def regenerate(out):
    tables = out / 'tables'
    for script in ('analyze', 'sender_stats', 'alignment', 'robustness', 'matched', 'routing_report'):
        run(script, tables)

    # The first output line reports response counts, not a LaTeX row.
    routes = run('compare_routes', 'report', STUDY / 'route_results.json')
    (tables / 'routes.tex').write_bytes(routes.split(b'\n', 1)[1])
    (tables / 'hybrid.tex').write_bytes(run('hybrid_eval', 'report', STUDY / 'hybrid_results.json'))
    for label, script in [('flex', 'flex_report'), ('partners', 'partner_report'),
                          ('bridge', 'bridge_report'), ('depth', 'depth_report'),
                          ('chain', 'chain_report'), ('sets', 'set_report')]:
        (tables / f'{label}.tex').write_bytes(run(script))
    (tables / 'trees.tex').write_bytes(run('span_report', 'tree'))
    (tables / 'verify.tex').write_bytes(run('span_report', 'verify'))
    main = run('main_report', '--full-table', tables / 'fullcompare.tex',
               '--paired-table', tables / 'paired.tex', '--replacement-table', tables / 'replacements.tex',
               '--scoring-table', tables / 'scoring.tex', '--coverage-figure', out / 'coverage.pdf')
    (tables / 'maincompare.tex').write_bytes(main)
    (out / 'first_sender.json').write_bytes(run('first_sender'))

    reference = STUDY / 'tables'
    expected = {f.name for f in reference.iterdir() if f.suffix in ('.tex', '.json')}
    actual = {f.name for f in tables.iterdir()}
    if expected != actual:
        raise SystemExit(f'Unexpected or missing table files: {sorted(expected ^ actual)}')
    for path in [*sorted(tables.iterdir()), out / 'first_sender.json']:
        relative = path.relative_to(out)
        if path.read_bytes() != (STUDY / relative).read_bytes():
            raise SystemExit(f'Output mismatch: {relative}. Check package versions and line endings.')
    print(f'Verified {len(expected)} table files and the Section 6.3 diagnostic byte-for-byte.')
    print('Figure 3 SHA-256:', hashlib.sha256((out / 'coverage.pdf').read_bytes()).hexdigest())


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
        out = Path(folder).resolve()
        regenerate(out)
        if args.output:
            shutil.copytree(out, args.output)
    print('Offline verification complete.')


if __name__ == '__main__':
    main()
