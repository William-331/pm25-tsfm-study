"""Run all existing test styles without changing the frozen experiment code."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CHILD = r'''
import inspect, runpy, sys, types, unittest
from pathlib import Path
path = Path(sys.argv[1]).resolve()
sys.path.append(str(path.parent))
ns = runpy.run_path(str(path), run_name='submission_check')
module = types.ModuleType('submission_check')
module.__dict__.update(ns)
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
for name, fn in sorted(ns.items()):
    if name.startswith('test_') and inspect.isfunction(fn):
        if name == 'test_local_synthetic_inference' and '--local-inference' not in sys.argv:
            print('SKIP: optional real-weight inference (use --local-inference)')
            continue
        suite.addTest(unittest.FunctionTestCase(fn, description=name))
if suite.countTestCases() == 0 and callable(ns.get('main')):
    suite.addTest(unittest.FunctionTestCase(ns['main'], description=path.name))
if suite.countTestCases() == 0:
    raise RuntimeError('No tests found: ' + str(path))
result = unittest.TextTestRunner(verbosity=1).run(suite)
raise SystemExit(not result.wasSuccessful())
'''

def main():
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING='utf-8')
    paths = sorted((ROOT/'src').rglob('test_*.py')) + sorted((ROOT/'experiments').rglob('test_*.py'))
    failures = []
    for path in paths:
        print('\nCHECK ' + str(path.relative_to(ROOT)), flush=True)
        extra = ['--local-inference'] if '--local-inference' in sys.argv else []
        result = subprocess.run([sys.executable, '-c', CHILD, str(path), *extra], cwd=ROOT, env=env)
        if result.returncode:
            failures.append(str(path.relative_to(ROOT)))
    print(f'\n{len(paths)} test files; {len(failures)} failed.', flush=True)
    if failures:
        print('\n'.join(failures))
    return bool(failures)

if __name__ == '__main__':
    raise SystemExit(main())
