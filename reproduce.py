"""Run the paper's archived result checks through one command-line interface."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    'tests': [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'],
    'metrics': [sys.executable, '-m', 'experiments.metrics'],
    'primary': [sys.executable, '-m', 'experiments.primary'],
    'comparisons': [sys.executable, '-m', 'experiments.comparisons'],
    'volve-ewma': [sys.executable, '-m', 'experiments.volve_ewma'],
    'feedback': [sys.executable, '-m', 'experiments.comparisons', '--feedback'],
    'diagnostics': [sys.executable, '-m', 'experiments.diagnostics'],
    'robustness': [sys.executable, '-m', 'experiments.robustness'],
    'gating': [sys.executable, '-m', 'experiments.robustness', '--gating'],
    'benchmark': [sys.executable, '-m', 'experiments.benchmark'],
}
ALL = tuple(TASKS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='Run tests and every archived analysis')
    parser.add_argument('--task', action='append', choices=TASKS,
                        help='Run one analysis; repeat to select multiple tasks')
    parser.add_argument('--measure-runtime', action='store_true',
                        help='Also measure correction runtime on this machine')
    args = parser.parse_args()
    if not args.all and not args.task and not args.measure_runtime:
        parser.print_help()
        return
    if args.all and args.task:
        parser.error('Use --all or --task, not both')
    selected = list(ALL if args.all else args.task or [])
    if args.measure_runtime and 'benchmark' not in selected:
        selected.append('benchmark')
    for task in selected:
        command = TASKS[task]
        if task == 'benchmark' and args.measure_runtime:
            command = [*command, '--measure']
        print(f"\n$ {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
