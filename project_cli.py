"""Friendly entry points for the PyCharm run configurations."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['results', 'verify', 'restoration-pilot',
                                         'restoration-full', 'compression-study', 'report'])
    args = parser.parse_args()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs' / 'matplotlib-cache'))
    if args.action == 'results':
        print((ROOT / 'RESULTS_SUMMARY.md').read_text())
        print('\nCode folders: jpeg_restoration_notebook / dnn_compression_notebook')
        print('Report:', ROOT / 'report' / 'Project_B_Report.pdf')
        print('Figures:', ROOT / 'runs' / 'restoration_full' / 'test_evaluation')
        print('Compression:', ROOT / 'runs' / 'compression_study')
    elif args.action == 'verify':
        run('verify.py')
    elif args.action in ('restoration-pilot', 'restoration-full'):
        destination = ROOT / 'runs' / 'user_runs' / (args.action + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        options = ['--out', destination, '--device', 'auto']
        if args.action == 'restoration-full':
            options += ['--full', '--epochs', '10']
        run('run_restoration.py', *options)
        print('New run saved to:', destination)
    elif args.action == 'compression-study':
        destination = ROOT / 'runs' / 'user_runs' / ('compression_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        run('run_compression.py', 'train', '--out', destination, '--device', 'auto')
        run('run_compression.py', 'evaluate', '--out', destination, '--device', 'auto')
        print('New study saved to:', destination)
    elif args.action == 'report':
        run('build_report.py')
        compiler = shutil.which('tectonic')
        bundled = Path('/Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic')
        if compiler is None and bundled.exists():
            compiler = str(bundled)
        if compiler is None:
            print('LaTeX source generated. Install Tectonic or compile the source with your LaTeX editor.')
            return
        environment = os.environ.copy()
        environment.setdefault('XDG_CACHE_HOME', str(ROOT / '.cache'))
        subprocess.run([compiler, '--outdir', str(ROOT / 'report'),
                        str(ROOT / 'report' / 'Project_B_Report.tex')],
                       cwd=ROOT / 'report', env=environment, check=True)
        print('Updated PDF:', ROOT / 'report' / 'Project_B_Report.pdf')


if __name__ == '__main__':
    main()
