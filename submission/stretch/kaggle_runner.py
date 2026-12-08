"""Run the prescribed GPU stages through KRun without changing lab infrastructure."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def command(*args):
    print('Running:', *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('dev', 'heldout'), default='dev')
    parser.add_argument('--repo')
    parser.add_argument('--commit')
    args = parser.parse_args()
    output_root = Path('outputs').resolve()
    if args.stage == 'heldout':
        if not args.repo or not args.commit:
            parser.error('heldout requires the repository and locked commit')
        checkout = Path('/kaggle/working/locked_lab')
        subprocess.run(['git', 'clone', args.repo, str(checkout)], check=True)
        subprocess.run(['git', '-C', str(checkout), 'checkout', args.commit], check=True)
        os.chdir(checkout)
    os.environ['WANDB_DISABLED'] = 'true'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y',
                    'flash-linear-attention', 'fla-core'], check=False)
    command('-m', 'gpu.preflight', '--precision', 'fp16')
    common = ['--precision', 'fp16', '--run-dir', 'results/own', '--adapter-dir', 'adapters']
    try:
        if args.stage == 'dev':
            command('-m', 'gpu.run', '--action', 'smoke', '--variant', 'dapo', *common)
            for variant in ('grpo', 'dapo'):
                command('-m', 'gpu.run', '--action', 'train', '--variant', variant, *common)
        command('-m', 'gpu.run', '--action', 'generate', '--split', args.stage, *common)
    finally:
        for directory in ('results/own', 'adapters'):
            if Path(directory).exists():
                shutil.copytree(directory, output_root / directory, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns('trainer', 'smoke'))


if __name__ == '__main__':
    main()
