"""Run a validation pilot, or an explicitly requested full restoration experiment."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs' / 'matplotlib-cache'))
sys.path.insert(0, str(ROOT / 'jpeg_restoration_notebook'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from train import train_experiment
from evaluate import evaluate_all, load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, default=ROOT / 'data_1um_bicubic')
    p.add_argument('--out', type=Path, default=ROOT / 'runs' / 'restoration_pilot')
    p.add_argument('--full', action='store_true')
    p.add_argument('--evaluate-split', choices=['val', 'test'], default='val')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose a new output folder to preserve completed runs')
    args.out.mkdir(parents=True)
    cfg = dict(epochs=args.epochs, batch_size=16, patch_size=128 if args.full else 64,
               eval_patch_size=128 if args.full else 64, channels=32, depth=5,
               qualities=[10, 20, 30], lr=2e-4, num_workers=0, seed=42)
    used = {}
    for offset, split in enumerate(['train', 'val', 'test']):
        paths = sorted((args.data_root / split).glob('*.png'))
        if not paths:
            raise FileNotFoundError(f'Missing PNG images in {args.data_root / split}')
        random.Random(cfg['seed'] + offset).shuffle(paths)
        if not args.full:
            paths = paths[:512 if split == 'train' else 128]
            destination = args.out / 'inputs' / split
            destination.mkdir(parents=True)
            for source in paths:
                try:
                    os.link(source, destination / source.name)
                except OSError:
                    shutil.copy2(source, destination / source.name)
        else:
            destination = args.data_root / split
        cfg[split + '_dir'] = str(destination.resolve())
        used[split] = [str(x.relative_to(args.data_root)) for x in paths]
    name = args.device
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(name)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    history = train_experiment(cfg, args.out / 'model', device=device)
    model, _ = load_checkpoint(args.out / 'model' / 'best.pt', device=device)
    evaluation_cfg = dict(cfg, test_dir=cfg[args.evaluate_split + '_dir'])
    results = evaluate_all({'CNN + L1': model}, evaluation_cfg, [10, 15, 20, 25, 30], device=device)
    results['Split'] = args.evaluate_split
    results['Pilot'] = not args.full
    results.to_csv(args.out / 'quality_metrics.csv', index=False)
    protocol = dict(config=cfg, used_paths=used, evaluation_split=args.evaluate_split,
                    pilot=not args.full, device=str(device), torch_version=torch.__version__,
                    note='Pilot validation results are not final test results.')
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label in results.Method.unique():
        rows = results[results.Method == label]
        for ax, metric in zip(axes, ['PSNR', 'SSIM']):
            ax.plot(rows.Q, rows[metric], marker='o', label=label)
            ax.set(xlabel='JPEG quality factor', ylabel=metric)
            ax.grid(alpha=.2)
            ax.legend()
    fig.suptitle(('Pilot ' if not args.full else '') + args.evaluate_split + ' evaluation')
    fig.tight_layout()
    fig.savefig(args.out / 'quality_curves.png', dpi=150)
    plt.close(fig)
    history.to_csv(args.out / 'training_history.csv', index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
