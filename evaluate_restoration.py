"""Evaluate an existing validation-selected restoration checkpoint without retraining."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs' / 'matplotlib-cache'))
sys.path.insert(0, str(ROOT / 'jpeg_restoration_notebook'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from evaluate import load_checkpoint, evaluate_all
from visualize import show_comparison


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=ROOT / 'data_1um_bicubic')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    model, cfg = load_checkpoint(args.checkpoint, device)
    cfg['test_dir'] = str((args.data_root / args.split).resolve())
    qualities = [10, 15, 20, 25, 30]
    results = evaluate_all({'CNN + L1': model}, cfg, qualities, device=device)
    results['Split'] = args.split
    results.to_csv(args.out / 'quality_metrics.csv', index=False)
    (args.out / 'protocol.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),
        split=args.split, config=cfg, device=str(device), torch_version=torch.__version__), indent=2))
    baseline = results[results.Method=='JPEG'][['Q', 'PSNR', 'SSIM']]
    gains = results[results.Method!='JPEG'].merge(baseline, on='Q', suffixes=('', '_JPEG'))
    gains['PSNR_gain_dB'] = gains.PSNR - gains.PSNR_JPEG
    gains['SSIM_gain'] = gains.SSIM - gains.SSIM_JPEG
    gains.to_csv(args.out / 'gains_over_jpeg.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in results.Method.unique():
        rows = results[results.Method==method]
        for ax, metric in zip(axes, ['PSNR', 'SSIM']):
            ax.plot(rows.Q, rows[metric], marker='o', label=method)
            ax.set(xlabel='JPEG quality factor', ylabel=metric)
            ax.grid(alpha=.2)
            ax.legend()
    fig.suptitle(f'Restoration: {args.split}, {results.Images.iloc[0]} source-disjoint patches')
    fig.tight_layout()
    fig.savefig(args.out/'quality_curves.png', dpi=160)
    plt.close(fig)
    for index in (0, 1, 2):
        for q in (10, 25):
            show_comparison({'CNN + L1': model}, cfg, index, q, args.out/'examples', device=device)
    print(results.to_string(index=False))
    print(gains[['Q', 'PSNR_gain_dB', 'SSIM_gain']].to_string(index=False))


if __name__ == '__main__':
    main()
