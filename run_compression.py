"""Controlled teaching-codec baseline and two ablation families.

Run train first; inspect validation, then run evaluate for the prespecified grid.
This is the supplied RDVQ-inspired teaching model, not the full published RDVQ.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs' / 'matplotlib-cache'))
sys.path.insert(0, str(ROOT / 'dnn_compression_notebook'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from model import CompressionModel
from quantization import soft_quantize
from data import seed_everything, split_images, make_loaders
from engine import fit, evaluate, load_checkpoint
from warm_start import warm_start
from entropy_context import fit_context_checkpoint
from comparison import compare_jpeg, visualize_decoded

GRID = [(256, 1e-4), (64, 1e-4), (128, 1e-4), (256, 0.), (256, 1e-3), (256, 1e-2)]


def label(k, rate):
    return f'k{k}_lambda{rate:g}'


def kmeans(points, k, seed=1512):
    gen = torch.Generator().manual_seed(seed)
    centers = points[torch.randperm(len(points), generator=gen)[:k]].clone()
    for _ in range(20):
        ids = torch.cdist(points, centers).argmin(1)
        for i in range(k):
            selected = points[ids == i]
            centers[i] = selected.mean(0) if len(selected) else points[torch.randint(len(points), (), generator=gen)]
    return centers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'evaluate'])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'compression_study')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps', 'cuda'])
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(args.device)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / 'data_1um_bicubic'
    splits = split_images(data_root, args.out / 'split_paths.json', seed=1512)
    data_config = dict(crop_size=64, batch_size=32, seed=1512,
                       limits=dict(train=1024, val=128, test=256))
    def loaders():
        return make_loaders(splits, **data_config)
    model_config = dict(width=64, latent_dim=16, levels=1, codebook_size=256, straight_through=True)
    protocol = dict(seed=1512, model=model_config, data=data_config, training_epochs=args.epochs,
                    grid=[dict(K=k, rate_weight=r) for k, r in GRID],
                    used_paths={s: [str(p.relative_to(data_root)) for p in dl.dataset.paths]
                                for s, dl in loaders().items()},
                    initialization='Shared 8-epoch continuous warmup; training-only CPU k-means; shared temperature schedule',
                    scope='Single-scale RDVQ-inspired supplied teaching model, not full paper reproduction')
    protocol_path = args.out / 'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError('Existing study has a different protocol; choose a new output directory')
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    shared_path = args.out / 'shared_initialization.pt'
    if args.action == 'train':
        if shared_path.exists():
            shared = torch.load(shared_path, map_location='cpu', weights_only=True)
        else:
            seed_everything(1512)
            base = CompressionModel(soft_quantize, **model_config).to(device)
            init = warm_start(base, loaders()['train'], device, epochs=8, max_vectors=8192)
            points = []
            vector_generator = torch.Generator().manual_seed(1512)
            with torch.no_grad():
                for x in loaders()['train']:
                    z = base.encode(x.to(device)).permute(0, 2, 3, 1).reshape(len(x), -1, 16).cpu()
                    positions = torch.randperm(z.shape[1], generator=vector_generator)[:8]
                    points.append(z[:, positions].reshape(-1, 16))
            points = torch.cat(points)[:8192]
            baseline_centers = kmeans(points, 256)
            distances = torch.cdist(baseline_centers, baseline_centers).square()
            distances.fill_diagonal_(float('inf'))
            init['temperature_start'] = max(float(distances.min(1).values.median()), 1e-6)
            shared = dict(state_dict={k: v.cpu() for k, v in base.state_dict().items()},
                          points=points, initialization=init)
            torch.save(shared, shared_path)
            del base
        init = shared['initialization']
        validations = []
        for k, rate in GRID:
            folder = args.out / label(k, rate)
            if (folder / 'resources.json').exists():
                print('Reusing completed run:', folder, flush=True)
                selected, state = load_checkpoint(folder / 'best.pt', soft_quantize, device)
            else:
                if folder.exists():
                    raise RuntimeError(f'Incomplete run at {folder}; preserve it and use a new study directory')
                seed_everything(1512)
                candidate = CompressionModel(soft_quantize, **dict(model_config, codebook_size=k))
                for module in ['encoder', 'decoder']:
                    getattr(candidate, module).load_state_dict({n[len(module)+1:]: v for n, v in shared['state_dict'].items() if n.startswith(module+'.')})
                with torch.no_grad():
                    candidate.codebook.copy_(kmeans(shared['points'], k))
                    candidate.prior_logits.zero_()
                # Reset data/augmentation RNG after initialization for equal budgets.
                seed_everything(1512)
                config = dict(epochs=args.epochs, lr=2e-4, rate_weight=rate,
                              temperature_start=init['temperature_start'],
                              temperature_end=init['temperature_start']*.2)
                selected, _ = fit(candidate, loaders(), config, folder, device)
                _, state = load_checkpoint(folder / 'best.pt', soft_quantize, device)
            validations.append(dict(run=folder.name, K=k, rate_weight=rate,
                                    selected_epoch=state['epoch'], **state['validation']))
            (args.out / 'validation_summary.json').write_text(json.dumps(validations, indent=2))
            del selected
        return

    # Evaluation is a separate action: all grid settings are fixed before test access.
    if not all((args.out / label(k, r) / 'resources.json').exists() for k, r in GRID):
        raise RuntimeError('Finish all prespecified training runs before test evaluation')
    records = []
    for k, rate in GRID:
        # Fit every context model on the same augmented training crops.
        seed_everything(1512)
        folder = args.out / label(k, rate)
        context_path = folder / 'best_arithmetic.pt'
        if not context_path.exists():
            fit_context_checkpoint(folder / 'best.pt', loaders()['train'], soft_quantize, device, context_path)
        # Fingerprints and entropy coding run on CPU for portable decoding.
        model, state = load_checkpoint(context_path, soft_quantize, 'cpu')
        comparison_dir = folder / 'test_comparison'
        summary_path = comparison_dir / 'summary.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())['metrics']
        else:
            summary, _ = compare_jpeg(model, loaders()['test'], torch.device('cpu'), comparison_dir,
                                     qualities=(1, 5, 10, 15, 20, 25, 30, 50, 70, 90), examples=2)
            decoder, _ = load_checkpoint(context_path, soft_quantize, 'cpu')
            from codec import decompress
            stream = (comparison_dir/'image_0.ecvq').read_bytes()
            torch.testing.assert_close(decompress(decoder, stream), decompress(model, stream))
            visualize_decoded(decoder, comparison_dir/'image_0.ecvq', comparison_dir/'image_0_original.png', comparison_dir, jpeg_quality=10)
            (folder/'decoding_verification.json').write_text(json.dumps(dict(
                independently_loaded_checkpoint=True, hard_reconstruction_roundtrips=len(loaders()['test'].dataset),
                complete_file_rate_includes_headers=True), indent=2))
        records.append(dict(run=folder.name, K=k, rate_weight=rate, checkpoint_bytes=context_path.stat().st_size,
                            selected_epoch=state['epoch'], **summary[0]))
        (args.out/'test_ablation_summary.json').write_text(json.dumps(records, indent=2))
    jpeg = [r for r in summary if r['method'].startswith('JPEG')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ['mean_psnr', 'mean_ssim']):
        ax.plot([r['actual_bpp'] for r in jpeg], [r[metric] for r in jpeg], color='gray', label='JPEG')
        for family, subset, marker in [('K ablation', [r for r in records if r['rate_weight']==1e-4], 'o'),
                                       ('Rate-weight ablation', [r for r in records if r['K']==256], 's')]:
            subset = sorted(subset, key=lambda r:r['actual_bpp'])
            ax.plot([r['actual_bpp'] for r in subset], [r[metric] for r in subset], marker=marker, label=family)
            for r in subset:
                text = str(r['K']) if family == 'K ablation' else f"{r['rate_weight']:g}"
                ax.annotate(text, (r['actual_bpp'], r[metric]), xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.set(xlabel='Complete-file bits per pixel', ylabel='PSNR (dB)' if metric=='mean_psnr' else 'RGB SSIM')
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out/'ablation_rate_distortion.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
