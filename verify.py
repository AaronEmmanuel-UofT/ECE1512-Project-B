"""Verify completed notebook exercises, independent metrics, and codec round trips."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs' / 'matplotlib-cache'))
os.environ.setdefault('MPLBACKEND', 'Agg')


def verify(module):
    import torch
    torch.set_num_threads(4)
    folder = ROOT / (module + '_notebook')
    sys.path.insert(0, str(folder))
    name = 'JPEG_Restoration_Student.ipynb' if module == 'jpeg_restoration' else 'DNN_Compression_Student.ipynb'
    nb = json.loads((folder / name).read_text())
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code' and not any(line.lstrip().startswith('%') for line in cell['source']):
            compile(''.join(cell['source']), f'{name}:cell{i}', 'exec')
    namespace = {'torch': torch, 'DEVICE': torch.device('cpu'), 'SEED': 42}
    if module == 'jpeg_restoration':
        from checks import run_correctness_checks
        namespace['run_correctness_checks'] = run_correctness_checks
        for index in (17, 19, 21, 23):
            exec(''.join(nb['cells'][index]['source']), namespace)
        # Check the repaired command-line training helper as well.
        run_correctness_checks(device=torch.device('cpu'))
    else:
        for index in (7, 11, 12):
            exec(''.join(nb['cells'][index]['source']), namespace)
        from checks import check_soft_quantize, check_pipeline
        check_soft_quantize(namespace['soft_quantize'])
        check_pipeline(namespace['soft_quantize'])
        # Verify that the public comparison reports complete-file BPP.
        import tempfile
        from model import CompressionModel
        from comparison import compare_jpeg
        from codec import payload_size, decompress
        candidate = CompressionModel(namespace['soft_quantize'], width=8, latent_dim=4,
                                     levels=2, codebook_size=7)
        with tempfile.TemporaryDirectory() as temporary:
            summary, _ = compare_jpeg(candidate, [torch.rand(1, 3, 19, 23)], torch.device('cpu'),
                                      temporary, qualities=(10,), examples=1)
            stream = (Path(temporary) / 'image_0.ecvq').read_bytes()
            assert summary[0]['actual_bpp'] == 8 * len(stream) / (19 * 23)
            assert summary[0]['latent_bpp'] == 8 * payload_size(stream) / (19 * 23)
            with torch.no_grad():
                candidate.codebook.add_(0.01)
            try:
                decompress(candidate, stream)
            except ValueError as error:
                assert 'checkpoint' in str(error)
            else:
                raise AssertionError('A mismatching decoder must reject the file')
        print('Complete-file BPP and mismatched decoder rejection passed.')
        from arithmetic import encode as arithmetic_encode, decode as arithmetic_decode
        import numpy as np
        ids = np.tile(np.arange(7, dtype=np.int64), (9, 3))
        prior = np.full(7, 1/7)
        counts = np.ones((8, 7), dtype=np.int32)
        for axis in ('left', 'up'):
            payload = arithmetic_encode(ids, 7, prior, axis, counts)
            recovered = arithmetic_decode(payload, *ids.shape, 7, prior, axis, counts)
            np.testing.assert_array_equal(recovered, ids)
        print('Left/up arithmetic index round trips passed.')
    from metrics import ssim_per_image
    from torchmetrics.functional.image import structural_similarity_index_measure
    rng = torch.Generator().manual_seed(1512)
    for height, width in [(11, 11), (24, 28), (64, 64)]:
        a = torch.rand(2, 3, height, width, generator=rng)
        for b in (a, a*.8+.1, torch.zeros_like(a), torch.ones_like(a)):
            expected = structural_similarity_index_measure(b, a, data_range=1.0, reduction='none')
            torch.testing.assert_close(ssim_per_image(b, a), expected, atol=1e-5, rtol=1e-4)
    print(module + ': notebook exercise and independent SSIM checks passed.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--module', choices=['jpeg_restoration', 'dnn_compression'])
    args = p.parse_args()
    if args.module:
        verify(args.module)
    else:
        for module in ('jpeg_restoration', 'dnn_compression'):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--module', module], check=True)
