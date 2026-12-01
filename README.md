# ECE1512 Project B

JPEG artifact restoration and learned image compression, implemented from the supplied ECE1512 starter code.

## Experiment summary

- Completed both notebooks' missing exercises and passed correctness, independent metric, gradient, arithmetic coding, complete-file bitrate, and decoder mismatch checks.
- Completed full restoration training: ten epochs, all 12,335 training patches, validation-selected epoch 8, evaluation on all 1,653 test patches. PSNR gains are 2.04-2.44 dB across Q=10,15,20,25,30.
- Completed six 40-epoch compression runs covering two controlled ablation families: codebook size and rate-loss weight. The common eight-epoch continuous warmup and initialization use training data only.
- Evaluated every configuration on the same 256 held-out patches. Every DNN stream is decoded and checked against hard inference; an independently reloaded decoder is also verified.
- Baseline K=256, lambda=0.0001: 32.31 dB PSNR, SSIM 0.9262, 1.523 complete-file BPP, with shared checkpoint bytes reported separately.
- Both DNN and JPEG rates include full file headers. Estimated and latent-only BPP remain separate.
- `RESULTS_SUMMARY.md` contains readable tables. `report/Project_B_Report.pdf` is an IEEE-format report, with source and figures.
- The codec is a single-scale teaching approximation, not a complete reproduction of the published RDVQ architecture and training schedule. The report states this limitation.

Repository: https://github.com/AaronEmmanuel-UofT/ECE1512-Project-B.

Saved split manifests retain the original absolute root as provenance. Their relative image paths are validated under your current dataset folder, so clones can be evaluated on another computer without changing the recorded split.

## Dataset and splitting

Source: https://huggingface.co/datasets/LeonYe/ADPPatches

The starter archive contains no image bytes. The public dataset ZIP contains 12,616 train, 1,576 validation, and 1,576 test patches. Its supplied partitions share 93 train/validation, 94 train/test, and 92 validation/test **source-image names** after stripping the six-digit patch identifier and `_crop_...` suffix. These are related source patches, not necessarily duplicate image bytes.

`prepare_dataset.py` reshuffles the 98 source groups with seed 1512, using approximately 80/10/10 groups. It creates 12,335 training patches from 78 groups, 1,780 validation patches from 10 groups, and 1,653 test patches from 10 groups. It checks duplicate file bytes and keeps every source group within one split. The exact allocation is in `dataset_split_manifest.json`.

Download and extract the dataset into a folder outside the project data destination. Then run, from this project folder:

```bash
python prepare_dataset.py --source /absolute/path/downloaded/data_1um_bicubic --destination data_1um_bicubic
```

Source images are never edited. Hard links are preferred, with copying as a fallback. Dataset images are omitted from this code/results package; they are reproducible from the public download and split script.

## Environment

The saved experiments use PyTorch 2.8.0; CPU and Apple MPS execution are recorded in the run protocols. `requirements-tested-macos.txt` records the resolved packages. Install dependencies from `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

To use the notebooks, also install JupyterLab (`python -m pip install jupyterlab`) and open each notebook from its module folder:

- `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb`
- `dnn_compression_notebook/DNN_Compression_Student.ipynb`

Do not mix the two module folders in one Python kernel: their helper modules have the same names. Restart the kernel between notebooks.

## Restoration reproduction

A full training run uses all training/validation images and 128x128 crops:

```bash
python run_restoration.py --full --epochs 10 --out runs/restoration_reproduction
```

The saved results use ten epochs and validation-selected checkpoints. Use a new output directory to preserve the provided results. Evaluate the included checkpoint without retraining with:

```bash
python evaluate_restoration.py --checkpoint runs/restoration_full/model/best.pt --out runs/restoration_retest --split test
```

The output directory must be new. Use validation for tuning and run test evaluation only after fixing settings.

## Metric protocol

All metrics use normalized RGB images. PSNR is computed per image before averaging. The restoration exercise's MSE floor is 1e-10 (100 dB for identical images); the compression exercise specifies 1e-12 (120 dB). SSIM is implemented directly in PyTorch with an 11x11 Gaussian window, sigma 1.5, population moments, reflection padding, and full-map averaging. This matches installed TorchMetrics 1.8.2; TorchMetrics is used only as an independent verification reference. The starter notebook's claim that its reference excludes borders does not describe this version's default behavior.

JPEG settings: Pillow RGB, quality as recorded, 4:4:4 subsampling (`subsampling=0`), `optimize=False`. Restoration retains the input JPEG BPP. For 64x64 compression crops, JPEG header overhead is substantial; these rates should not be generalized to full images.

## Compression reproduction

```bash
python run_compression.py train --device auto
python run_compression.py evaluate --device auto
python plot_results.py
python build_report.py
```

The training script reuses completed runs with matching protocols; it preserves incomplete runs and refuses to overwrite them. Evaluation must follow all six training runs and does not tune settings on the test set. Context tables are fitted only on training images, using reset augmentation seeds for each configuration.

`runs/compression_study/` contains each run's configuration, selected checkpoints, histories, resource records, full-file JPEG comparison, actual DNN streams and decoded examples, and decoding verification. `protocol.json` records the exact shared sampled paths, budget, grid, and initialization policy. Compression training is a limited 1,024-image budget, not a full-dataset run.

To compile the generated IEEE LaTeX source, run Tectonic or your LaTeX installation from `report/`. The supplied `IEEEtran.cls` retains its upstream license. The IEEE PDF is already compiled.

## Public dataset download

```bash
python download_dataset.py --destination /absolute/path/course_dataset_download
python prepare_dataset.py --source /absolute/path/course_dataset_download/data_1um_bicubic --destination data_1um_bicubic
```

The download is about 2.1 GB and its SHA256 is verified. Use new empty destinations. The ZIP package omits raw dataset images and pilot input copies; the public URL, checksum, split manifest, and sampled path protocols reproduce them.

## Reproducibility

`report/figure_sources.json` maps every experimental figure to its data and plotting script, and gives the original filenames for reconstruction examples. Image numbers identify entries in the evaluation list; they are not class labels.

`REPRODUCIBILITY_CHECKLIST.md` records dataset splits, image sizes, JPEG settings, random seeds, codebook settings, rate accounting, and decoding checks, as requested by the assignment. Run `python verify.py` to check metric implementations, gradients and bitstream decoding.
