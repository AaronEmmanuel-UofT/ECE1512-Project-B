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
- Controlled training ablations use the single-scale teaching codec. A separate evaluation uses the complete official pretrained RDVQ architecture and authors' actual tensor-rANS coder; the authors' full training is not repeated.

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

## Official pretrained RDVQ evaluation

The official evaluation uses the authors' MIT-licensed implementation at commit `a2744eedd803d9e20b55b4b0c935ec211a07d184`, not the course approximation. Source: https://github.com/CVL-UESTC/RDVQ. Author-provided weights: https://huggingface.co/CVLUESTC/RDVQ. `official_rdvq_cpu.patch` changes only three device allocations; all checkpoint parameters load strictly and remain frozen.

Use Python 3.12 (at least 3.10), PyTorch 2.8.0, and a C++17 compiler (macOS Command Line Tools or a Linux compiler). The native coder compiles on its first invocation. The three weights require approximately 3.03 GB in total and are downloaded separately with SHA256 verification rather than committed to GitHub.

```bash
python -m pip install -r requirements.txt -r requirements-rdvq.txt
python prepare_official_rdvq.py
python evaluate_official_rdvq.py jpeg --data-root data_1um_bicubic --threads 2
python evaluate_teaching_256.py --data-root data_1um_bicubic
python evaluate_official_rdvq.py rdvq --checkpoint lam_0.8_tau_0.01.pt --threads 6
python evaluate_official_rdvq.py rdvq --checkpoint lam_4.8_tau_0.1.pt --threads 6
python evaluate_official_rdvq.py rdvq --checkpoint lam_12_tau_0.1.pt --threads 6
```

All 256 previously fixed test paths are used, center-cropped from 272 to 256 pixels. No test images select, train, or fine-tune weights. All 28 slices (336 indices) are transmitted. The 64-pixel teaching ablations remain a separate experiment. JPEG and the frozen teaching baseline are re-evaluated on the identical 256-pixel crops; compare only within the same protocol.

Fresh-process decoding, shown for one checkpoint (repeat with the other two names):

```bash
python evaluate_official_rdvq.py decode --checkpoint lam_4.8_tau_0.1.pt --threads 6 --bin runs/official_rdvq/lam_4.8_tau_0.1/bitstreams/image_000.bin --reference runs/official_rdvq/lam_4.8_tau_0.1/image_0_decoded_float.npy --receipt runs/official_rdvq/lam_4.8_tau_0.1/fresh_decoder.json
python build_official_figures.py
python build_report.py
```

The `.npy` file is a verification reference only: it is never supplied to the decoder. Decoding uses only the stored bitstream and shared pretrained model/configuration. Results and bitstreams are in `runs/official_rdvq`. Full-file BPP includes container bytes; payload and probability-based estimates are separately recorded. Shared weights are excluded from per-image bitrate and explicitly reported as deployment cost. The three checkpoints differ in temperature as well as lambda, so their comparison is not a controlled lambda ablation. Published training and published benchmark scores are not claimed.

## Controlled official-model slice experiment

`evaluate_official_slices.py` holds the official `lam_4.8_tau_0.1.pt` checkpoint and all 256 test crops fixed, changing only the transmitted-slice count (12, 20, 28). The 28-slice result is reused from the complete-transmission evaluation. Reduced prefixes use the official decoder with deterministic greedy completion (`sample_logits=False`), not random sampling. The slice counts transmit 80, 208, and 336 indices respectively. Only transmitted indices are expected and checked to match the encoder exactly. Omitted suffix indices are generated locally; their coincidence with original indices is recorded separately and is not a lossless-decoding claim.

```bash
python evaluate_official_slices.py evaluate --slices 12 --threads 6
python evaluate_official_slices.py evaluate --slices 20 --threads 6
python evaluate_official_slices.py decode --slices 12 --threads 6
python evaluate_official_slices.py decode --slices 20 --threads 6
python build_slice_figures.py
python build_report.py
```

Protocol, per-image metrics, actual bitstreams, and fresh-process decoder receipts are in `runs/official_rdvq/slice_ablation`. The original schematic is generated by `build_rdvq_architecture.py` from the cited paper and pinned official source. It distinguishes neural probability prediction, byte coding, training gradients, and generated suffixes.

## Report format

The report uses `IEEEtran` with explicit `10pt,conference,twocolumn,letterpaper` options for a standard IEEE conference-paper layout. The submission cover is retained; the following page begins directly with the abstract, without repeating the title, authors, or affiliation. The separately supplied submission PDF includes the required cover with both students' IDs. The public repository PDF contains the report body without student numbers. The complete submission is checked against the 20-page limit, including its cover. The LaTeX source and generated figures are included. Compile with a Unicode-capable TeX engine such as XeLaTeX (two passes) or Tectonic; Times New Roman and Courier New must be available.

## Training-loss lambda analysis

`build_lambda_analysis.py` recomputes and checks the completed fixed-K=256 sweep at lambda 0, 0.0001, 0.001, and 0.01 from the saved per-image measurements. Other training settings and the test-image order are checked for consistency. It produces `runs/compression_study/lambda_analysis.json`, `report/lambda_analysis.tex`, and the three-panel `report/lambda_response.png`. Run it directly with `python build_lambda_analysis.py`, or run `python build_report.py` to regenerate it with the report. The analysis uses the existing four trained models, without additional training or test-driven model selection. It distinguishes the training-prior rate estimate, actual latent payload, and complete-file bitrate. This controlled loss-weight experiment is separate from the official model's checkpoint and slice comparisons.
