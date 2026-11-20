"""Build an IEEE-style LaTeX report draft from measured experiment outputs."""
import json
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / 'report'


def tex(value):
    return str(value).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def build():
    from plot_results import build as build_plots
    build_plots()
    from build_submission_figures import build as build_submission_figures
    build_submission_figures()
    test = ROOT / 'runs/restoration_full/test_evaluation'
    study = ROOT / 'runs/compression_study'
    with (test/'quality_metrics.csv').open() as f:
        restoration = list(csv.DictReader(f))
    compression = json.loads((study/'test_ablation_summary.json').read_text())
    if len(compression) != 6:
        raise RuntimeError('Report requires all six completed ablation evaluations')
    history = json.loads((ROOT/'runs/restoration_full/model/history.json').read_text())
    selected = max(history, key=lambda x:x['restored_psnr'])
    rows = []
    gains = []
    for q in (10, 15, 20, 25, 30):
        a = next(r for r in restoration if int(r['Q'])==q and r['Method']=='JPEG')
        b = next(r for r in restoration if int(r['Q'])==q and r['Method']=='CNN + L1')
        gain = float(b['PSNR'])-float(a['PSNR'])
        gains.append(gain)
        rows.append(f"{q} & {float(a['BPP']):.3f} & {float(a['PSNR']):.2f} & {float(b['PSNR']):.2f} & {float(a['SSIM']):.4f} & {float(b['SSIM']):.4f} " + r'\\')
    codec_rows = []
    for r in compression:
        codec_rows.append(f"{r['K']} & {r['rate_weight']:g} & {r['actual_bpp']:.3f} & {r['latent_bpp']:.3f} & {r['mean_psnr']:.2f} & {r['mean_ssim']:.4f} " + r'\\')
    base = next(r for r in compression if r['K']==256 and r['rate_weight']==1e-4)
    jpeg_summary = json.loads((study/base['run']/'test_comparison/summary.json').read_text())
    jpeg = [r for r in jpeg_summary['metrics'] if r['method'].startswith('JPEG')]
    nearest = min(jpeg, key=lambda r:abs(r['actual_bpp']-base['actual_bpp']))
    jpeg_rows = '\n'.join(f"{tex(r['method'])} & {r['actual_bpp']:.3f} & {r['mean_psnr']:.2f} & {r['mean_ssim']:.4f} " + r'\\' for r in jpeg)
    base_summary = json.loads((study/base['run']/'test_comparison/summary.json').read_text())
    content = r'''\documentclass[conference]{IEEEtran}
\usepackage{fontspec}\setmainfont{Times New Roman}
\usepackage{amsmath,amssymb,graphicx,booktabs,url}
\usepackage[hidelinks]{hyperref}
\title{JPEG Artifact Restoration and a Teaching Study of Rate--Distortion Vector Quantization}
\author{\IEEEauthorblockN{Aaron Emmanuel and George Mikhaiel}
\IEEEauthorblockA{University of Toronto\\ECE1512 Project B}}
\begin{document}
\maketitle
\begin{abstract}
We implement JPEG artifact restoration and a decodable learned image compression pipeline using the supplied ECE1512 teaching code. A residual convolutional network is trained on all 12,335 training patches in a source-image-disjoint partition. On 1,653 held-out patches, it improves PSNR over JPEG by @@GAINRANGE@@ dB at quality factors 10, 15, 20, 25, and 30. A single-scale vector-quantized codec is studied with six prespecified configurations, varying codebook size and rate weight. We distinguish estimated entropy, compressed latent payload, and complete-file bitrate, and verify reconstruction from stored integer indices. The compression study follows the course-provided simplified RDVQ implementation and distinguishes its mechanisms from the full published system.
\end{abstract}
\section{Introduction and Related Work}
JPEG compression applies an $8\times8$ block discrete cosine transform, quantization, and lossless symbol coding. Coarse quantization removes information and can expose block boundaries, ringing near edges, and missing texture. A quality factor controls an encoder's quantization settings rather than specifying a fixed bitrate. Post-decoding restoration changes pixels but leaves the transmitted JPEG stream unchanged. Learned compression instead learns the representation that is stored. These two tasks answer different questions: restoration asks how much visual quality can be recovered from an existing bitstream, whereas compression asks which representation should be transmitted under a storage constraint. Their BPP values cannot be compared across our different crop protocols.

An analysis transform maps an image to compact latent features; quantization converts those features into discrete symbols; an entropy model assigns probabilities used by a lossless coder; and a synthesis transform reconstructs pixels from the decoded symbols. Quantization introduces distortion, while an inaccurate probability model wastes bits. Joint training must therefore address both reconstruction and the distribution of the transmitted representation. Our study connects those components through the four prescribed papers.

Ball\'e et al.~\cite{balle} jointly optimize nonlinear analysis/synthesis transforms and a factorized entropy model. Additive uniform noise approximates scalar rounding during training; generalized divisive normalization supplies adaptive nonlinear transforms. Residual latent dependence motivates richer priors. The central contribution is to optimize the transform and probability model for the same rate--distortion objective, rather than learning only a reconstruction network. The factorized prior treats symbols as independent and consequently leaves predictable structure unexploited. This gives a useful reference for interpreting our own factorized categorical training prior, although our vector symbols and straight-through relaxation differ from their scalar quantizer.

Minnen et al.~\cite{minnen} combine a hyperprior with autoregressive context to predict conditional Gaussian means and scales. Both main and side-information bits contribute to rate. Causal prediction improves modeling but increases sequential decoding work. The hyperprior communicates image-dependent distribution information through a second coded stream; already decoded neighbors supply complementary context without another side stream. This separates two sources of predictability that a fixed marginal prior cannot express. Its practical limitation is that more accurate conditional probabilities require the decoder to wait for the conditioning symbols. Our fitted left/up context coder uses a much simpler causal dependency and does not reproduce the learned Gaussian hyperprior.

ELIC~\cite{elic} combines uneven channel groups with spatial checkerboard context and hyperprior information. Residual bottleneck transforms improve the rate--speed tradeoff. Group dependencies remain, so improved parallelism does not imply fully independent decoding. Uneven groups allocate different channel counts to successive decoding stages, while spatial context divides a group into positions that can be processed in parallel. Thus ELIC explicitly considers computational order as well as compression quality. It is a scalar-latent approach, whereas RDVQ optimizes assignments to discrete codewords. Neither ELIC's efficiency nor its benchmark accuracy is established by our small CNN experiment.

RDVQ~\cite{rdvq} provides a differentiable index-distribution rate branch while retaining hard reconstruction and coding. Its multi-scale tokenizer and masked Transformer differ from our single-scale CNN and factorized prior. The original also uses staged training, a frozen codebook during joint fine-tuning, and perceptual objectives; those are outside the supplied teaching implementation. Relative to Ball\'e, RDVQ replaces scalar latent rounding with vector-codebook assignments and a discrete index rate branch. Relative to Minnen and ELIC, it emphasizes making vector quantization compatible with rate optimization rather than only strengthening a scalar entropy prior. Its richer tokenizer, entropy network, training stages, and perceptual terms require resources and assumptions absent from this exercise. Consequently, explaining the mechanism does not establish reproduction of the published operating points.

\section{Data and Evaluation Protocol}
The notebook-specified ADPPatches archive contains 15,768 PNG patches. Original split folders share source-image names after removing patch counters and crop suffixes. We therefore group all patches from the same named source image together, then partition 98 groups with seed 1512: 78/10/10 groups yield 12,335/1,780/1,653 train/validation/test patches. No duplicate image bytes are accepted by the preparation script. This grouping rule is based on filenames, not an independently verified biological identity annotation. The dataset URL, archive checksum, and exact path manifests are provided.

All methods use RGB values in $[0,1]$. PSNR is computed per image and averaged, rather than taking the logarithm of a dataset-averaged error. RGB SSIM uses an $11\times11$ Gaussian window, $\sigma=1.5$, population moments, reflection padding, and full-map averaging. For image $i$, $\mathrm{MSE}_i$ averages squared error over all RGB pixels and $\mathrm{PSNR}_i=10\log_{10}(1/\max(\mathrm{MSE}_i,\epsilon))$. The restoration exercise uses $\epsilon=10^{-10}$; compression uses $10^{-12}$. This affects identical-image checks rather than the reported lossy reconstructions. Local SSIM is
\begin{equation}
\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)},
\end{equation}
with $C_1=0.01^2$, $C_2=0.03^2$, and Gaussian-weighted population moments. Channel and spatial scores are averaged per image. Our implementations are checked against analytic examples and an independent TorchMetrics reference. JPEG uses Pillow with 4:4:4 subsampling and optimization disabled. No held-out image is used for warmup, codebook initialization, context fitting, or checkpoint selection. Repeated patches from one source are correlated; filename grouping reduces this particular leakage risk but does not prove patient-level independence. Compression uses a fixed smaller sample for computational feasibility, so its sample size is deliberately distinguished from the full restoration evaluation. Different experiment crop sizes are stated below; comparisons within each task use identical crops.

\section{JPEG Restoration}
The network has five $3\times3$ convolutional layers, width 32, ReLU hidden activations, and 29,507 parameters. It predicts a residual correction:
\begin{equation}
\widehat x=\mathrm{clip}_{[0,1]}(y+f_\theta(y)).
\end{equation}
Training minimizes $\mathrm{mean}|\widehat x-x|$, as specified by the starter exercise. This is L1, whereas the lecture illustrates MSE. Training uses random $128\times128$ crops, horizontal/vertical flips as supplied by the dataset helper, and JPEG qualities $\{10,20,30\}$. Evaluation uses deterministic center crops; qualities 15 and 25 are unseen during training. Undersized images use the supplied resizing rule.

AdamW uses learning rate $2\times10^{-4}$, weight decay $10^{-4}$, batch size 16, seed 42, and a cosine schedule over ten epochs. The checkpoint with highest validation PSNR is selected; epoch @@EPOCH@@ is used for the test results. Tests were not used to tune the model. Predicting a residual encourages the network to correct the decoded input while retaining information already present in it. L1 gives a direct pixel-error objective without adversarial or perceptual supervision; the experiment therefore evaluates fidelity and structure rather than a claim of perceptually plausible detail generation. Clipping enforces the metric range at inference. The saved configuration and training history record the selected epoch and validation scores.

\begin{table}[t]
\caption{Restoration on all 1,653 held-out patches. JPEG and CNN use the same input JPEG bitrate. PSNR is in dB.}
\centering\scriptsize
\begin{tabular}{rrrrrr}\toprule
Q & BPP & JPEG PSNR & CNN PSNR & JPEG SSIM & CNN SSIM\\\midrule
@@RESTORATION@@
\bottomrule\end{tabular}
\label{tab:restore}
\end{table}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{../runs/restoration_full/test_evaluation/quality_curves.png}
\caption{Held-out restoration results at the required JPEG quality factors.}
\end{figure}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{../runs/restoration_full/test_evaluation/examples/comparison_000_q10.png}
\caption{A fixed test example at Q10: original, JPEG, and CNN reconstruction, with aligned center detail.}\label{fig:restore10}
\end{figure}
The test gains range from @@GAINRANGE@@ dB. The gain is 2.42 dB at Q10 and 2.04 dB at Q30, while unseen qualities Q15 and Q25 gain 2.44 and 2.19 dB. This demonstrates interpolation across the trained degradation levels on this dataset. Figure~\ref{fig:restore10} shows reduced block boundaries and smoother transitions after restoration, although some fine texture remains softer than the original. The residual network can learn contextual corrections to quantization errors but cannot uniquely recover information discarded by JPEG. Aggregate SSIM and representative examples should therefore be considered together. This experiment does not establish generalization beyond this dataset or provide uncertainty across random seeds.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{../runs/restoration_full/test_evaluation/examples/comparison_001_q25.png}
\caption{A second fixed test patch at unseen quality Q25, with the same original/JPEG/CNN ordering and aligned detail.}\label{fig:restore25}
\end{figure}
Figure~\ref{fig:restore25} provides a second image and an intermediate quality rather than selecting only the most severe compression case. At Q25, the aggregate SSIM increases from 0.8646 to 0.9081; at Q10 it increases from 0.7807 to 0.8478. These changes are consistent with the PSNR improvements, but neither scalar metric guarantees preservation of every narrow structure. The qualitative panels should be inspected for softened boundaries and lost local variation as well as suppression of JPEG artifacts. Only the transmitted JPEG bytes define the reported BPP: the restoration network is shared processing at the receiver and does not retroactively reduce that file size.

\section{Learned Compression Method}
\subsection{Course Scope and Relation to RDVQ}
We implement the course-provided simplified RDVQ pipeline. The Project B lecture explicitly introduces a simplified rate objective, and the supplied starter defines the single-scale CNN, categorical prior, quantizer interface, and file codec~\cite{course}. The completed exercises supply the differentiable assignments and quality metrics. Table~\ref{tab:scope} distinguishes this course implementation from the published system~\cite{rdvq}.
\begin{table}[t]
\caption{Published RDVQ and the course-provided implementation.}
\centering\scriptsize
\begin{tabular}{p{.18\columnwidth}p{.35\columnwidth}p{.35\columnwidth}}\toprule
Component & Published RDVQ~\cite{rdvq} & Course implementation\\\midrule
Latents & Multi-scale hierarchy & Single-scale vector grid\\
Codebook & $4096\times32$; frozen for joint RD training & $K\times16$; jointly trainable\\
Rate model & Masked autoregressive Transformer & Factorized categorical prior\\
Actual coder & Learned conditional entropy coding & zlib or fitted left/up context arithmetic coding\\
Distortion & Codebook, MSE, LPIPS and GAN terms & RGB MSE\\
Training & Staged large-scale pretraining and RD fine-tuning & Shared continuous warmup and joint training\\\bottomrule
\end{tabular}\label{tab:scope}
\end{table}
\subsection{Architecture and Quantization}
The supplied single-scale encoder uses a stride-two convolution, a residual block, and a projection to 16 latent channels. Width is 64, yielding a $32\times32$ vector grid for a $64\times64$ input. The decoder projects vectors back to hidden channels, applies residual processing and nearest-neighbor upsampling followed by convolution, and produces sigmoid RGB output. Codebooks contain $K\in\{64,128,256\}$ learned 16-dimensional vectors. Hard assignment stores an integer index per spatial location; floating-point soft mixtures are never transmitted.

For latent vectors $z_i$ and codewords $e_k$, the student implementation computes
\begin{align}
 d_{ik}&=\|z_i\|^2+\|e_k\|^2-2z_i^Te_k,\\
 p_{ik}&=\operatorname{softmax}_k(-d_{ik}/\tau),\qquad
 \widetilde z_i=\sum_k p_{ik}e_k.
\end{align}
This matrix formulation avoids allocating an $N\times K\times D$ distance tensor. A smaller positive temperature sharpens assignments, while a large temperature approaches a uniform mixture. A weighted average of indices is not an embedding vector and cannot replace the weighted sum of codewords.

\subsection{Rate--Distortion Training}
Let $r=\mathrm{softmax}(a)$ be the learned categorical prior. With batch size $B$ and input dimensions $H,W$,
\begin{align}
R_{\mathrm{soft}}&=\frac{\sum_{i,k}p_{ik}[-\log_2 r_k]}{BHW},\\
\mathcal L&=\mathrm{MSE}(x,\widehat x)+\lambda R_{\mathrm{soft}}.
\end{align}
MSE penalizes normalized RGB reconstruction error; the rate term favors predictable indices. The multiplier trades reconstruction fidelity against estimated storage cost. Because this convention weights rate, its numeric multiplier should not be directly compared with papers using $R+\lambda D$.

Straight-through mode uses hard embeddings in the reconstruction forward pass and soft-mixture gradients in the backward pass. The relaxed probabilities also carry the rate gradient to the encoder. At validation and deployment, nearest-neighbor indices are used. Hard validation MSE plus the run's own weighted estimated rate selects checkpoints. Annealing the temperature and validating with hard assignments help address the training--evaluation discrepancy. Loss values using different multipliers are not directly comparable.

More explicitly, for $k_i=\arg\min_k d_{ik}$ the reconstruction embedding is
\begin{equation}
z_i^{\mathrm{ST}}=\widetilde z_i+\mathrm{stopgrad}(e_{k_i}-\widetilde z_i).
\end{equation}
Its forward value is exactly $e_{k_i}$; its surrogate derivative follows the soft mixture. An argmin alone is locally constant in the assignments and supplies no useful gradient through changes of selected index. The relaxation makes distances, encoder outputs, and codewords sensitive to the reconstruction and rate objectives during training. Prior logits receive the cross-entropy gradient. At $\lambda=0$, those logits receive no rate-driven update, explaining why the saved estimated rate is the uniform-prior two BPP for a 256-symbol codebook with one symbol per four pixels.

The soft branch remains an approximation. At nonzero temperature, a weighted mixture can represent a vector unavailable to the hard decoder; at very low temperature, useful gradients may become concentrated near assignment boundaries. Straight-through reconstruction ensures that the training forward path sees hard codewords, but does not make its backward derivative exact. Hard validation is necessary to check the actual deployment representation. Actual storage also depends on the separate fitted coding model, so a lower relaxed rate need not translate proportionally into a smaller file.

A shared continuous autoencoder warmup runs for eight epochs on training data only. Each codebook is initialized by CPU k-means on 8,192 latent vectors sampled across the 1,024 training patches. All configurations share warmup weights and a temperature schedule determined from the baseline codebook. Each run resets seed 1512 and trains for 40 epochs with Adam, learning rate $2\times10^{-4}$, batch 32, and gradient clipping at norm 1. The compression budget uses 1,024 train and 128 validation patches; the prespecified held-out sample has 256 test patches. This limited budget is a limitation, not full-dataset codec training.

\subsection{Actual Storage and Decoding}
The bitstream stores packed integer indices, compressed with zlib or a smaller causal left/up arithmetic payload when training-derived context tables are available. Metadata includes original and latent dimensions, symbol width, and a matching-model fingerprint; the context format also checks index-payload integrity. The receiver reloads the matching shared checkpoint and decodes indices into codewords before reconstruction.

Reported actual BPP is $8\times\text{complete file bytes}/(HW)$ for both methods, including headers. Latent-only and estimated BPP are reported separately. The shared checkpoint and context-table bytes are excluded from per-image rate, consistent with an amortized shared-model assumption, but checkpoint sizes are supplied. The baseline shared checkpoint is @@CHECKPOINT@@ MiB. A one-image deployment would need to account for that additional transfer cost. For $n$ images of equal size, including a shared decoder of $S$ bytes adds $8S/(nHW)$ BPP to the amortized rate. For the baseline checkpoint and a single $64\times64$ image this contribution is about 2,577 BPP, overwhelming the per-image payload. Even though shared model distribution is conventional in learned-codec comparisons, this example makes the assumption material for small collections.

The fitted arithmetic context probabilities are stored in the shared checkpoint. A header and model fingerprint allow the decoder to interpret an individual stream, but they do not replace its neural weights or codebook. We check both index recovery and agreement of the reconstructed output with hard inference. All 1,536 test streams across six configurations pass round-trip reconstruction checks, and each configuration is also checked after loading a decoder independently. These checks establish implementation consistency, not generalization quality.

\section{Compression Evaluation and Ablations}
Two factors are varied independently: $K=64,128,256$ at $\lambda=10^{-4}$, and $\lambda=0,10^{-4},10^{-3},10^{-2}$ at $K=256$. The shared baseline produces six distinct runs. Dataset paths, crop size, seed, optimizer, warmup, temperature policy, and training budget are fixed. Context tables are fitted only to training images. All grid settings are fixed before test evaluation. Every tested DNN stream is decoded and its reconstruction checked against hard inference; mismatching checkpoints are rejected by the codec.

\begin{table}[t]
\caption{Controlled compression studies on the same 256 held-out $64\times64$ crops. Full BPP includes the DNN header; latent BPP excludes it.}
\centering\scriptsize
\begin{tabular}{rrrrrr}\toprule
K & $\lambda$ & Full BPP & Latent BPP & PSNR & SSIM\\\midrule
@@COMPRESSION@@
\bottomrule\end{tabular}
\label{tab:codec}
\end{table}
\begin{figure*}[t]
\centering\includegraphics[width=.93\textwidth]{../runs/compression_study/ablation_rate_distortion_zoom.png}
\caption{Complete-file rate--distortion comparisons, zoomed to the learned operating region; the full JPEG curve is included in the results package. Marker annotations identify K or the rate weight. The lines connect measured configurations; they are not proofs of a continuous operating curve.}
\end{figure*}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{../runs/compression_study/@@BASE@@/test_comparison/decoded_image_comparison.png}
\caption{Reconstruction from a saved compressed file. JPEG Q10 is a qualitative reference at its own rate, not a matched-bitrate comparison.}
\end{figure}
The baseline yields @@BASEPSNR@@ dB, SSIM @@BASESSIM@@, and @@BASEBPP@@ complete-file BPP. The closest measured JPEG point is @@JPEG@@ at @@JPEGBPP@@ BPP and @@JPEGPSNR@@ dB. These rates differ, so this nearest point alone does not establish superiority at equal rate. The complete JPEG curve is provided, and estimated entropy must not be substituted for actual file size.

\begin{table}[t]
\caption{Measured JPEG reference points on exactly the same 256 compression-test crops. Rates include the complete JPEG file.}
\centering\small\begin{tabular}{lrrr}\toprule
Method & BPP & PSNR (dB) & SSIM\\\midrule
@@JPEGROWS@@
\bottomrule\end{tabular}\label{tab:jpeg}
\end{table}
\begin{figure*}[t]
\centering\includegraphics[width=.93\textwidth]{figures/full_rate_distortion.png}
\caption{Full measured reference range for PSNR and SSIM, including JPEG's higher-rate points. Each square is one learned configuration; unlike the zoomed view, this figure shows where JPEG reaches higher absolute reconstruction quality.}\label{fig:full}
\end{figure*}
@@ABLATIONDISCUSSION@@

\begin{figure*}[t]
\centering\includegraphics[width=.93\textwidth]{figures/codebook_examples.png}
\caption{Codebook-size ablation at fixed $\lambda=10^{-4}$ on the first two test examples. Labels are per-image complete-file BPP and PSNR from the actual decoded stream; the originals are identical across runs.}\label{fig:k}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=.98\textwidth]{figures/rate_weight_examples.png}
\caption{Rate-weight ablation at fixed $K=256$ on the same two examples. Fine differences must be interpreted alongside the aggregate metrics; the figure does not claim each pixel improves monotonically.}\label{fig:lambda}
\end{figure*}
\subsection{Interpreting the Controlled Ablations}
Increasing K from 64 to 256 raises PSNR by 0.91 dB and SSIM by 0.0122, while complete-file BPP increases by 0.277. The K128 point lies between these endpoints. Larger codebooks offer more reconstruction vectors but also more symbol choices to describe, so improved fidelity has a measured storage cost. Codebook size also changes the shared parameter count and initialization problem; it is a capacity intervention, not a guarantee of equal optimization difficulty. Figure~\ref{fig:k} shows the corresponding decoded images on two fixed examples without changing the test crop.

Increasing the rate weight from zero to 0.01 reduces complete-file rate by approximately 25.2\%, with a 1.19 dB PSNR reduction and 0.0140 SSIM reduction. At 0.001, PSNR remains close to the 0.0001 baseline while BPP falls from 1.523 to 1.428. These measured operating points demonstrate a tradeoff, but one seed and finite optimization cannot establish the best achievable frontier. The zero-weight run has slightly higher PSNR and slightly lower SSIM than the baseline, illustrating that these two metrics need not rank every configuration identically. Figure~\ref{fig:lambda} provides reconstruction evidence for the full rate-weight family.

\subsection{Fairness and Rate Accounting}
The baseline's 32.31 dB exceeds JPEG Q50's roughly 32.18 dB at substantially lower complete-file rate, but this is a comparison between measured operating points, not a matched-rate interpolation or a published benchmark claim. Table~\ref{tab:jpeg} and Figure~\ref{fig:full} preserve all tested JPEG settings so that the nearest low-rate point alone cannot dominate interpretation. JPEG reaches higher absolute quality as its file size increases. We do not report BD-rate because the measured ranges and small-image header floor make such a summary difficult to interpret reliably.

For the baseline, the estimated rate is 1.934 BPP, arithmetic payload rate is 1.211 BPP, and full-file rate is 1.523 BPP. The factorized prior estimates independent symbol costs, whereas the actual context model exploits neighboring symbols; coding overhead then adds bytes back. The roughly 0.312 BPP difference between payload and full stream is important on a $64\times64$ crop. JPEG is also charged for its complete file, including tables and headers. This is a fair accounting rule for the tested inputs, but it is not evidence that the same advantage persists on full-resolution images.

\section{Limitations and Reproducibility}
The teaching codec omits the published RDVQ multi-scale autoregressive model and its complete training and perceptual objectives; its results must be described as a simplified mechanism study. Single-seed, limited-budget ablations cannot establish benchmark competitiveness or uncertainty. Small crops amplify file-header overhead. A factorized training prior and a separately fitted context coder can produce different estimated and measured rate trends. Full-file rates and checkpoint sizes should therefore be interpreted jointly.

The accompanying code contains source-disjoint manifests, dataset checksum, configurations, seeds, selected checkpoints, training histories, independent metric checks, actual bitstreams, and plotting scripts. Restore results can be regenerated with \texttt{run\_restoration.py} and \texttt{evaluate\_restoration.py}; compression with the separate train/evaluate actions of \texttt{run\_compression.py}. The dataset source is available at \url{https://huggingface.co/datasets/LeonYe/ADPPatches}. The accompanying README explains installation and execution. Code, configurations, results, checkpoints, and auxiliary figures are available at \url{https://github.com/AaronEmmanuel-UofT/ECE1512-Project-B}. The repository is private for coursework; reviewers and graders require access. Dataset image bytes are downloaded from the recorded public source rather than included in the email package. The archive checksum and grouping manifest allow the original partition to be reconstructed.

\section{Conclusion}
On this held-out source-group partition, residual JPEG restoration improves PSNR and SSIM across all five required qualities without changing the input bitrate. The learned compression study demonstrates integer-codebook transmission, differentiable rate-aware training, and a measurable capacity/rate tradeoff in six controlled configurations. Complete-file measurement and successful independent decoding support the validity of the reported implementation. The limited training budget, shared-model assumption, small crops, and simplified architecture restrict the scope of those findings; they do not reproduce the complete published RDVQ system.

\begin{thebibliography}{5}
\bibitem{balle} J. Ball\'e, V. Laparra, and E. P. Simoncelli, ``End-to-end optimized image compression,'' ICLR, 2017, arXiv:1611.01704 (2016 preprint).
\bibitem{minnen} D. Minnen, J. Ball\'e, and G. Toderici, ``Joint autoregressive and hierarchical priors for learned image compression,'' NeurIPS, 2018, arXiv:1809.02736.
\bibitem{elic} D. He et al., ``ELIC: Efficient learned image compression with unevenly grouped space-channel contextual adaptive coding,'' CVPR, 2022, pp. 5718--5727, arXiv:2203.10886.
\bibitem{rdvq} S. Jiang et al., ``Differentiable vector quantization for rate-distortion optimization of generative image compression,'' CVPR, 2026, pp. 14440--14450, arXiv:2604.10546.
\bibitem{course} L. Ye, ``ECE1512 Project B: From DNN image restoration to learned image compression,'' course lecture slides, November 2026, slides 11--13, and accompanying Project B starter code.
\end{thebibliography}
\end{document}
'''
    # Describe measured endpoints without assuming the ablation is monotonic.
    k64 = next(r for r in compression if r['K']==64)
    k256 = base
    zero = next(r for r in compression if r['K']==256 and r['rate_weight']==0)
    high = next(r for r in compression if r['K']==256 and r['rate_weight']==.01)
    discussion = (f"At fixed rate weight, increasing K from 64 to 256 changes complete-file BPP from {k64['actual_bpp']:.3f} to {k256['actual_bpp']:.3f} "
                  f"and PSNR from {k64['mean_psnr']:.2f} to {k256['mean_psnr']:.2f} dB. "
                  f"At K=256, increasing the rate weight from 0 to 0.01 changes measured BPP from {zero['actual_bpp']:.3f} to {high['actual_bpp']:.3f} "
                  f"and PSNR from {zero['mean_psnr']:.2f} to {high['mean_psnr']:.2f} dB. "
                  "The table preserves all intermediate results, including non-monotonic effects; different codebook occupancy, finite training, and context predictability can affect actual rates.")
    replacements = {'GAINRANGE':f'{min(gains):.2f}--{max(gains):.2f}', 'EPOCH':str(selected['epoch']),
                    'JPEGROWS':jpeg_rows, 'RESTORATION':'\n'.join(rows), 'COMPRESSION':'\n'.join(codec_rows),
                    'CHECKPOINT':f"{base['checkpoint_bytes']/2**20:.2f}", 'BASE':base['run'],
                    'BASEPSNR':f"{base['mean_psnr']:.2f}", 'BASESSIM':f"{base['mean_ssim']:.4f}",
                    'BASEBPP':f"{base['actual_bpp']:.3f}", 'JPEG':tex(nearest['method']),
                    'JPEGBPP':f"{nearest['actual_bpp']:.3f}", 'JPEGPSNR':f"{nearest['mean_psnr']:.2f}",
                    'ABLATIONDISCUSSION':discussion}
    for key, value in replacements.items():
        content = content.replace('@@'+key+'@@', value)
    if '@@' in content:
        raise ValueError('Unfilled report template field')
    REPORT.mkdir(exist_ok=True)
    (REPORT/'Project_B_Report.tex').write_text(content)
    print('Wrote', REPORT/'Project_B_Report.tex')


if __name__=='__main__':
    build()
