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
    content = r'''\documentclass[10pt,conference,onecolumn,draftclsnofoot,letterpaper]{IEEEtran}
\usepackage{fontspec}\setmainfont{Times New Roman}\setmonofont{Courier New}
\usepackage{amsmath,amssymb,graphicx,booktabs,url}
\usepackage[hidelinks]{hyperref}
\urlstyle{same}
\title{JPEG Artifact Restoration and Evaluation of Rate--Distortion Vector Quantization}
\author{\IEEEauthorblockN{Aaron Emmanuel and George Mikhaiel}
\IEEEauthorblockA{University of Toronto\\ECE1512 Project B}}
\begin{document}
\maketitle
\pagestyle{plain}\thispagestyle{plain}
\begin{abstract}
We implement JPEG artifact restoration and a decodable learned image compression pipeline using the supplied ECE1512 teaching code. A residual convolutional network is trained on all 12,335 training patches in a source-image-disjoint partition. On 1,653 held-out patches, it improves PSNR over JPEG by @@GAINRANGE@@ dB at quality factors 10, 15, 20, 25, and 30. A single-scale vector-quantized codec is studied with six prespecified configurations, varying codebook size and rate weight. We distinguish estimated entropy, compressed latent payload, and complete-file bitrate, and verify reconstruction from stored integer indices. We additionally evaluate three official pretrained RDVQ checkpoints on 256 fixed test crops using actual saved bitstreams, same-image JPEG comparisons, and independent decoding. Training ablations use the teaching implementation; official-model inference uses the full released architecture. A controlled prefix-transmission experiment holds the official checkpoint fixed and distinguishes exact transmitted-index recovery from generated suffixes.
\end{abstract}
\section{Introduction and Related Work}
JPEG compression applies an $8\times8$ block discrete cosine transform, quantization, and lossless symbol coding. Coarse quantization removes information and can expose block boundaries, ringing near edges, and missing texture. A quality factor controls an encoder's quantization settings rather than specifying a fixed bitrate. Post-decoding restoration changes pixels but leaves the transmitted JPEG stream unchanged. Learned compression instead learns the representation that is stored. These two tasks answer different questions: restoration asks how much visual quality can be recovered from an existing bitstream, whereas compression asks which representation should be transmitted under a storage constraint. Their BPP values cannot be compared across our different crop protocols.

An analysis transform maps an image to compact latent features; quantization converts those features into discrete symbols; an entropy model assigns probabilities used by a lossless coder; and a synthesis transform reconstructs pixels from the decoded symbols. Quantization introduces distortion, while an inaccurate probability model wastes bits. Joint training must therefore address both reconstruction and the distribution of the transmitted representation. Our study connects those components through the four prescribed papers.

\subsection{Ball\'e et al.: Learned Transforms and a Factorized Prior}
Ball\'e et al.~\cite{balle} learn an analysis transform $g_a$, scalar quantizer, and synthesis transform $g_s$:
\begin{equation}
y=g_a(x),\qquad \widehat y=\mathrm{round}(y),\qquad
\widehat x=g_s(\widehat y).
\end{equation}
Three convolution/downsampling stages use generalized divisive normalization (GDN). For pre-normalization channel response $v_i$, the mechanism is
\begin{equation}
u_i=\frac{v_i}{\sqrt{\beta_i+\sum_j\gamma_{ij}v_j^2}}.
\end{equation}
Learned positive normalization parameters reduce dependencies between feature responses; the decoder uses an approximate inverse normalization. A factorized entropy model gives $p(\widehat y)=\prod_i p_i(\widehat y_i)$. Training replaces rounding with $\widetilde y=y+u$, $u_i\sim\mathcal U(-1/2,1/2)$, and optimizes
\begin{equation}
\mathcal L_{\mathrm B}=\mathrm{E}[-\log_2 p(\widetilde y)]
+\eta\,\mathrm{E}[d(x,g_s(\widetilde y))].
\end{equation}
Here $d$ is reconstruction distortion and $\eta$ weights fidelity. Noise enables useful gradients through the quantization surrogate; the entropy penalty encourages features that can be described with fewer bits. Arithmetic coding uses quantized features at deployment. Remaining latent dependencies limit the independent prior, motivating conditional models.

\subsection{Minnen et al.: Hyperprior Plus Causal Context}
Minnen et al.~\cite{minnen} combine a transmitted hyperlatent $\widehat z$ with already decoded main-latent context $\widehat y_{<i}$. Their entropy-parameter network predicts
\begin{equation}
(\mu_i,\sigma_i)=f\bigl(h_s(\widehat z),c(\widehat y_{<i})\bigr).
\end{equation}
The conditional probability of an integer symbol is Gaussian mass over its unit quantization bin:
\begin{equation}
p(\widehat y_i\mid\widehat z,\widehat y_{<i})=
\int_{\widehat y_i-1/2}^{\widehat y_i+1/2}
\mathcal N(t;\mu_i,\sigma_i^2)\,dt.
\end{equation}
The model minimizes $R_y+R_z+\eta D$, where
\begin{align}
R_y&=\mathrm{E}\!\left[-\sum_i\log_2p(\widehat y_i\mid\widehat z,\widehat y_{<i})\right],\\
R_z&=\mathrm{E}[-\log_2p(\widehat z)].
\end{align}
The hyperprior communicates image-specific information; causal neighbors supply complementary information without an extra side stream. Better predicted means and scales increase symbol likelihoods and can reduce main-stream rate, but side-information cost must also be counted. Sequential spatial conditioning slows decoding. This is an entropy-model innovation within a scalar-quantized codec, not a vector-codebook or classification model.

\subsection{ELIC: Uneven Groups and Parallel Spatial Context}
ELIC~\cite{elic} addresses the rate--latency tradeoff using residual bottleneck transforms and an uneven space--channel context model. The $M$ latent channels are divided into groups of sizes $16,16,32,64,M-128$. In each group $g$, checkerboard anchors $A$ are decoded before non-anchors $N$. Its dependency structure can be written schematically as
\begin{align}
p(\widehat y\mid\widehat z)=\prod_g\bigl[&p(\widehat y_A^{(g)}\mid\widehat z,\widehat y^{(<g)})\nonumber\\
&\cdot p(\widehat y_N^{(g)}\mid\widehat z,\widehat y^{(<g)},\widehat y_A^{(g)})\bigr].
\end{align}
Hyperprior and earlier groups condition both passes; anchors add spatial information for non-anchors. Symbols within a pass are processed in parallel. Small early groups provide context to larger later groups, reducing the number of sequential stages relative to densely autoregressive decoding. The objective remains $R_y+R_z+\eta D$ with learned conditional entropy parameters. Dependencies between groups and between the two passes remain; parallel decoding therefore does not mean independent symbols. ELIC improves coding efficiency and computational order rather than introducing vector quantization.

\subsection{RDVQ: A Differentiable Rate-to-Encoder Path}
RDVQ~\cite{rdvq} forms multi-scale latent vectors $y_i$, hard codeword indices $k_i$, and relaxed assignments
\begin{equation}
k_i=\arg\min_k\|y_i-e_k\|^2,\quad
p_{ik}=\frac{\exp(-\|y_i-e_k\|^2/\tau)}{\sum_j\exp(-\|y_i-e_j\|^2/\tau)}.
\end{equation}
Its masked Transformer predicts $q_\psi(k_i\mid k_{<i})$ in a dependency-aware order. The rate surrogate is cross-entropy:
\begin{equation}
R_{\rm soft}=\mathrm{E}_i\!\left[-\sum_k p_{ik}\log_2q_\psi(k\mid k_{<i})\right].
\end{equation}
Unlike hard argmin, $p_{ik}$ provides a rate gradient to the encoder. Reconstruction and coding still use hard codewords. The published loss is $\mathcal L_D+\lambda\mathcal L_R$, with
\begin{equation}
\mathcal L_D=\mathcal L_{\rm codebook}+\mathcal L_{\rm MSE}
+\mathcal L_{\rm LPIPS}+0.1\mathcal L_{\rm GAN}.
\end{equation}
Codebook loss aligns latent vectors and embeddings; MSE measures pixel fidelity, LPIPS compares perceptual features, and adversarial training encourages realistic appearance. Perceptual realism need not preserve exact source detail. Staged training freezes the codebook for joint rate--distortion fine-tuning. Our teaching model omits the multi-scale Transformer and perceptual objectives; its training experiments do not reproduce the published architecture or benchmark performance. The official architecture is separately evaluated with frozen author-provided weights in Section~\ref{sec:official}.

\subsection{What This Study Tests}
The reviewed methods are complete learned-compression frameworks; their transforms and probability models have different roles. Our residual CNN is a restoration model, and PSNR/SSIM are assessment metrics. We do not present established codebook-size changes, rate weighting, or context coding as new inventions. The contribution of this coursework is an implemented, decodable teaching baseline and a controlled measurement of these design choices on the declared dataset. An improvement on these crops does not establish a new state-of-the-art codec.

\section{Data and Evaluation Protocol}
The notebook-specified ADPPatches archive contains 15,768 PNG patches. Original split folders share source-image names after removing patch counters and crop suffixes. We therefore group all patches from the same named source image together, then partition 98 groups with seed 1512: 78/10/10 groups yield 12,335/1,780/1,653 train/validation/test patches. No duplicate image bytes are accepted by the preparation script. This grouping rule is based on filenames, not an independently verified biological identity annotation. The dataset URL, archive checksum, and exact path manifests are provided~\cite{data}.

All methods use RGB values in $[0,1]$. PSNR is computed per image and averaged, rather than taking the logarithm of a dataset-averaged error. RGB SSIM uses an $11\times11$ Gaussian window, $\sigma=1.5$, population moments, reflection padding, and full-map averaging. For image $i$, $\mathrm{MSE}_i$ averages squared error over all RGB pixels and $\mathrm{PSNR}_i=10\log_{10}(1/\max(\mathrm{MSE}_i,\epsilon))$. The restoration exercise uses $\epsilon=10^{-10}$; compression uses $10^{-12}$. This affects identical-image checks rather than the reported lossy reconstructions. Local SSIM is
\begin{equation}
\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)},
\end{equation}
with $C_1=0.01^2$, $C_2=0.03^2$, and Gaussian-weighted population moments. Channel and spatial scores are averaged per image. Our implementations are checked against analytic examples and an independent TorchMetrics reference. JPEG uses Pillow with 4:4:4 subsampling and optimization disabled. No held-out image is used for warmup, codebook initialization, context fitting, or checkpoint selection. Repeated patches from one source are correlated; filename grouping reduces this particular leakage risk but does not prove patient-level independence. Compression uses a fixed smaller sample for computational feasibility, so its sample size is deliberately distinguished from the full restoration evaluation. Different experiment crop sizes are stated below; comparisons within each task use identical crops.

\subsection{Figure Provenance and Identifier Meaning}
All experimental plots and image panels in this report are generated by our scripts from the recorded evaluations, rather than borrowed from the reviewed papers. Restoration example numbers index the lexicographically sorted test filenames. Compression ``image 0'' and ``image 1'' index the seed-1512 sampled test list in \texttt{protocol.json}; they are not pathology class IDs. No classification labels or class predictions are used in the restoration/compression losses or evaluation. The original filename stems identify source files for grouping, not verified diagnostic categories. Table~\ref{tab:examples} makes the displayed examples traceable, and \texttt{report/figure\_sources.json} records figure-to-file and script mappings.
\begin{table}[t]
\caption{Exact source patches for the displayed reconstruction examples. All paths are relative to the prepared dataset root.}
\centering\scriptsize
\begin{tabular}{lp{.65\columnwidth}}\toprule
Example & Source path\\\midrule
Restoration 000 & \path{test/000001_114.png_crop_56.png}\\
Restoration 001 & \path{test/000002_BC38_R04.png_crop_285.png}\\
Compression image 0 & \path{test/003121_P2.png_crop_99.png}\\
Compression image 1 & \path{test/009111_BC38_R04.png_crop_189.png}\\\bottomrule
\end{tabular}\label{tab:examples}
\end{table}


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
\centering\includegraphics[width=.57\columnwidth]{../runs/restoration_full/test_evaluation/quality_curves.png}
\caption{Held-out restoration results at the required JPEG quality factors.}
\end{figure}
\begin{figure}[t]
\centering\includegraphics[width=.57\columnwidth]{../runs/restoration_full/test_evaluation/examples/comparison_000_q10.png}
\caption{A fixed test example at Q10: original, JPEG, and CNN reconstruction, with aligned center detail. Source: our held-out ADPPatches evaluation; exact patch in Table~\ref{tab:examples}.}\label{fig:restore10}
\end{figure}
The test gains range from @@GAINRANGE@@ dB. The gain is 2.42 dB at Q10 and 2.04 dB at Q30, while unseen qualities Q15 and Q25 gain 2.44 and 2.19 dB. This demonstrates interpolation across the trained degradation levels on this dataset. Figure~\ref{fig:restore10} shows reduced block boundaries and smoother transitions after restoration, although some fine texture remains softer than the original. The residual network can learn contextual corrections to quantization errors but cannot uniquely recover information discarded by JPEG. Aggregate SSIM and representative examples should therefore be considered together. This experiment does not establish generalization beyond this dataset or provide uncertainty across random seeds.

\begin{figure}[t]
\centering\includegraphics[width=.57\columnwidth]{../runs/restoration_full/test_evaluation/examples/comparison_001_q25.png}
\caption{A second fixed test patch at unseen quality Q25, with the same original/JPEG/CNN ordering and aligned detail. Source: our evaluation; exact patch in Table~\ref{tab:examples}.}\label{fig:restore25}
\end{figure}
Figure~\ref{fig:restore25} provides a second image and an intermediate quality rather than selecting only the most severe compression case. At Q25, the aggregate SSIM increases from 0.8646 to 0.9081; at Q10 it increases from 0.7807 to 0.8478. These changes are consistent with the PSNR improvements, but neither scalar metric guarantees preservation of every narrow structure. The qualitative panels should be inspected for softened boundaries and lost local variation as well as suppression of JPEG artifacts. Only the transmitted JPEG bytes define the reported BPP: the restoration network is shared processing at the receiver and does not retroactively reduce that file size.

\section{Learned Compression Method}
\subsection{Course Scope and Relation to RDVQ}
We implement the course-provided simplified RDVQ pipeline. The Project B lecture explicitly introduces a simplified rate objective, and the supplied starter defines the single-scale CNN, categorical prior, quantizer interface, and file codec~\cite{course}. The completed exercises supply the differentiable assignments and quality metrics. Table~\ref{tab:scope} distinguishes this course implementation from the published system~\cite{rdvq}. The latter is evaluated with official pretrained weights in Section~\ref{sec:official}; the following training and ablation descriptions concern the teaching model.
\begin{table}[t]
\caption{Published RDVQ and the course-provided implementation.}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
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

Reported actual BPP is $8\times\text{complete file bytes}/(HW)$ for both methods, including headers. Latent-only and estimated BPP are reported separately. The shared checkpoint and context-table bytes are excluded from per-image rate, consistent with an amortized shared-model assumption, but checkpoint sizes are supplied. The baseline shared checkpoint is 1.26 MiB. A one-image deployment would need to account for that additional transfer cost. For $n$ images of equal size, including a shared decoder of $S$ bytes adds $8S/(nHW)$ BPP to the amortized rate. For the baseline checkpoint and a single $64\times64$ image this contribution is about 2,577 BPP, overwhelming the per-image payload. Even though shared model distribution is conventional in learned-codec comparisons, this example makes the assumption material for small collections.

The fitted arithmetic context probabilities are stored in the shared checkpoint. A header and model fingerprint allow the decoder to interpret an individual stream, but they do not replace its neural weights or codebook. We check both index recovery and agreement of the reconstructed output with hard inference. All 1,536 test streams across six configurations pass round-trip reconstruction checks, and each configuration is also checked after loading a decoder independently. These checks establish implementation consistency, not generalization quality.

\section{Compression Evaluation and Ablations}
Two factors are varied independently: $K=64,128,256$ at $\lambda=10^{-4}$, and $\lambda=0,10^{-4},10^{-3},10^{-2}$ at $K=256$. The shared baseline produces six distinct runs. The capacity hypothesis is that more codewords can represent more local patterns, at the cost of additional index uncertainty and shared parameters. The rate-weight hypothesis is that a stronger cost for unpredictable indices can reduce storage while increasing reconstruction error. Neither hypothesis guarantees a monotonic outcome after finite optimization; we evaluate hard-decoded quality and measured bytes rather than treating either training surrogate as proof. Dataset paths, crop size, seed, optimizer, warmup, temperature policy, and training budget are fixed. Context tables are fitted only to training images. All grid settings are fixed before test evaluation. Every tested DNN stream is decoded and its reconstruction checked against hard inference; mismatching checkpoints are rejected by the codec.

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
\centering\includegraphics[width=.57\columnwidth]{../runs/compression_study/k256_lambda0.0001/test_comparison/decoded_image_comparison.png}
\caption{Reconstruction from a saved compressed file. JPEG Q10 is a qualitative reference at its own rate, not a matched-bitrate comparison.}
\end{figure}
The baseline yields 32.31 dB, SSIM 0.9262, and 1.523 complete-file BPP. The closest measured JPEG point is JPEG Q1 at 1.510 BPP and 20.78 dB. These rates differ, so this nearest point alone does not establish superiority at equal rate. The complete JPEG curve is provided, and estimated entropy must not be substituted for actual file size.

\begin{table}[t]
\caption{Measured JPEG reference points on exactly the same 256 compression-test crops. Rates include the complete JPEG file.}
\centering\small\begin{tabular}{lrrr}\toprule
Method & BPP & PSNR (dB) & SSIM\\\midrule
JPEG Q1 & 1.510 & 20.78 & 0.5633 \\
JPEG Q5 & 1.608 & 23.94 & 0.6928 \\
JPEG Q10 & 1.782 & 26.53 & 0.7790 \\
JPEG Q15 & 1.939 & 28.07 & 0.8202 \\
JPEG Q20 & 2.081 & 29.19 & 0.8457 \\
JPEG Q25 & 2.216 & 30.00 & 0.8631 \\
JPEG Q30 & 2.339 & 30.55 & 0.8757 \\
JPEG Q50 & 2.754 & 32.18 & 0.9056 \\
JPEG Q70 & 3.294 & 33.84 & 0.9280 \\
JPEG Q90 & 5.098 & 37.23 & 0.9612 \\
\bottomrule\end{tabular}\label{tab:jpeg}
\end{table}
\begin{figure*}[t]
\centering\includegraphics[width=.93\textwidth]{figures/full_rate_distortion.png}
\caption{Full measured reference range for PSNR and SSIM, including JPEG's higher-rate points. Each square is one learned configuration; unlike the zoomed view, this figure shows where JPEG reaches higher absolute reconstruction quality.}\label{fig:full}
\end{figure*}
At fixed rate weight, increasing K from 64 to 256 changes complete-file BPP from 1.245 to 1.523 and PSNR from 31.40 to 32.31 dB. At K=256, increasing the rate weight from 0 to 0.01 changes measured BPP from 1.526 to 1.141 and PSNR from 32.43 to 31.24 dB. The table preserves all intermediate results, including non-monotonic effects; different codebook occupancy, finite training, and context predictability can affect actual rates.

\begin{figure*}[t]
\centering\includegraphics[width=.93\textwidth]{figures/codebook_examples.png}
\caption{Codebook-size ablation at fixed $\lambda=10^{-4}$ on the first two test examples. Labels are per-image complete-file BPP and PSNR from the actual decoded stream; the originals are identical across runs. Image numbers are sampled-list indices, not class IDs (Table~\ref{tab:examples}). Source: our decoded streams and per-image CSVs.}\label{fig:k}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=.98\textwidth]{figures/rate_weight_examples.png}
\caption{Rate-weight ablation at fixed $K=256$ on the same two examples. Fine differences must be interpreted alongside the aggregate metrics; the figure does not claim each pixel improves monotonically. Source: our decoded streams and per-image CSVs; patch IDs are defined in Table~\ref{tab:examples}.}\label{fig:lambda}
\end{figure*}
\subsection{Interpreting the Controlled Ablations}
Increasing K from 64 to 256 raises PSNR by 0.91 dB and SSIM by 0.0122, while complete-file BPP increases by 0.277. The K128 point lies between these endpoints. Larger codebooks offer more reconstruction vectors but also more symbol choices to describe, so improved fidelity has a measured storage cost. Codebook size also changes the shared parameter count and initialization problem; it is a capacity intervention, not a guarantee of equal optimization difficulty. Figure~\ref{fig:k} shows the corresponding decoded images on two fixed examples without changing the test crop.

Increasing the rate weight from zero to 0.01 reduces complete-file rate by approximately 25.2\%, with a 1.19 dB PSNR reduction and 0.0140 SSIM reduction. At 0.001, PSNR remains close to the 0.0001 baseline while BPP falls from 1.523 to 1.428. These measured operating points demonstrate a tradeoff, but one seed and finite optimization cannot establish the best achievable frontier. The zero-weight run has slightly higher PSNR and slightly lower SSIM than the baseline, illustrating that these two metrics need not rank every configuration identically. Figure~\ref{fig:lambda} provides reconstruction evidence for the full rate-weight family.

\subsection{Fairness and Rate Accounting}
The baseline's 32.31 dB exceeds JPEG Q50's roughly 32.18 dB at substantially lower complete-file rate, but this is a comparison between measured operating points, not a matched-rate interpolation or a published benchmark claim. Table~\ref{tab:jpeg} and Figure~\ref{fig:full} preserve all tested JPEG settings so that the nearest low-rate point alone cannot dominate interpretation. JPEG reaches higher absolute quality as its file size increases. We do not report BD-rate because the measured ranges and small-image header floor make such a summary difficult to interpret reliably.

For the baseline, the estimated rate is 1.934 BPP, arithmetic payload rate is 1.211 BPP, and full-file rate is 1.523 BPP. The factorized prior estimates independent symbol costs, whereas the actual context model exploits neighboring symbols; coding overhead then adds bytes back. The roughly 0.312 BPP difference between payload and full stream is important on a $64\times64$ crop. JPEG is also charged for its complete file, including tables and headers. This is a fair accounting rule for the tested inputs, but it is not evidence that the same advantage persists on full-resolution images.

A reconstruction that appears smoother is not automatically more faithful: subtle tissue detail can be removed together with compression artifacts. Higher PSNR or SSIM measures agreement under those particular metrics, not diagnostic validity. Likewise, a lower estimated rate can reflect a better prior or different assignments without guaranteeing a smaller coded file. Our interpretation therefore requires the measured file rate, both quality metrics, and aligned reconstructions together. We do not claim that artifact suppression restores ground-truth diagnostic information, that a larger K is universally preferable, or that these limited ablations isolate every cause of the observed changes.

\section{Limitations and Reproducibility}
The teaching codec omits the published RDVQ multi-scale autoregressive model and its complete training and perceptual objectives; its results must be described as a simplified mechanism study. Single-seed, limited-budget ablations cannot establish benchmark competitiveness or uncertainty. Small crops amplify file-header overhead. A factorized training prior and a separately fitted context coder can produce different estimated and measured rate trends. Full-file rates and checkpoint sizes should therefore be interpreted jointly.

The accompanying code contains source-disjoint manifests, dataset checksum, configurations, seeds, selected checkpoints, training histories, independent metric checks, actual bitstreams, and plotting scripts. Restore results can be regenerated with \texttt{run\_restoration.py} and \texttt{evaluate\_restoration.py}; compression with the separate train/evaluate actions of \texttt{run\_compression.py}. The dataset source is available at \url{https://huggingface.co/datasets/LeonYe/ADPPatches}. The accompanying README explains installation and execution. Code, configurations, results, checkpoints, and auxiliary figures are available at \url{https://github.com/AaronEmmanuel-UofT/ECE1512-Project-B}. The repository is publicly accessible. Dataset images are available from the recorded public source; the download script verifies the archive checksum. The archive checksum and grouping manifest allow the original partition to be reconstructed.

\section{Conclusion}
On this held-out source-group partition, residual JPEG restoration improves PSNR and SSIM across all five required qualities without changing the input bitrate. The learned compression study demonstrates integer-codebook transmission, differentiable rate-aware training, and a measurable capacity/rate tradeoff in six controlled configurations. Complete-file measurement and successful independent decoding support the validity of the reported implementation. The added frozen-weight evaluation exercises the official released architecture and real entropy coder, with exact index recovery for all 768 full-transmission files. A controlled 12/20/28-slice experiment additionally measures the cost of replacing transmitted detail with generated indices. It complements the controlled teaching ablations without claiming to reproduce the authors' full training or benchmark performance. Shared-model cost, domain shift, and different operating ranges limit comparisons.

\begin{thebibliography}{6}
\bibitem{balle} J. Ball\'e, V. Laparra, and E. P. Simoncelli, ``End-to-end optimized image compression,'' ICLR, 2017, arXiv:1611.01704 (2016 preprint).
\bibitem{minnen} D. Minnen, J. Ball\'e, and G. Toderici, ``Joint autoregressive and hierarchical priors for learned image compression,'' NeurIPS, 2018, arXiv:1809.02736.
\bibitem{elic} D. He et al., ``ELIC: Efficient learned image compression with unevenly grouped space-channel contextual adaptive coding,'' CVPR, 2022, pp. 5718--5727, arXiv:2203.10886.
\bibitem{rdvq} S. Jiang et al., ``Differentiable vector quantization for rate-distortion optimization of generative image compression,'' CVPR, 2026, pp. 14440--14450, arXiv:2604.10546.
\bibitem{course} L. Ye, ``ECE1512 Project B: From DNN image restoration to learned image compression,'' course lecture slides, November 2026, slides 11--13, and accompanying Project B starter code.
\bibitem{data} L. Ye, ``ADPPatches,'' public course dataset, Hugging Face, \url{https://huggingface.co/datasets/LeonYe/ADPPatches}, accessed November 30, 2026.
\end{thebibliography}
\end{document}
'''
    from build_rdvq_architecture import build as build_architecture
    build_architecture()
    from build_official_figures import build as build_official
    official = build_official().replace(r'\section{Official Pretrained RDVQ Evaluation}', r'\section{Official Pretrained RDVQ Evaluation}\label{sec:official}')
    from build_slice_figures import build as build_slices
    official += build_slices()
    content = content.replace(r'\section{Limitations and Reproducibility}', official + r'\section{Limitations and Reproducibility}')
    content = content.replace(r'\begin{thebibliography}{6}', r'\begin{thebibliography}{7}').replace(r'\end{thebibliography}', r"\bibitem{rdvqcode} CVL-UESTC, ``Official RDVQ source and pretrained weights,'' \url{https://github.com/CVL-UESTC/RDVQ} and \url{https://huggingface.co/CVLUESTC/RDVQ}, pinned revision recorded in the accompanying protocol." + '\n' + r'\end{thebibliography}')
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
