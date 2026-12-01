"""Render official pretrained evaluation directly from complete saved measurements."""

from pathlib import Path
import csv, json, statistics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/official_rdvq"


def build():
    entries = json.loads((RUN / "checkpoint_manifest.json").read_text())
    groups = []
    for entry in entries:
        folder = RUN / Path(entry["filename"]).stem
        rows = list(csv.DictReader((folder / "per_image.csv").open()))
        assert len(rows) == 256
        assert all(
            x["indices_exact"] == "True" and x["decode_without_encoder_state"] == "True"
            for x in rows
        )
        assert json.loads((folder / "fresh_decoder.json").read_text())[
            "float_reconstruction_exact"
        ]
        groups.append((entry, folder, rows))
    teacher = json.loads((RUN / "teaching_baseline/summary.json").read_text())[0]
    jpeg = json.loads((RUN / "jpeg/summary.json").read_text())
    assert len(jpeg) == 13 and all(x["images"] == 256 for x in jpeg)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, label in zip(
        axes, ["mean_psnr", "mean_ssim"], ["PSNR (dB)", "RGB SSIM"]
    ):
        ax.plot(
            [x["actual_bpp"] for x in jpeg],
            [x[key] for x in jpeg],
            "o-",
            label="JPEG (13 qualities)",
            markersize=3,
            color="0.4",
        )
        official = [
            json.loads((f / "summary.json").read_text())[0] for _, f, _ in groups
        ]
        ax.plot(
            [x["actual_bpp"] for x in official],
            [x[key] for x in official],
            "s--",
            label="Official pretrained RDVQ",
            markersize=5,
        )
        ax.scatter(
            [teacher["actual_bpp"]],
            [teacher[key]],
            marker="^",
            label="Frozen teaching baseline",
            color="tab:orange",
        )
        ax.set_xscale("log")
        ax.set_xlabel("Complete-file bits per pixel (log scale)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "report/official_rdvq_rd.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
    for i in range(2):
        folders = [None, RUN / "jpeg"] + [f for _, f, _ in groups]
        for j, folder in enumerate(folders):
            ax = axes[i, j]
            if j == 0:
                image = Image.open(groups[0][1] / f"image_{i}_original.png")
                title = f"Source {i}: center 256 crop"
            elif j == 1:
                image = Image.open(folder / f"image_{i}_q1.jpg")
                row = next(
                    x
                    for x in csv.DictReader((folder / "per_image.csv").open())
                    if int(x["image"]) == i and int(x["quality"]) == 1
                )
                title = f"JPEG Q1\n{float(row['actual_bpp']):.3f} bpp; {float(row['psnr']):.2f} dB"
            else:
                image = Image.open(folder / f"image_{i}_decoded.png")
                row = groups[j - 2][2][i]
                lam = groups[j - 2][0]["filename"].split("_")[1]
                title = f"RDVQ lambda={lam}\n{float(row['actual_bpp']):.3f} bpp; {float(row['psnr']):.2f} dB"
            ax.imshow(image)
            ax.set_title(title, fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "report/official_rdvq_examples.png", dpi=200)
    plt.close(fig)
    table = []
    summary = []
    for e, f, rows in groups:
        a = json.loads((f / "summary.json").read_text())[0]
        summary.append(a)
        lam = e["filename"].split("_")[1]
        tau = e["filename"].removesuffix(".pt").split("_")[-1]
        payload = statistics.mean(float(x["payload_bpp"]) for x in rows)
        estimate = statistics.mean(float(x["estimated_bpp"]) for x in rows)
        table.append(
            f"{lam} / {tau} & {a['actual_bpp']:.4f} & {payload:.4f} & {estimate:.4f} & {a['mean_psnr']:.2f} & {a['mean_ssim']:.4f} "
            + r"\\"
        )
    text = r"""\section{Official Pretrained RDVQ Evaluation}
To evaluate the official released architecture in addition to the course mechanism study, we run the authors' frozen pretrained RDVQ checkpoints~\cite{rdvq,rdvqcode}. This is an inference reproduction; we do not repeat the authors' staged training. We pin upstream commit \path{a2744eedd803d9e20b55b4b0c935ec211a07d184} and verify all three weight files against their recorded SHA256 hashes. A three-line compatibility patch replaces hard-coded CUDA tensor allocations with the corresponding tensor device. It changes no learned weights, layers, coding equations, or inference settings. Each checkpoint loads strictly with 251,844,675 parameters.

\subsection{Signal flow and technical contribution}
Figure~\ref{fig:rdvqarchitecture} separates deployed coding from the training-only rate branch. The evaluated source uses residual CNN blocks, six spatial downsampling stages, and channel multipliers $128[1,1,2,2,4,4,4]$. Three coarse-to-fine feature maps are projected from 256 channels to 32-dimensional codebook vectors by $1\times1$ convolutions. Lookup and inverse projections restore the latent maps; the decoder adds their features at corresponding resolutions, then upsamples to RGB. Attention is disabled in the tokenizer. These details follow the pinned released configuration, including its default \texttt{enc\_residual=False}; we do not assume every optional paper setting is active~\cite{rdvqcode}.

The learned normalized codebook supplies discrete vectors, while the Transformer predicts how expensive their indices are to transmit. Its $32\rightarrow768$ input projection and 12 masked layers produce a categorical distribution over 4,096 entries. A dependency order groups tokens into $4+8+16=28$ slices, proceeding from coarse to fine. The mask excludes current and future slices, so the decoder can rebuild the encoder's probabilities from already recovered history. The rANS engine turns these probabilities and hard indices into bytes; a likely index requires fewer bits. The Transformer is therefore a probability model, not itself the lossless byte coder~\cite{rdvqcode}.

The training distinction is crucial: hard lookup preserves the deployed codeword path, while a soft distribution over codewords lets cross-entropy rate feedback update the encoder. Without that path, an entropy model can learn the existing indices but cannot directly teach the encoder to choose more compressible features. Codebook freezing during joint tuning stabilizes the representation. At inference the relaxed branch is removed~\cite{rdvq}.

Relative to Ball\'e's factorized scalar prior, RDVQ quantizes vectors and predicts categorical code indices. Minnen's hyperprior and causal spatial model improve conditional coding of scalar latents; RDVQ conditions multiscale index slices with a masked Transformer. ELIC accelerates scalar-latent decoding through grouped channel/spatial context; RDVQ uses a coarse-to-fine token order and also supports prefix-based index completion. Its central contribution is the differentiable rate-to-encoder connection for VQ, coupled with this entropy model, rather than codebook lookup alone~\cite{balle,minnen,elic,rdvq}.

\begin{figure*}[t]\centering\includegraphics[width=.94\textwidth]{rdvq_architecture.pdf}
\caption{RDVQ signal flow, redrawn for this report from Jiang et al., Fig.~2 and Sec.~3~\cite{rdvq}, with implementation details checked against the pinned official code~\cite{rdvqcode}. The dashed path is training-only. The lower path either recovers all indices (28 slices) or decodes a prefix and generates omitted indices; generated suffixes are not losslessly recovered.}\label{fig:rdvqarchitecture}
\end{figure*}

\subsection{Architecture, protocol, and actual decoding}
The official model has three latent scales with downsampling factors 64, 32, and 16; a shared 4,096-entry, 32-dimensional codebook; and a 12-layer, 768-dimensional masked autoregressive Transformer. A $256\times256$ image yields $4\times4$, $8\times8$, and $16\times16$ latent grids, totaling 336 integer indices. The primary three-checkpoint comparison transmits all 28 slices; no omitted-slice generation is used in that comparison. The authors' top-$k$ tensor-rANS coder uses $k=1024$ and 16-bit CDF precision. The decoder reads the saved RDVQBN3 container and uses the shared model and stored dimensions. It receives no encoder activations, logits, CDFs, original pixels, or original index array.

All 256 previously fixed compression-test paths are retained in their saved order. Each original $272\times272$ patch is center-cropped to $256\times256$ without resizing. SHA256 hashes identify the source files. JPEG uses these identical crops, RGB 4:4:4, and qualities 1, 2, 3, 5, 10, 15, 20, 25, 30, 50, 70, 90, and 95. PSNR and SSIM use the same definitions as earlier sections and are averaged per image. The frozen teaching baseline is additionally evaluated on these crops without retraining. This protocol is separate from the earlier $64\times64$ controlled ablations; scores from different crop sizes are not combined.

Complete-file BPP counts the actual stored bytes, including the 21-byte RDVQ container overhead. Payload BPP excludes this header, and estimated BPP is the authors' probability-based rate before byte coding. The shared pretrained checkpoint (approximately 1.008 GB per operating point) is excluded from per-image BPP and is required at both endpoints. Its deployment cost is substantially larger than that of the teaching model.

\begin{table}[t]\centering\scriptsize
\caption{Official pretrained RDVQ: means over the same 256 center crops. Checkpoint names specify $\lambda/\tau$; all indices are transmitted.}\label{tab:official}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{rrrrrr}\toprule
$\lambda/\tau$ & File BPP & Payload & Estimate & PSNR & SSIM\\\midrule
@@ROWS@@
\bottomrule\end{tabular}\end{table}

\begin{figure*}[t]\centering\includegraphics[width=.95\textwidth]{official_rdvq_rd.png}
\caption{Identical-image comparison on 256 center crops. Every point uses complete-file BPP. Dashed segments connect the three official checkpoints as a visual guide; both $\lambda$ and temperature differ, so this is not a controlled rate-weight ablation. The teaching point is a separate frozen model.}\label{fig:officialrd}\end{figure*}

\subsection{Results and interpretation}
@@DISCUSSION@@
Every one of the 768 full-transmission official bitstreams decodes to exactly the original 336 integer indices. Additional fresh-process decoders, one per checkpoint, reproduce the saved floating-point reconstruction exactly using only the file and shared checkpoint. These checks distinguish actual decodability from an encoder-side reconstruction or an entropy-only estimate. Saved per-image measurements, streams, checkpoint manifests, and independent-decoder receipts accompany the code.

\begin{figure*}[t]\centering\includegraphics[width=.98\textwidth]{official_rdvq_examples.png}
\caption{Fixed test examples 0 and 1 from the previously recorded compression-test order: \protect\path{003121_P2.png_crop_99.png} and \protect\path{009111_BC38_R04.png_crop_189.png}. Images are the center 256 crops of those sources. Each reconstruction reports its own file BPP and PSNR; these are not equal-rate examples. All are generated by the submitted evaluation, with the source paths and hashes recorded in the protocol.}\label{fig:officialexamples}\end{figure*}

"""
    low, _, high = summary
    q1 = jpeg[0]
    discussion = (
        f"The official checkpoints span {min(x['actual_bpp'] for x in summary):.4f}--{max(x['actual_bpp'] for x in summary):.4f} complete-file BPP and {min(x['mean_psnr'] for x in summary):.2f}--{max(x['mean_psnr'] for x in summary):.2f} dB (Table~\\ref{{tab:official}}). "
        f"JPEG Q1 yields {q1['actual_bpp']:.4f} BPP, {q1['mean_psnr']:.2f} dB, and {q1['mean_ssim']:.4f} SSIM. "
        f"The frozen teaching baseline yields {teacher['actual_bpp']:.4f} BPP, {teacher['mean_psnr']:.2f} dB, and {teacher['mean_ssim']:.4f} SSIM on these same crops. "
        "Figure~\\ref{fig:officialrd} preserves the measured operating ranges. We do not claim a matched-rate advantage or extrapolate BD-rate across disjoint ranges. The authors' generative/perceptual objectives and their pretraining domain differ from pixel-MSE training on pathology patches; visually plausible texture can lose diagnostically relevant detail. These measurements establish the frozen model's behavior on this dataset, rather than reproducing its published benchmark scores. Checkpoint selection changes temperature as well as rate weight, so the controlled ablations remain those of the teaching model."
    )
    text = text.replace("@@ROWS@@", "\n".join(table)).replace(
        "@@DISCUSSION@@", discussion
    )
    (ROOT / "report/official_evaluation.tex").write_text(text.rstrip() + "\n")
    (RUN / "aggregate_summary.json").write_text(
        json.dumps(dict(official=summary, teaching=teacher, jpeg=jpeg), indent=2) + "\n"
    )
    return text


if __name__ == "__main__":
    build()
