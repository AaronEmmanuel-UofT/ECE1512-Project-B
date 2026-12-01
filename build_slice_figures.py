"""Build the controlled official-model slice ablation from saved bitstreams' metrics."""

from pathlib import Path
import csv, json, statistics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/official_rdvq/slice_ablation"


def build():
    protocol = json.loads((RUN / "protocol.json").read_text())
    groups = []
    summary = []
    for n in protocol["slices"]:
        folder = RUN / f"slices_{n}" if n < 28 else ROOT / protocol["baseline"]
        rows = list(csv.DictReader((folder / "per_image.csv").open()))
        assert len(rows) == 256
        assert [int(x["image"]) for x in rows] == list(range(256))
        if n < 28:
            assert all(x["transmitted_indices_exact"] == "True" for x in rows)
            assert json.loads((folder / "fresh_decoder.json").read_text())[
                "float_reconstruction_exact"
            ]
            transmitted = int(rows[0]["transmitted_tokens"])
            generated = 336 - transmitted
            matched = sum(int(x["generated_matching_original"]) for x in rows) / (
                generated * 256
            )
        else:
            transmitted = 336
            generated = 0
            matched = None
        a = dict(
            slices=n,
            images=256,
            transmitted_tokens=transmitted,
            generated_tokens=generated,
            actual_bpp=statistics.mean(float(x["actual_bpp"]) for x in rows),
            mean_psnr=statistics.mean(float(x["psnr"]) for x in rows),
            mean_ssim=statistics.mean(float(x["ssim"]) for x in rows),
            generated_match_fraction=matched,
        )
        summary.append(a)
        groups.append((n, folder, rows))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.65))
    for ax, key, label in zip(
        axes, ["mean_psnr", "mean_ssim"], ["PSNR (dB)", "RGB SSIM"]
    ):
        ax.plot([x["actual_bpp"] for x in summary], [x[key] for x in summary], "o-")
        for x in summary:
            ax.annotate(
                f"{x['slices']} slices",
                (x["actual_bpp"], x[key]),
                xytext=(-4, 5) if x["slices"] == 28 else (3, 5),
                ha="right" if x["slices"] == 28 else "left",
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_xlabel("Complete-file bits per pixel")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.margins(x=0.18, y=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "report/official_slice_rd.png", dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.0))
    for i in range(2):
        axes[i, 0].imshow(Image.open(groups[0][1] / f"image_{i}_original.png"))
        axes[i, 0].set_title(f"Source {i}", fontsize=8)
        axes[i, 0].axis("off")
        for j, (n, folder, rows) in enumerate(groups, 1):
            a = rows[i]
            axes[i, j].imshow(Image.open(folder / f"image_{i}_decoded.png"))
            axes[i, j].set_title(
                f"{n} slices: {float(a['actual_bpp']):.4f} bpp\n{float(a['psnr']):.2f} dB; SSIM {float(a['ssim']):.3f}",
                fontsize=7,
            )
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "report/official_slice_examples.png", dpi=220)
    plt.close(fig)
    table = "\n".join(
        f"{a['slices']} & {a['transmitted_tokens']} & {a['generated_tokens']} & {a['actual_bpp']:.4f} & {a['mean_psnr']:.2f} & {a['mean_ssim']:.4f} "
        + r"\\"
        for a in summary
    )
    text = r"""\subsection{Controlled official-model ablation: transmitted slices}
We hold the official $\lambda=4.8$, $\tau=0.1$ checkpoint, all 256 test crops, metrics, entropy coder, and decoder settings fixed, varying only the transmitted prefix from 12 to 20 to 28 slices. The existing 28-slice measurements are reused unchanged. Prefix decoding uses the authors' greedy completion option (\texttt{sample\_logits=False}); stochastic sampling is disabled throughout, and at 28 slices there is no suffix to generate. No weights are retrained or selected using test results.

\begin{table}[t]\centering\small
\caption{Controlled official RDVQ prefix transmission on 256 crops. ``Sent'' and ``generated'' count indices per image.}\label{tab:slices}
\begin{tabular}{rrrrrr}\toprule
Slices & Sent & Generated & File BPP & PSNR & SSIM\\\midrule
@@TABLE@@
\bottomrule\end{tabular}\end{table}

@@DISCUSSION@@

For every new file, decoded transmitted indices match the encoder exactly: 80 indices per image at 12 slices and 208 at 20 slices. The remaining 256 or 128 indices are generated from decoder-side context, not recovered from bytes. Across images, only @@MATCH12@@\% and @@MATCH20@@\% of generated suffix indices happen to equal their original encoder indices. Exact prefix recovery therefore does not imply exact full-latent recovery or preservation of tissue details. Both reduced-prefix settings pass an additional fresh-process floating-reconstruction check.

\begin{figure*}[t]\centering\includegraphics[width=.90\textwidth]{official_slice_rd.png}
\caption{Official-model controlled ablation: one frozen checkpoint, identical images, and fixed greedy completion; only transmitted-slice count changes. Points use actual file sizes.}\label{fig:slicerd}\end{figure*}
\begin{figure*}[t]\centering\includegraphics[width=.94\textwidth]{official_slice_examples.png}
\caption{Same fixed examples 0 and 1 as Fig.~\ref{fig:officialexamples}, at 12, 20, and 28 transmitted slices. Each panel reports its own rate and fidelity. Missing indices are generated, so plausible cell-like texture is not evidence of accurate recovery. These are our decoded files, not figures from the original paper.}\label{fig:sliceexamples}\end{figure*}
"""
    a, c = summary[0], summary[-1]
    discussion = f"Sending all 28 rather than 12 slices changes mean file BPP from {a['actual_bpp']:.4f} to {c['actual_bpp']:.4f}, PSNR from {a['mean_psnr']:.2f} to {c['mean_psnr']:.2f} dB, and SSIM from {a['mean_ssim']:.4f} to {c['mean_ssim']:.4f} (Table~\\ref{{tab:slices}}). Figure~\\ref{{fig:slicerd}} retains the intermediate point; Fig.~\\ref{{fig:sliceexamples}} shows the corresponding reconstructions. This isolates test-time transmission control from checkpoint training. Lower-rate generation can alter structures rather than merely smooth them, and lower bitrate alone is not evidence of better pathology fidelity. The 21-byte header alone contributes 0.00256 BPP, which is material at these rates."
    text = (
        text.replace("@@TABLE@@", table)
        .replace("@@DISCUSSION@@", discussion)
        .replace("@@MATCH12@@", f"{summary[0]['generated_match_fraction']*100:.1f}")
        .replace("@@MATCH20@@", f"{summary[1]['generated_match_fraction']*100:.1f}")
    )
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "report/slice_evaluation.tex").write_text(text.rstrip() + "\n")
    return text


if __name__ == "__main__":
    build()
