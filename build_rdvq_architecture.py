"""Draw an original RDVQ schematic from Jiang et al. and pinned official code.

Sources: arXiv:2604.10546, Fig. 2 and Sec. 3; official revision
 a2744eedd803d9e20b55b4b0c935ec211a07d184, vq_model.py,
 autoencoder.py, ar_predictor.py, and codec/real/causal_pipeline.py.
This is a report-specific schematic, not an image copied from the paper.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent


def build():
    fig, ax = plt.subplots(figsize=(11.6, 6.0))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, detail, color="#eef3f7"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.06",
                linewidth=1,
                edgecolor="#345063",
                facecolor=color,
            )
        )
        ax.text(
            x + w / 2,
            y + h * 0.73,
            title,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
        )
        ax.text(
            x + w / 2,
            y + h * 0.31,
            detail,
            ha="center",
            va="center",
            fontsize=8.5,
            linespacing=1.3,
        )

    def arrow(start, end, label="", style="-", rad=0, color="#345063"):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.15,
                linestyle=style,
                connectionstyle=f"arc3,rad={rad}",
                color=color,
            )
        )
        if label:
            ax.text(
                (start[0] + end[0]) / 2,
                (start[1] + end[1]) / 2 + 0.12,
                label,
                ha="center",
                va="bottom",
                fontsize=8,
                color=color,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
            )

    box(0.15, 4.45, 1.15, 0.85, "Input", r"$x$: RGB 256$^2$")
    box(
        1.7,
        4.35,
        2.0,
        1.05,
        "CNN encoder",
        r"3 scales + 1$\times$1" + "\nprojections to 32-D",
    )
    box(4.15, 4.35, 2.0, 1.05, "Shared hard VQ", "4096 codewords\n336 integer indices")
    box(6.7, 4.35, 1.8, 1.05, "rANS encoder", "Transmit prefix\nof 28 slices")
    box(
        9.05,
        4.35,
        2.25,
        1.05,
        "Stored file",
        "RDVQBN3 header\n+ entropy payload",
        color="#fff3df",
    )
    arrow((1.3, 4.85), (1.7, 4.85))
    arrow((3.7, 4.85), (4.15, 4.85))
    arrow((6.15, 4.85), (6.7, 4.85), "indices")
    arrow((8.5, 4.85), (9.05, 4.85), "bytes")
    box(
        4.15,
        2.45,
        2.0,
        1.05,
        "Masked Transformer",
        "12 layers, width 768\ncausal categorical q",
        color="#eaf4eb",
    )
    arrow((5.15, 4.35), (5.15, 3.5), "prior slices")
    arrow((6.15, 3.15), (7.25, 4.35), "q", rad=0.15)
    box(0.15, 0.7, 1.15, 0.85, "Output", r"$\hat x$: RGB 256$^2$")
    box(1.7, 0.6, 2.0, 1.05, "CNN decoder", "Fuse scale features\nand upsample")
    box(
        4.15,
        0.6,
        2.0,
        1.05,
        "Codebook lookup",
        "32-D embeddings\nreshape 3 latent grids",
    )
    box(
        6.7,
        0.6,
        1.8,
        1.05,
        "Decode / complete",
        "rANS prefix; greedy\nTransformer suffix",
    )
    arrow((9.9, 4.35), (8.5, 1.6), "stored bytes", rad=-0.2)
    arrow((7.25, 1.65), (6.15, 2.7), "history", rad=0.15)
    arrow((6.15, 2.5), (7.25, 1.65), "q", rad=0.12)
    arrow((6.7, 1.1), (6.15, 1.1), "indices")
    arrow((4.15, 1.1), (3.7, 1.1))
    arrow((1.7, 1.1), (1.3, 1.1))
    box(
        0.2,
        2.4,
        3.2,
        1.2,
        "Training-only rate branch",
        r"$p_{soft}$ from encoder distances"
        + "\n"
        + r"$R=\mathrm{CE}(p_{soft},q)$; gradient to encoder",
        color="#f6eef6",
    )
    arrow((4.15, 2.9), (3.4, 2.9), "q")
    arrow((1.8, 3.6), (2.7, 4.35), "rate gradient", style="--", color="#86558a")
    ax.text(
        5.8,
        0.12,
        "Inference uses hard indices. Only transmitted prefix symbols are recovered exactly; omitted suffix symbols are generated.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(ROOT / "report/rdvq_architecture.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "report/rdvq_architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build()
