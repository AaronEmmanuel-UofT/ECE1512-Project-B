"""Analyze the four completed training-loss lambda runs at fixed K=256.

No new training or test-driven parameter selection is performed. All summaries
are recomputed from the saved 256-image evaluations and checked against the
recorded aggregate results. The experiment varies lambda in D + lambda R;
it is separate from the official model's prefix-transmission experiment.
"""

from pathlib import Path
import csv, json, statistics, math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "runs/compression_study"


def build():
    aggregate = json.loads((STUDY / "test_ablation_summary.json").read_text())
    selected = sorted(
        [r for r in aggregate if r["K"] == 256], key=lambda x: x["rate_weight"]
    )
    assert [r["rate_weight"] for r in selected] == [0.0, 0.0001, 0.001, 0.01]
    results = []
    reference_ids = None
    common_config = None
    for item in selected:
        config = json.loads((STUDY / item["run"] / "config.json").read_text())
        fixed = {k: v for k, v in config.items() if k != "rate_weight"}
        if common_config is None:
            common_config = fixed
        assert fixed == common_config
        assert config["rate_weight"] == item["rate_weight"]
        rows = [
            r
            for r in csv.DictReader(
                (STUDY / item["run"] / "test_comparison/per_image.csv").open()
            )
            if r["method"] == "DNN"
        ]
        assert len(rows) == 256
        ids = [int(r["image"]) for r in rows]
        if reference_ids is None:
            reference_ids = ids
        assert ids == reference_ids == list(range(256))
        a = dict(run=item["run"], lambda_value=item["rate_weight"], images=256)
        for key, column in [
            ("actual_bpp", "actual_bpp"),
            ("estimated_bpp", "estimated_bpp"),
            ("payload_bpp", "latent_bpp"),
            ("mean_psnr", "psnr"),
            ("mean_ssim", "ssim"),
        ]:
            a[key] = statistics.mean(float(r[column]) for r in rows)
            old = item["latent_bpp" if key == "payload_bpp" else key]
            assert math.isclose(a[key], old, rel_tol=1e-7, abs_tol=1e-7), (
                key,
                a[key],
                old,
            )
        results.append(a)
    for a in results:
        a["file_rate_reduction_percent_vs_lambda_zero"] = (
            1 - a["actual_bpp"] / results[0]["actual_bpp"]
        ) * 100
    base = results[1]
    middle = results[2]
    high = results[3]
    zero = results[0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7))
    x = range(4)
    labels = ["0", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"]
    for key, label, marker in [
        ("actual_bpp", "Complete file", "o"),
        ("payload_bpp", "Latent payload", "s"),
        ("estimated_bpp", "Training-prior estimate", "^"),
    ]:
        axes[0].plot(
            x, [a[key] for a in results], marker + "-", label=label, markersize=4
        )
    axes[0].set_ylabel("Bits per pixel")
    axes[0].legend(fontsize=6.5)
    axes[1].plot(x, [a["mean_psnr"] for a in results], "o-")
    axes[1].set_ylabel("Mean PSNR (dB)")
    axes[2].plot(x, [a["mean_ssim"] for a in results], "o-")
    axes[2].set_ylabel("Mean RGB SSIM")
    for ax in axes:
        ax.set_xticks(list(x), labels)
        ax.set_xlabel(r"$\lambda$ (tested settings)")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "report/lambda_response.png", dpi=220)
    plt.close(fig)
    (STUDY / "lambda_analysis.json").write_text(
        json.dumps(
            dict(
                objective="D + lambda R",
                codebook_size=256,
                common_fit_config=common_config,
                seed=1512,
                training_epochs_per_run=40,
                crop_size=64,
                test_images=256,
                runs=results,
                scope="Completed teaching-codec training ablation; not a controlled lambda sweep of the official pretrained model",
            ),
            indent=2,
        )
        + "\n"
    )
    text = r"""\subsection{Effect of the Rate Multiplier $\lambda$}
To isolate the training objective's rate weight, we use $\lambda\in\{0,10^{-4},10^{-3},10^{-2}\}$ in $\mathcal L=D+\lambda R$, keeping $K=256$, the width-64 encoder/decoder, 16-dimensional embeddings, shared warmup, training data, seed, temperature schedule, batch size, learning rate, and 40-epoch budget fixed. All four trained models are tested on the same 256 fixed $64\times64$ crops, using the same context-coder fitting procedure and complete-file accounting. Each run uses its own validation-selected checkpoint, without test-based checkpoint selection. Table~\ref{tab:codec} contains every setting; Fig.~\ref{fig:lambdaresponse} isolates their response to $\lambda$.

With this objective convention, larger $\lambda$ gives the rate gradient more influence relative to reconstruction error. At $\lambda=0$, the model optimizes distortion without a rate penalty. Positive weights encourage index assignments that the learned prior can predict more cheaply, potentially sacrificing fine image detail. This multiplier convention must not be confused with $R+\lambda D$, where increasing $\lambda$ instead emphasizes fidelity. The soft rate branch permits these gradients to reach the encoder, while reported reconstructions and files use hard indices.

@@RESULTS@@

The trend is not identical for every metric. Moving from $\lambda=0$ to $10^{-4}$ slightly lowers PSNR but raises SSIM, while barely changing complete-file bitrate. Thus neither metric nor the numerical multiplier alone determines the most useful operating point. Figure~\ref{fig:lambda} shows aligned decoded examples for all four weights; the strongest rate penalty has the lowest aggregate fidelity, but individual patches need not change monotonically.

@@RATE@@

For a storage-constrained use case, $10^{-2}$ is the lowest-rate tested choice; for higher pixel fidelity, zero rate weight has the highest measured PSNR. The $10^{-3}$ setting offers a modest rate reduction with little PSNR change relative to the $10^{-4}$ baseline. These are observed tradeoffs, not a test-selected universal optimum: one seed and a finite training budget cannot establish statistical significance or the best attainable frontier. This is a controlled training-loss ablation of the teaching model. The official pretrained checkpoints vary both $\lambda$ and temperature and are therefore a separate comparison; changing transmitted slices is a test-time intervention rather than a change to this training objective.

\begin{figure*}[t]\centering\includegraphics[width=.96\textwidth]{lambda_response.png}
\caption{Effect of training-loss $\lambda$ at fixed $K=256$, measured on the same 256 test crops. Settings are equally spaced categories; connecting lines are visual guides, not interpolation. Complete-file, payload, and probability-estimated rates are separate quantities. PSNR and SSIM use decoded hard assignments. Source: saved per-image evaluations, regenerated by the accompanying analysis script.}\label{fig:lambdaresponse}
\end{figure*}
"""
    savings = (1 - high["actual_bpp"] / zero["actual_bpp"]) * 100
    mid_savings = (1 - middle["actual_bpp"] / base["actual_bpp"]) * 100
    discussion = (
        f"Across the tested endpoints, mean complete-file rate decreases from {zero['actual_bpp']:.3f} to {high['actual_bpp']:.3f} BPP ({savings:.1f}\\%), while PSNR decreases from {zero['mean_psnr']:.2f} to {high['mean_psnr']:.2f} dB and SSIM from {zero['mean_ssim']:.4f} to {high['mean_ssim']:.4f}. "
        f"At the intermediate $\\lambda=10^{{-3}}$ setting, rate is {middle['actual_bpp']:.3f} BPP, PSNR is {middle['mean_psnr']:.2f} dB, and SSIM is {middle['mean_ssim']:.4f}. Relative to $10^{{-4}}$, that saves {mid_savings:.1f}\\% of file bits for a {base['mean_psnr']-middle['mean_psnr']:.2f} dB PSNR reduction."
    )
    rate = (
        f"The estimated rate decreases from {zero['estimated_bpp']:.3f} to {high['estimated_bpp']:.3f} BPP, whereas the measured payload decreases from {zero['payload_bpp']:.3f} to {high['payload_bpp']:.3f} BPP. "
        "Their changes need not match: training uses a factorized prior, whereas stored files use a separately fitted causal context coder. At zero rate weight the prior receives no rate-loss update, so its uniform estimate is 2.000 BPP even though context coding compresses the actual indices below that value. The nearly constant 0.312 BPP container cost further separates payload from complete-file rate. A lower estimated training rate is consequently insufficient evidence of smaller transmitted files; both are measured here."
    )
    text = text.replace("@@RESULTS@@", discussion).replace("@@RATE@@", rate)
    (ROOT / "report/lambda_analysis.tex").write_text(text.rstrip() + "\n")
    return text


if __name__ == "__main__":
    build()
