"""Controlled official RDVQ prefix-transmission experiment; no training.

Only the transmitted-slice count varies (12, 20, 28). Omitted indices are
completed by the authors' deterministic greedy decoder, not recovered.
The existing all-28-slice baseline uses the identical checkpoint and images.
"""

from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from evaluate_official_rdvq import (
    ROOT,
    official_imports,
    load_official,
    load_image,
    decode_bin,
    metrics,
    save_png,
    csv_append,
    summarize,
    sha256,
)


def run(args, protocol):
    api = official_imports(args)
    model, ar, codebook, padding, parameters = load_official(
        args, protocol["checkpoint"], api
    )
    from tokenizer.tokenizer_image.codec.real.causal_ar_loop import CausalARState

    state = CausalARState(ar, [(4, 4), (8, 8), (16, 16)], 1, codebook, padding, None)
    state.setup()
    mask = state.mask_all.clone()
    state.destroy()
    selected = mask < args.slices
    ntokens = int(selected.sum())
    out = args.out / f"slices_{args.slices}"
    out.mkdir(exist_ok=True)
    (out / "bitstreams").mkdir(exist_ok=True)
    path = out / "per_image.csv"
    done = (
        {int(x["image"]) for x in csv.DictReader(path.open())}
        if path.exists()
        else set()
    )
    print(
        "Strict frozen model loaded; slices",
        args.slices,
        "transmitted tokens",
        ntokens,
        "parameters",
        parameters,
        flush=True,
    )
    start = time.perf_counter()
    with torch.inference_mode():
        for record in protocol["used_paths"]:
            i = record["image"]
            if i in done:
                continue
            im, x = load_image(record, args.data_root)
            latents = api["encode_pixels_to_latents"](model, x * 2 - 1)
            assert latents.mask_padded is None
            encoded = api["encode_transmitted_prefix"](
                ar,
                shape_list=latents.shape_list,
                gt_indices=latents.indices,
                transfer_slices=args.slices,
                batch_size=1,
                valid_token_mask=None,
                codebook=codebook,
                padding_token=padding,
                topk=1024,
                precision=16,
            )
            assert (
                encoded.transmitted_token_count == ntokens
                and encoded.transfer_count == args.slices
            )
            record_bin = api["EncodedBinRecord"](
                patch_index=0,
                backend="tensor",
                tensor_top=encoded.streams.top_stream,
                tensor_residual=encoded.streams.residual_stream,
            )
            bitpath = api["write_rdvq_bin"](
                out / "bitstreams" / f"image_{i:03d}.bin",
                [record_bin],
                transfer_slices=args.slices,
                original_shape=(1, 3, 256, 256),
            )
            # No original pixels, index arrays, or encoder-side context enter decode_bin.
            pred, indices, _, _, meta = decode_bin(
                bitpath, model, ar, codebook, padding, api, sample_logits=False
            )
            assert meta["decoded_transmitted_tokens"] == ntokens
            assert torch.equal(indices[:, selected], latents.indices[:, selected])
            generated = int((~selected).sum())
            matches = int(
                (indices[:, ~selected] == latents.indices[:, ~selected]).sum()
            )
            psnr, ssim = metrics(pred, x)
            csv_append(
                path,
                dict(
                    image=i,
                    source=record["source"],
                    method=f"Official RDVQ {args.slices} slices",
                    slices=args.slices,
                    transmitted_tokens=ntokens,
                    generated_tokens=generated,
                    transmitted_indices_exact=True,
                    generated_matching_original=matches,
                    generated_match_fraction=matches / generated if generated else 1.0,
                    actual_bpp=bitpath.stat().st_size * 8 / 65536,
                    payload_bpp=meta["payload_bytes"] * 8 / 65536,
                    estimated_bpp=encoded.estimated_bits / 65536,
                    psnr=psnr,
                    ssim=ssim,
                    file_bytes=bitpath.stat().st_size,
                ),
            )
            if i < 2:
                im.save(out / f"image_{i}_original.png")
                save_png(pred, out / f"image_{i}_decoded.png")
                np.save(out / f"image_{i}_decoded_float.npy", pred.numpy())
            if i % 16 == 0:
                print(
                    args.slices,
                    i + 1,
                    "/ 256",
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    result = summarize(path, out, 256)
    (out / "verification.json").write_text(
        json.dumps(
            dict(
                images=256,
                strict_frozen_load=True,
                checkpoint_sha256=protocol["checkpoint"]["sha256"],
                transmitted_slices=args.slices,
                transmitted_tokens=ntokens,
                generated_tokens=336 - ntokens,
                all_transmitted_indices_exact=True,
                generated_indices_not_claimed_recovered=True,
                decoder_suffix="greedy argmax",
                threads=args.threads,
            ),
            indent=2,
        )
        + "\n"
    )
    print(result, flush=True)


def fresh_decode(args, protocol):
    api = official_imports(args)
    model, ar, codebook, padding, _ = load_official(args, protocol["checkpoint"], api)
    folder = args.out / f"slices_{args.slices}"
    path = folder / "bitstreams/image_000.bin"
    with torch.inference_mode():
        pred, _, _, _, meta = decode_bin(
            path, model, ar, codebook, padding, api, sample_logits=False
        )
    assert np.array_equal(pred.numpy(), np.load(folder / "image_0_decoded_float.npy"))
    (folder / "fresh_decoder.json").write_text(
        json.dumps(
            dict(
                fresh_process=True,
                bitstream_sha256=sha256(path),
                float_reconstruction_exact=True,
                decoder_suffix="greedy argmax",
                shared_checkpoint=protocol["checkpoint"]["sha256"],
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "Fresh independent prefix decoder reproduced float reconstruction exactly.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["evaluate", "decode"])
    p.add_argument("--slices", type=int, choices=[12, 20], required=True)
    p.add_argument("--data-root", type=Path, default=ROOT / "data_1um_bicubic")
    p.add_argument("--official-root", type=Path, default=ROOT / "external/RDVQ")
    p.add_argument("--weights", type=Path, default=ROOT / "external/weights")
    p.add_argument(
        "--extension-cache", type=Path, default=ROOT / "external/torch_extensions"
    )
    p.add_argument(
        "--out", type=Path, default=ROOT / "runs/official_rdvq/slice_ablation"
    )
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1512)
    protocol = json.loads((args.out / "protocol.json").read_text())
    if args.action == "evaluate":
        run(args, protocol)
    else:
        fresh_decode(args, protocol)
