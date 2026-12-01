"""Evaluate frozen official RDVQ, measured bitstreams, and same-image JPEG.

Uses the authors' neural modules and causal rANS functions at the pinned revision.
The only upstream patch replaces hard-coded CUDA allocations with the tensor device.
No training or fine-tuning is performed. Python >=3.10 and a C++17 compiler required.
"""

from __future__ import annotations
import argparse, csv, hashlib, io, json, os, sys, time, importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_image(record, data_root):
    import numpy as np
    import torch
    from PIL import Image

    path = Path(data_root) / record["source"]
    assert sha256(path) == record["source_sha256"], f"Source changed: {path}"
    with Image.open(path) as im:
        im = im.convert("RGB")
        assert im.size == (272, 272)
        im = im.crop((8, 8, 264, 264))
    return (
        im,
        torch.from_numpy(np.array(im, dtype=np.float32) / 255).permute(2, 0, 1)[None],
    )


def metrics(pred, target):
    from jpeg_restoration_notebook.metrics import psnr_per_image, ssim_per_image

    return float(psnr_per_image(pred, target)[0]), float(
        ssim_per_image(pred, target)[0]
    )


def save_png(tensor, path):
    import numpy as np
    from PIL import Image

    a = (tensor[0].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(a).save(path)


def csv_append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def summarize(path, out, expected):
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == expected, (len(rows), expected)
    import statistics

    methods = list(dict.fromkeys(r["method"] for r in rows))
    result = []
    for name in methods:
        subset = [r for r in rows if r["method"] == name]
        result.append(
            dict(
                method=name,
                images=len(subset),
                actual_bpp=statistics.mean(float(r["actual_bpp"]) for r in subset),
                mean_psnr=statistics.mean(float(r["psnr"]) for r in subset),
                mean_ssim=statistics.mean(float(r["ssim"]) for r in subset),
            )
        )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def jpeg(args, protocol):
    import torch, numpy as np
    from PIL import Image

    out = args.out / "jpeg"
    out.mkdir(exist_ok=True)
    path = out / "per_image.csv"
    done = (
        {(int(r["image"]), int(r["quality"])) for r in csv.DictReader(path.open())}
        if path.exists()
        else set()
    )
    with torch.inference_mode():
        for record in protocol["used_paths"]:
            im, x = load_image(record, args.data_root)
            i = record["image"]
            for q in protocol["evaluation"]["jpeg_qualities"]:
                if (i, q) in done:
                    continue
                stream = io.BytesIO()
                im.save(stream, format="JPEG", quality=q, subsampling=0, optimize=False)
                encoded = stream.getvalue()
                decoded = Image.open(io.BytesIO(encoded)).convert("RGB")
                pred = torch.from_numpy(
                    np.array(decoded, dtype=np.float32) / 255
                ).permute(2, 0, 1)[None]
                psnr, ssim = metrics(pred, x)
                row = dict(
                    image=i,
                    source=record["source"],
                    method=f"JPEG Q{q}",
                    quality=q,
                    actual_bpp=len(encoded) * 8 / 65536,
                    psnr=psnr,
                    ssim=ssim,
                    file_bytes=len(encoded),
                )
                csv_append(path, row)
                if i < 2:
                    (out / f"image_{i}_q{q}.jpg").write_bytes(encoded)
            if i % 16 == 0:
                print("JPEG", i + 1, "/", len(protocol["used_paths"]), flush=True)
    return summarize(
        path,
        out,
        len(protocol["used_paths"]) * len(protocol["evaluation"]["jpeg_qualities"]),
    )


def official_imports(args):
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(args.extension_cache.resolve()))
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    )
    sys.path.insert(0, str(args.official_root.resolve()))
    from tokenizer.tokenizer_image.models.vq_model import VQ_models
    from tokenizer.tokenizer_image.codec.latent_io import (
        EncodedLatents,
        encode_pixels_to_latents,
        restore_indices_to_multiscale_features,
    )
    from tokenizer.tokenizer_image.codec.real.causal_pipeline import (
        encode_transmitted_prefix,
        decode_all_slices,
    )
    from tokenizer.tokenizer_image.codec.real.causal_ar_loop import (
        valid_token_mask_from_padding,
    )
    from tokenizer.tokenizer_image.codec.entropy_coding.codecs.topk_tensor_rans import (
        EncodedTopkTensorStreams,
    )
    from utils.bitstream_container import (
        EncodedBinRecord,
        write_rdvq_bin,
        read_rdvq_bin,
    )

    return locals()


def load_official(args, entry, api):
    import torch
    import torch.nn.functional as F

    assert (
        sha256(args.weights / entry["filename"]) == entry["sha256"]
    ), "Checkpoint SHA256 mismatch"
    model = api["VQ_models"]["VQ-16-32-64_quant_once"](
        codebook_size=4096,
        codebook_embed_dim=32,
        use_predictor=True,
        wo_attn=True,
        patch_size=256,
    ).eval()
    weights = torch.load(
        args.weights / entry["filename"], map_location="cpu", weights_only=True
    )["model"]
    model.load_state_dict(weights, strict=True)
    del weights
    parameters = sum(p.numel() for p in model.parameters())
    ar = model.quantize.condition_entropy_small
    model.quantize.use_predictor = False
    model.quantize.condition_entropy_small = None
    embedding = model.quantize.embedding.weight
    codebook = (
        F.normalize(embedding, p=2, dim=-1) if model.quantize.l2_norm else embedding
    )
    padding_token = int(codebook.square().sum(-1).argmin())
    return model, ar, codebook, padding_token, parameters


def decode_bin(path, model, ar, codebook, padding_token, api, *, sample_logits=True):
    """Decode using only stored bytes, shared model/config, and header dimensions."""
    meta = api["read_rdvq_bin"](path)
    h, w = meta["original_shape"]
    assert (h, w) == (256, 256)
    r = meta["records"][0]
    streams = api["EncodedTopkTensorStreams"](
        top_stream=r.tensor_top,
        residual_stream=r.tensor_residual,
        top_symbols=0,
        residual_symbols=0,
    )
    layout = api["EncodedLatents"](
        indices=None,
        shape_list=[(4, 4), (8, 8), (16, 16)],
        mask_padded=None,
        pad_infos=None,
        padded_shapes=[(4, 4), (8, 8), (16, 16)],
        batch_patches=1,
    )
    t = time.perf_counter()
    indices, count = api["decode_all_slices"](
        ar,
        shape_list=layout.shape_list,
        streams=streams,
        transfer_slices=meta["transfer_slices"],
        batch_size=1,
        valid_token_mask=None,
        codebook=codebook,
        padding_token=padding_token,
        topk=1024,
        precision=16,
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        sample_logits=sample_logits,
    )
    entropy_seconds = time.perf_counter() - t
    assert 0 <= count <= 336
    if meta["transfer_slices"] == 28:
        assert count == 336
    meta["decoded_transmitted_tokens"] = count
    t = time.perf_counter()
    features = api["restore_indices_to_multiscale_features"](
        model,
        indices,
        layout,
        codebook=codebook,
        transfer_slices=meta["transfer_slices"],
        zero_padding=False,
        image_hw=(h, w),
        patch_batch=1,
    )
    pred = (model.decode(features).clamp(-1, 1) + 1) / 2
    neural_seconds = time.perf_counter() - t
    return pred, indices, entropy_seconds, neural_seconds, meta


def rdvq(args, protocol):
    import torch, numpy as np

    api = official_imports(args)
    entry = next(e for e in protocol["checkpoints"] if e["filename"] == args.checkpoint)
    out = args.out / Path(args.checkpoint).stem
    out.mkdir(exist_ok=True)
    (out / "bitstreams").mkdir(exist_ok=True)
    model, ar, codebook, padding_token, parameters = load_official(args, entry, api)
    path = out / "per_image.csv"
    done = (
        {int(r["image"]) for r in csv.DictReader(path.open())}
        if path.exists()
        else set()
    )
    tstart = time.perf_counter()
    print(
        "Loaded frozen checkpoint strictly:",
        args.checkpoint,
        "parameters:",
        parameters,
        "resume:",
        len(done),
        flush=True,
    )
    with torch.inference_mode():
        for record in protocol["used_paths"]:
            i = record["image"]
            if i in done:
                continue
            im, x = load_image(record, args.data_root)
            t = time.perf_counter()
            latents = api["encode_pixels_to_latents"](model, x * 2 - 1)
            neural_encode = time.perf_counter() - t
            assert [tuple(z) for z in latents.shape_list] == [
                (4, 4),
                (8, 8),
                (16, 16),
            ] and latents.mask_padded is None
            t = time.perf_counter()
            encoded = api["encode_transmitted_prefix"](
                ar,
                shape_list=latents.shape_list,
                gt_indices=latents.indices,
                transfer_slices=28,
                batch_size=1,
                valid_token_mask=None,
                codebook=codebook,
                padding_token=padding_token,
                topk=1024,
                precision=16,
            )
            entropy_encode = time.perf_counter() - t
            assert (
                encoded.transfer_count == encoded.num_slices == 28
                and encoded.transmitted_token_count == 336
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
                transfer_slices=28,
                original_shape=(1, 3, 256, 256),
            )
            # The decoder receives no original image, encoder logits, CDFs, or latent vectors.
            pred, indices, entropy_decode, neural_decode, meta = decode_bin(
                bitpath, model, ar, codebook, padding_token, api
            )
            assert torch.equal(
                indices, latents.indices
            ), "Stored-bitstream index mismatch"
            assert meta["payload_bytes"] == len(encoded.streams.top_stream) + len(
                encoded.streams.residual_stream
            )
            psnr, ssim = metrics(pred, x)
            row = dict(
                image=i,
                source=record["source"],
                method="Official RDVQ " + Path(args.checkpoint).stem,
                checkpoint=args.checkpoint,
                actual_bpp=bitpath.stat().st_size * 8 / 65536,
                payload_bpp=meta["payload_bytes"] * 8 / 65536,
                estimated_bpp=encoded.estimated_bits / 65536,
                psnr=psnr,
                ssim=ssim,
                file_bytes=bitpath.stat().st_size,
                payload_bytes=meta["payload_bytes"],
                neural_encode_seconds=neural_encode,
                entropy_encode_seconds=entropy_encode,
                entropy_decode_seconds=entropy_decode,
                neural_decode_seconds=neural_decode,
                indices_exact=True,
                decode_without_encoder_state=True,
            )
            csv_append(path, row)
            if i < 2:
                im.save(out / f"image_{i}_original.png")
                save_png(pred, out / f"image_{i}_decoded.png")
                np.save(out / f"image_{i}_decoded_float.npy", pred.numpy())
            if i % 8 == 0:
                print(
                    args.checkpoint,
                    i + 1,
                    "/",
                    len(protocol["used_paths"]),
                    "elapsed",
                    round(time.perf_counter() - tstart, 1),
                    "s",
                    flush=True,
                )
            (out / "progress.json").write_text(
                json.dumps(
                    dict(
                        completed=(
                            len(done) + i + 1
                            if not done
                            else len(list(csv.DictReader(path.open())))
                        ),
                        expected=256,
                        last_image=i,
                    ),
                    indent=2,
                )
            )
    summary = summarize(path, out, len(protocol["used_paths"]))
    rows = list(csv.DictReader(path.open()))
    verification = dict(
        upstream_commit=protocol["upstream_commit"],
        checkpoint=entry,
        strict_checkpoint_load=True,
        parameters=parameters,
        roundtrips=len(rows),
        indices_equal_all=all(r["indices_exact"] == "True" for r in rows),
        decoder_from_saved_files=True,
        neural_weights_modified=False,
        full_transfer_slices=28,
        extension="authors C++17 tensor-rANS",
        python=sys.version,
        torch=torch.__version__,
        threads=args.threads,
    )
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def independent_decode(args, protocol):
    import torch, numpy as np

    api = official_imports(args)
    entry = next(e for e in protocol["checkpoints"] if e["filename"] == args.checkpoint)
    model, ar, codebook, padding_token, parameters = load_official(args, entry, api)
    with torch.inference_mode():
        pred, _, _, _, _ = decode_bin(args.bin, model, ar, codebook, padding_token, api)
    reference = np.load(args.reference)
    assert np.array_equal(
        pred.numpy(), reference
    ), "Fresh decoder reconstruction differs"
    print(
        "Fresh-process decoder matches saved float reconstruction exactly.", flush=True
    )
    if args.receipt:
        args.receipt.write_text(
            json.dumps(
                dict(
                    fresh_process=True,
                    checkpoint_sha256=entry["sha256"],
                    bitstream_sha256=sha256(args.bin),
                    float_reconstruction_exact=True,
                ),
                indent=2,
            )
            + "\n"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["jpeg", "rdvq", "decode"])
    p.add_argument("--data-root", type=Path, default=ROOT / "data_1um_bicubic")
    p.add_argument("--official-root", type=Path, default=ROOT / "external/RDVQ")
    p.add_argument("--weights", type=Path, default=ROOT / "external/weights")
    p.add_argument("--out", type=Path, default=ROOT / "runs/official_rdvq")
    p.add_argument("--checkpoint", default="lam_4.8_tau_0.1.pt")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--extension-cache", type=Path, default=ROOT / "external/torch_extensions"
    )
    p.add_argument("--bin", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--receipt", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(1512)
    protocol = json.loads((args.out / "protocol.json").read_text())
    if args.action == "jpeg":
        jpeg(args, protocol)
    elif args.action == "rdvq":
        rdvq(args, protocol)
    else:
        independent_decode(args, protocol)


if __name__ == "__main__":
    main()
