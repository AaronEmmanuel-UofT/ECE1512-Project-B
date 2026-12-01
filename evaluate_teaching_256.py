"""Frozen teaching baseline on exactly the official evaluation's 256x256 crops."""

from pathlib import Path
import sys, json, argparse, time, csv
import torch
from evaluate_official_rdvq import (
    ROOT,
    load_image,
    metrics,
    csv_append,
    save_png,
    summarize,
)

sys.path.insert(0, str(ROOT / "dnn_compression_notebook"))
from engine import load_checkpoint
from quantization import soft_quantize
from codec import compress, decompress, payload_size

p = argparse.ArgumentParser()
p.add_argument("--data-root", type=Path, required=True)
a = p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(1512)
protocol = json.loads((ROOT / "runs/official_rdvq/protocol.json").read_text())
out = ROOT / "runs/official_rdvq/teaching_baseline"
out.mkdir(exist_ok=True)
(out / "bitstreams").mkdir(exist_ok=True)
model, _ = load_checkpoint(
    ROOT / "runs/compression_study/k256_lambda0.0001/best_arithmetic.pt", soft_quantize
)
path = out / "per_image.csv"
done = (
    {int(r["image"]) for r in csv.DictReader(path.open())} if path.exists() else set()
)
with torch.inference_mode():
    for record in protocol["used_paths"]:
        i = record["image"]
        if i in done:
            continue
        im, x = load_image(record, a.data_root)
        stream = compress(model, x)
        bitpath = out / "bitstreams" / f"image_{i:03d}.ecvq"
        bitpath.write_bytes(stream)
        pred = decompress(model, bitpath.read_bytes())
        psnr, ssim = metrics(pred, x)
        assert torch.equal(pred, model(x)["reconstruction"])
        csv_append(
            path,
            dict(
                image=i,
                source=record["source"],
                method="Teaching baseline frozen",
                actual_bpp=len(stream) * 8 / 65536,
                payload_bpp=payload_size(stream) * 8 / 65536,
                psnr=psnr,
                ssim=ssim,
                file_bytes=len(stream),
                reconstruction_exact=True,
            ),
        )
        if i < 2:
            im.save(out / f"image_{i}_original.png")
            save_png(pred, out / f"image_{i}_decoded.png")
        if i % 16 == 0:
            print(i + 1, "/ 256", flush=True)
print(summarize(path, out, 256))
