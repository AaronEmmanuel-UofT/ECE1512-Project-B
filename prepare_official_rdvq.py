"""Fetch pinned authors code and SHA256-verified frozen checkpoints."""

from pathlib import Path
import argparse, json, subprocess, urllib.request, hashlib

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--root", type=Path, default=ROOT / "external")
p.add_argument("--code-only", action="store_true")
a = p.parse_args()
a.root.mkdir(parents=True, exist_ok=True)
protocol = json.loads((ROOT / "runs/official_rdvq/protocol.json").read_text())
source = a.root / "RDVQ"
if not source.exists():
    subprocess.run(
        ["git", "clone", protocol["upstream_repository"], str(source)], check=True
    )
    subprocess.run(
        ["git", "-C", str(source), "checkout", protocol["upstream_commit"]], check=True
    )
assert (
    subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    == protocol["upstream_commit"]
)
patch = ROOT / "official_rdvq_cpu.patch"
if subprocess.run(
    ["git", "-C", str(source), "apply", "--reverse", "--check", str(patch)],
    capture_output=True,
).returncode:
    subprocess.run(
        ["git", "-C", str(source), "apply", "--check", str(patch)], check=True
    )
    subprocess.run(["git", "-C", str(source), "apply", str(patch)], check=True)
print("Pinned source and CPU device-allocation patch ready.")
if not a.code_only:
    weights = a.root / "weights"
    weights.mkdir(exist_ok=True)
    for e in protocol["checkpoints"]:
        target = weights / e["filename"]
        if not target.exists():
            temporary = target.with_suffix(".download")
            with urllib.request.urlopen(e["url"], timeout=120) as src, temporary.open(
                "wb"
            ) as dst:
                while block := src.read(8 * 1024 * 1024):
                    dst.write(block)
            temporary.rename(target)
        digest = hashlib.sha256()
        with target.open("rb") as f:
            while block := f.read(8 * 1024 * 1024):
                digest.update(block)
        assert (
            target.stat().st_size == e["bytes"] and digest.hexdigest() == e["sha256"]
        ), f"Invalid checkpoint: {target}"
        print("Verified", target.name, flush=True)
