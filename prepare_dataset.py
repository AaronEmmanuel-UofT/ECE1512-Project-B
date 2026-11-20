"""Prepare source-image-disjoint splits without modifying downloaded images."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def source_group(path):
    # Remove the package's per-patch counter, then remove the crop suffix.
    return re.sub(r'^\d{6}_', '', Path(path).name).split('_crop_')[0]


def prepare(source, destination, seed=1512):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents:
        raise ValueError('Destination must be outside the source folder')
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Use a new empty destination to preserve prior splits')
    groups = defaultdict(list)
    supplied = defaultdict(set)
    seen = {}
    for p in sorted(source.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        group = source_group(p)
        supplied[p.relative_to(source).parts[0]].add(group)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f'Duplicate image bytes: {p} and {seen[digest]}')
        seen[digest] = str(p)
        groups[group].append(p)
    keys = sorted(groups)
    if len(keys) < 10:
        raise ValueError('Expected at least ten source-image groups')
    random.Random(seed).shuffle(keys)
    nv = max(1, round(0.1 * len(keys)))
    nt = max(1, round(0.1 * len(keys)))
    allocation = {'val': keys[:nv], 'test': keys[nv:nv+nt], 'train': keys[nv+nt:]}
    record = {'seed': seed, 'source': str(source),
              'rule': '80/10/10 by source image; strip six-digit patch prefix and _crop_ suffix',
              'supplied_group_overlaps': {
                  a + '/' + b: len(supplied[a] & supplied[b])
                  for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]},
              'splits': {}}
    for split, selected in allocation.items():
        folder = destination / split
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for group in selected:
            for p in groups[group]:
                target = folder / p.name
                if target.exists():
                    raise ValueError(f'Name collision: {target}')
                try:
                    os.link(p, target)
                except OSError:
                    shutil.copy2(p, target)
                rows.append({'path': str(target.relative_to(destination)),
                             'source_path': str(p.relative_to(source)), 'group': group})
        record['splits'][split] = rows
    (destination / 'split_manifest.json').write_text(json.dumps(record, indent=2))
    summary = {s: {'images': len(record['splits'][s]), 'groups': len(allocation[s])}
               for s in allocation}
    print(json.dumps(summary, indent=2))
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--seed', type=int, default=1512)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.seed)
