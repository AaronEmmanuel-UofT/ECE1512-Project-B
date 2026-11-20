"""Download and verify the public course dataset; preserve existing directories."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
import zipfile

URL = 'https://huggingface.co/datasets/LeonYe/ADPPatches/resolve/main/data_1um_bicubic.zip?download=true'
SHA256 = '219249b42106a7566711e8b4401018d0db61ca27743924093115382e44a670cd'


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    if args.destination.exists() and any(args.destination.iterdir()):
        raise FileExistsError('Choose a new empty download destination')
    args.destination.mkdir(parents=True, exist_ok=True)
    archive = args.destination / 'data_1um_bicubic.zip'
    print('Downloading approximately 2.1 GB...', flush=True)
    with urllib.request.urlopen(URL) as response, archive.open('wb') as handle:
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    if digest(archive) != SHA256:
        raise ValueError('Dataset SHA256 mismatch: downloaded file has changed or is incomplete')
    with zipfile.ZipFile(archive) as z:
        root = args.destination.resolve()
        for entry in z.infolist():
            target = (root / entry.filename).resolve()
            if root not in target.parents:
                raise ValueError('Archive entry leaves the extraction folder')
        z.extractall(root)
    print('Verified and extracted:', args.destination / 'data_1um_bicubic')


if __name__ == '__main__':
    main()
