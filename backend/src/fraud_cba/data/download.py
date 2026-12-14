"""Download the dataset at a pinned revision and check it against its published hashes.

python -m fraud_cba.data.download
"""

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from fraud_cba.config import settings
from fraud_cba.constants import DATASET_REPO, DATASET_REVISION

BASE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _fetch(name: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as response, partial.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    partial.replace(target)


def download(data_dir: Path | None = None) -> list[Path]:
    """Fetch whatever is missing or damaged; return the transaction files in row order."""
    root = (data_dir or settings.data_dir) / "raw"
    fingerprint = root / "FINGERPRINT.json"
    if not fingerprint.exists():
        _fetch("FINGERPRINT.json", fingerprint)
    expected: dict[str, str] = json.loads(fingerprint.read_text())["sha256_files"]
    parts = sorted(name for name in expected if name.startswith("data/"))
    for name in parts:
        path = root / name
        if path.exists() and sha256(path) == expected[name]:
            continue
        print(f"downloading {name}", flush=True)
        _fetch(name, path)
        if sha256(path) != expected[name]:
            path.unlink()
            raise RuntimeError(f"{name} does not match its published sha256")
    return [root / name for name in parts]


if __name__ == "__main__":
    print(f"{len(download())} files verified")
