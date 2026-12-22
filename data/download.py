"""
download.py
-----------
Downloads and extracts the MovieLens 100K and 1M datasets.

Usage:
    python -m data.download                  # downloads both to data/raw/
    python -m data.download --dataset 100k   # only MovieLens 100K
    python -m data.download --dataset 1m     # only MovieLens 1M
    python -m data.download --dest my/path
"""

import argparse
import io
import ssl
import certifi
import urllib.request
import zipfile
from pathlib import Path

MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DEFAULT_DEST = Path(__file__).parent / "raw"


def _download_and_extract(
    url: str,
    label: str,
    dest: Path,
    extracted: Path,
    force: bool = False,
) -> Path:
    if extracted.exists() and not force:
        print(f"[skip] Already exists at {extracted}. Pass --force to re-download.")
        return extracted

    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {label} from {url} …")

    # Create an SSL context with the certifi CA bundle
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; movie-recommender-project)"},
    )

    with urllib.request.urlopen(req, context=ssl_context) as resp:
        data = resp.read()

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(dest)

    print(f"Extracted to {extracted}")
    return extracted


def download_movielens(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    """Download and extract MovieLens 100K. Returns path to extracted folder."""
    dest = Path(dest)
    return _download_and_extract(
        MOVIELENS_100K_URL, "MovieLens 100K", dest, dest / "ml-100k", force
    )


def download_movielens_1m(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    """Download and extract MovieLens 1M. Returns path to extracted folder."""
    dest = Path(dest)
    return _download_and_extract(
        MOVIELENS_1M_URL, "MovieLens 1M", dest, dest / "ml-1m", force
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dataset",
        choices=("100k", "1m", "all"),
        default="all",
        help="Dataset to download (default: all).",
    )
    args = parser.parse_args()
    
    dest = Path(args.dest)
    if args.dataset in ("100k", "all"):
        download_movielens(dest, force=args.force)
    if args.dataset in ("1m", "all"):
        download_movielens_1m(dest, force=args.force)