"""MIT-BIH Arrhythmia Database download (PhysioNet) with SHA-256 checks.

The dataset is never committed to the repository; it is downloaded into
``data/mitdb/`` (gitignored) and every file is verified against the
``SHA256SUMS.txt`` published by PhysioNet.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

BASE_URL = "https://physionet.org/files/mitdb/1.0.0"
RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]  # fmt: skip
# Records with paced beats, excluded from the ANSI/AAMI EC57 evaluation set.
PACED_RECORDS = {"102", "104", "107", "217"}
EXTENSIONS = ("dat", "hea", "atr")
DEFAULT_DATA_DIR = Path("data/mitdb")


def _download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url) as response:  # noqa: S310 (fixed host)
        dest.write_bytes(response.read())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_mitbih(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Download all 48 records (signal, header, annotations); verify hashes."""
    data_dir.mkdir(parents=True, exist_ok=True)
    sums_file = data_dir / "SHA256SUMS.txt"
    if not sums_file.exists():
        _download(f"{BASE_URL}/SHA256SUMS.txt", sums_file)
    expected = {}
    for line in sums_file.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected[parts[1].lstrip("*")] = parts[0]
    for record in RECORDS:
        for ext in EXTENSIONS:
            name = f"{record}.{ext}"
            dest = data_dir / name
            if not dest.exists():
                _download(f"{BASE_URL}/{name}", dest)
            if name in expected and _sha256(dest) != expected[name]:
                raise ValueError(f"SHA-256 mismatch for {name}; delete and retry")
    return data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    path = download_mitbih(args.data_dir)
    print(f"MIT-BIH ready in {path} ({len(RECORDS)} records, SHA-256 verified)")


if __name__ == "__main__":
    main()
