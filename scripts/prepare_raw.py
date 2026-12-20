"""Check the downloaded full file against its checksum, keep the columns the project uses, and
write them as a compressed CSV. The output is the same bytes every time (no timestamp)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from delivery_model.sources import FULL_FILE_ROWS, FULL_FILE_SHA256, KEEP_COLUMNS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    digest = hashlib.sha256(args.src.read_bytes()).hexdigest()
    if digest != FULL_FILE_SHA256:
        sys.exit(f"Checksum differs. Expected {FULL_FILE_SHA256}, got {digest}. The archived file changed.")
    df = pd.read_csv(args.src, low_memory=False, usecols=KEEP_COLUMNS)[KEEP_COLUMNS]
    if len(df) != FULL_FILE_ROWS:
        sys.exit(f"Expected {FULL_FILE_ROWS} rows, got {len(df)}.")
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(buffer.getvalue())
    print(f"Wrote {args.out}: {len(df)} rows, {len(KEEP_COLUMNS)} columns, {len(buffer.getvalue())} bytes")
    print(f"sha256 of output: {hashlib.sha256(buffer.getvalue()).hexdigest()}")


if __name__ == "__main__":
    main()
