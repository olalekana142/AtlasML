"""Load the training table into memory without using more memory than necessary.

The table has 590,540 rows and about 400 numeric columns. Stored as 64-bit
floats that is close to 2 GB in pandas. None of these features needs 64-bit
precision, so they are converted to 32-bit *inside Arrow, before pandas ever
sees them*, which halves the footprint and avoids a temporary full-size copy.

The amount and time columns keep their original types: money and timestamps are
the two places where precision should not be traded away.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Columns that keep full precision.
FULL_PRECISION_COLUMNS = {"TransactionID", "TransactionDT", "TransactionAmt"}


def file_sha256(path: Path) -> str:
    """Fingerprint a file. Logged with every training run as the dataset version."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet file into pandas with 32-bit floats for feature columns.

    Args:
        path: The Parquet file.
        columns: Read only these columns. Reads everything if omitted.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    table = pq.read_table(path, columns=columns)

    compact_fields = [
        pa.field(field.name, pa.float32())
        if pa.types.is_float64(field.type) and field.name not in FULL_PRECISION_COLUMNS
        else field
        for field in table.schema
    ]
    table = table.cast(pa.schema(compact_fields))

    # self_destruct frees each Arrow column as soon as it has been converted,
    # so the Arrow and pandas copies never both exist in full.
    return table.to_pandas(self_destruct=True, split_blocks=True)
