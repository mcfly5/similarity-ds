"""Load records from a CSV into the Qdrant collection of the similarity service.

CSV columns: record_id (non-negative integer), text. Other columns are ignored.
The delimiter (`,`, `;` or tab) is detected from the header. Records are embedded
and stored with the same code as PUT /records, so the vectors are identical.
An existing record_id is overwritten.

Usage (from the repo root):
    python scripts/load_records.py records.csv
    python scripts/load_records.py records.csv --collection records_v2 --batch 64
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Configuration
from loguru import logger
from src.schemas import Record
from src.service import SimilarityService, build_service

REQUIRED_COLUMNS = {"record_id", "text"}


def read_records(csv_path: Path) -> tuple[list[Record], list[tuple[int, str]]]:
    """Valid records, and (line number, error) for the invalid rows."""
    csv.field_size_limit(sys.maxsize)
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        # Sniff the header only: free text in the rows can make the sniffer fail.
        header = f.readline()
        f.seek(0)
        try:
            delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
        except csv.Error:
            delimiter = ","
        reader = csv.DictReader(f, delimiter=delimiter)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"CSV has no columns: {sorted(missing)}")
        records, errors = [], []
        for row in reader:
            try:
                records.append(
                    Record(record_id=int(row["record_id"]), text=(row["text"] or "").strip())
                )
            except Exception as err:
                errors.append((reader.line_num, str(err).splitlines()[0]))
        return records, errors


def load(service: SimilarityService, records: list[Record], batch: int) -> list[tuple[int, str]]:
    """Upsert in batches; returns (record_id, error) for the records that failed."""
    failed = []
    for start in range(0, len(records), batch):
        chunk = records[start : start + batch]
        try:
            service.upsert(chunk)
            logger.info(f"{start + len(chunk)}/{len(records)} loaded")
        except Exception as err:
            logger.error(f"batch at {start} failed: {err}")
            failed.extend((r.record_id, str(err)) for r in chunk)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--collection", help="target collection (default: from config)")
    parser.add_argument("--batch", type=int, default=32, help="records per upsert")
    args = parser.parse_args()

    conf = Configuration()
    if args.collection:
        conf.qdrant_collection = args.collection
    records, bad_rows = read_records(args.csv)
    for line, err in bad_rows:
        logger.error(f"line {line}: {err}")
    ids = [r.record_id for r in records]
    if len(set(ids)) != len(ids):
        logger.warning("duplicate record_id in the CSV: the last row wins")

    service = build_service(conf)
    failed = load(service, records, args.batch)
    points = service.store.client.count(conf.qdrant_collection, exact=True).count
    logger.info(
        f"Done: loaded {len(records) - len(failed)}, failed {len(failed)}, "
        f"bad rows {len(bad_rows)}; {points} points in '{conf.qdrant_collection}'"
    )
    if failed or bad_rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
