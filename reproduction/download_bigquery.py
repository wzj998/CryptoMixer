"""Download the staged 2022 CryptoMixer swap rows to local Parquet parts."""

import argparse
import datetime
import os
import pathlib
import sys

import google.cloud.bigquery
import orjson
import polars

import reproduction.constants


MAX_BYTES_BILLED = 1_000_000_000
PART_ROWS = 10_000


def build_query(table: str) -> str:
    """Select the paper's active-user cohort from the staged BigQuery table."""
    return f"""
WITH active_users AS (
  SELECT user_address
  FROM `{table}`
  GROUP BY user_address
  HAVING COUNT(DISTINCT transaction_hash) >=
    {reproduction.constants.MIN_UNIQUE_TRANSACTIONS_PER_USER}
)
SELECT
  user_address,
  transaction_hash,
  log_index,
  transaction_index,
  block_number,
  block_timestamp,
  topics,
  data,
  gas_price,
  gas_used
FROM `{table}`
JOIN active_users USING (user_address)
ORDER BY block_number, transaction_index, log_index, user_address
""".strip()


def validate_output_directory(output_dir: pathlib.Path) -> None:
    """Refuse to mix a fresh extraction with an existing partial extraction."""
    if output_dir.exists():
        conflicts = list(output_dir.glob("part-*.parquet"))
        conflicts.extend(output_dir.glob("manifest.json"))
        if conflicts:
            names = ", ".join(sorted(path.name for path in conflicts[:5]))
            raise FileExistsError(
                f"output already contains extraction files: {names}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)


def validate_rows(rows: list[dict[str, object]]) -> None:
    """Fail closed when an essential chain field is missing."""
    required = (
        "user_address",
        "transaction_hash",
        "log_index",
        "block_number",
        "block_timestamp",
        "topics",
        "data",
        "gas_price",
        "gas_used",
    )
    for row_index, row in enumerate(rows):
        missing = [name for name in required if row.get(name) is None]
        if missing:
            raise ValueError(
                f"BigQuery row {row_index} has unavailable fields: {missing}"
            )
        topics = row["topics"]
        if not isinstance(topics, list) or len(topics) < 3:
            raise ValueError(
                f"BigQuery row {row_index} has invalid Swap topics: {topics!r}"
            )


def write_page(
    rows: list[dict[str, object]],
    output_dir: pathlib.Path,
    part_index: int,
) -> pathlib.Path:
    """Write one query page atomically as a compressed Parquet part."""
    validate_rows(rows)
    frame = polars.DataFrame(rows)
    final_path = output_dir / f"part-{part_index:05d}.parquet"
    temporary_path = final_path.with_suffix(".parquet.tmp")
    frame.write_parquet(temporary_path, compression="zstd", statistics=True)
    temporary_path.replace(final_path)
    return final_path


def download(
    project_id: str,
    table: str,
    output_dir: pathlib.Path,
) -> dict[str, object]:
    """Dry-run, execute, validate, and persist the staged query."""
    validate_output_directory(output_dir)
    client = google.cloud.bigquery.Client(project=project_id)
    query = build_query(table)

    dry_config = google.cloud.bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
    )
    dry_job = client.query(query, job_config=dry_config)
    estimated_bytes = int(dry_job.total_bytes_processed or 0)
    if estimated_bytes > MAX_BYTES_BILLED:
        raise RuntimeError(
            "download query exceeds the safety limit: "
            f"{estimated_bytes:,} > {MAX_BYTES_BILLED:,} bytes"
        )

    run_config = google.cloud.bigquery.QueryJobConfig(
        maximum_bytes_billed=MAX_BYTES_BILLED,
        use_query_cache=True,
    )
    result = client.query(query, job_config=run_config).result(
        page_size=PART_ROWS
    )

    row_count = 0
    part_count = 0
    users: set[str] = set()
    first_block: int | None = None
    last_block: int | None = None
    for page in result.pages:
        rows = [dict(row.items()) for row in page]
        if not rows:
            continue
        write_page(rows, output_dir, part_count)
        part_count += 1
        row_count += len(rows)
        users.update(str(row["user_address"]) for row in rows)
        page_blocks = [int(row["block_number"]) for row in rows]
        page_first = min(page_blocks)
        page_last = max(page_blocks)
        first_block = (
            page_first if first_block is None else min(first_block, page_first)
        )
        last_block = (
            page_last if last_block is None else max(last_block, page_last)
        )

    if len(users) != reproduction.constants.PAPER_USER_COUNT:
        raise ValueError(
            "active-user cohort does not match the paper: "
            f"{len(users)} != {reproduction.constants.PAPER_USER_COUNT}"
        )

    manifest: dict[str, object] = {
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "project_id": project_id,
        "source_table": table,
        "estimated_bytes_processed": estimated_bytes,
        "billed_bytes": int(result.total_bytes_processed or 0),
        "row_count": row_count,
        "user_count": len(users),
        "part_count": part_count,
        "first_block": first_block,
        "last_block": last_block,
        "paper_user_count": reproduction.constants.PAPER_USER_COUNT,
        "paper_transaction_count": (
            reproduction.constants.PAPER_TRANSACTION_COUNT
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_bytes(
        orjson.dumps(manifest, option=orjson.OPT_INDENT_2)
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-id",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        help=(
            "Google Cloud billing project. Defaults to "
            "GOOGLE_CLOUD_PROJECT."
        ),
    )
    parser.add_argument(
        "--table",
        help=(
            "Fully-qualified staging table. Defaults to "
            "<project-id>.cryptomixer_reproduction."
            "active_user_swaps_2022_raw."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/active_user_swaps_2022"),
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    if not arguments.project_id:
        print(
            "download failed: provide --project-id or set "
            "GOOGLE_CLOUD_PROJECT",
            file=sys.stderr,
        )
        return 2
    table = arguments.table or (
        f"{arguments.project_id}.cryptomixer_reproduction."
        "active_user_swaps_2022_raw"
    )
    try:
        manifest = download(
            project_id=arguments.project_id,
            table=table,
            output_dir=arguments.output_dir.resolve(),
        )
    except Exception as error:
        print(f"download failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
