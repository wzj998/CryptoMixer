"""Backfill Sync logs for four reference stablecoin-WETH V2 pools."""

import argparse
import concurrent.futures
import datetime
import pathlib
import sys
import threading

import orjson
import polars

import reproduction.constants
import reproduction.fetch_sync_logs


DEFAULT_OUTPUT_DIR = pathlib.Path("data/raw/reference_pool_sync_2022")
_PRINT_LOCK = threading.Lock()


def normalize_reference_logs(
    logs: list[dict[str, object]],
    from_block: int,
    to_block: int,
) -> polars.DataFrame:
    """Validate reference-pool logs and calculate a WETH USD estimate."""
    rows: list[dict[str, object]] = []
    reference_addresses = set(reproduction.constants.REFERENCE_POOL_ADDRESSES)
    for row_index, log in enumerate(logs):
        required = (
            "address",
            "blockHash",
            "blockNumber",
            "data",
            "logIndex",
            "topics",
            "transactionHash",
            "transactionIndex",
        )
        missing = [name for name in required if log.get(name) is None]
        if missing:
            raise ValueError(
                f"RPC log {row_index} has unavailable fields: {missing}"
            )

        pool_address = str(log["address"]).lower()
        if pool_address not in reference_addresses:
            raise ValueError(
                f"RPC log {row_index} came from an unknown reference pool"
            )
        topics = log["topics"]
        if (
            not isinstance(topics, list)
            or not topics
            or str(topics[0]).lower() != reproduction.constants.SYNC_TOPIC
        ):
            raise ValueError(f"RPC log {row_index} is not a Sync event")
        if bool(log.get("removed", False)):
            raise ValueError(f"RPC log {row_index} is marked as removed")

        block_number = int(str(log["blockNumber"]), 16)
        if not from_block <= block_number <= to_block:
            raise ValueError(
                f"RPC returned block {block_number} outside "
                f"{from_block}-{to_block}"
            )

        reserve0_raw, reserve1_raw = (
            reproduction.fetch_sync_logs.decode_sync_data(str(log["data"]))
        )
        pool = reproduction.constants.STABLE_WETH_POOLS[pool_address]
        reserve0 = reserve0_raw / (10 ** int(pool["token0_decimals"]))
        reserve1 = reserve1_raw / (10 ** int(pool["token1_decimals"]))
        if reserve0 <= 0 or reserve1 <= 0:
            raise ValueError(
                f"Sync log at block {block_number} contains a zero reserve"
            )
        if pool["token0_symbol"] == "WETH":
            weth_reserve = reserve0
            stable_reserve = reserve1
        elif pool["token1_symbol"] == "WETH":
            weth_reserve = reserve1
            stable_reserve = reserve0
        else:
            raise ValueError(f"reference pool {pool_address} has no WETH")

        rows.append(
            {
                "block_number": block_number,
                "transaction_index": int(
                    str(log["transactionIndex"]), 16
                ),
                "log_index": int(str(log["logIndex"]), 16),
                "pool_address": pool_address,
                "stable_symbol": str(pool["stable_symbol"]),
                "transaction_hash": str(log["transactionHash"]).lower(),
                "block_hash": str(log["blockHash"]).lower(),
                "data": str(log["data"]).lower(),
                "stable_reserve": stable_reserve,
                "weth_reserve": weth_reserve,
                "weth_price_usd": stable_reserve / weth_reserve,
            }
        )

    schema = {
        "block_number": polars.Int64,
        "transaction_index": polars.Int64,
        "log_index": polars.Int64,
        "pool_address": polars.String,
        "stable_symbol": polars.String,
        "transaction_hash": polars.String,
        "block_hash": polars.String,
        "data": polars.String,
        "stable_reserve": polars.Float64,
        "weth_reserve": polars.Float64,
        "weth_price_usd": polars.Float64,
    }
    return polars.DataFrame(rows, schema=schema).sort(
        ["block_number", "transaction_index", "log_index", "pool_address"]
    )


def part_path(
    output_dir: pathlib.Path,
    from_block: int,
    to_block: int,
) -> pathlib.Path:
    return output_dir / f"part-{from_block:08d}-{to_block:08d}.parquet"


def fetch_part(
    endpoint: str,
    output_dir: pathlib.Path,
    from_block: int,
    to_block: int,
) -> tuple[int, int, int, bool]:
    output_path = part_path(output_dir, from_block, to_block)
    if output_path.exists():
        frame = polars.read_parquet(output_path)
        return from_block, to_block, frame.height, True

    logs = reproduction.fetch_sync_logs.rpc_request(
        endpoint,
        from_block,
        to_block,
        reproduction.constants.REFERENCE_POOL_ADDRESSES,
    )
    frame = normalize_reference_logs(logs, from_block, to_block)
    temporary_path = output_path.with_suffix(".parquet.tmp")
    frame.write_parquet(
        temporary_path,
        compression="zstd",
        statistics=True,
    )
    temporary_path.replace(output_path)
    return from_block, to_block, frame.height, False


def backfill(
    endpoint: str,
    output_dir: pathlib.Path,
    start_block: int,
    end_block: int,
    chunk_blocks: int,
    workers: int,
) -> dict[str, object]:
    if workers <= 0:
        raise ValueError("worker count must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    ranges = reproduction.fetch_sync_logs.block_ranges(
        start_block,
        end_block,
        chunk_blocks,
    )
    completed = 0
    downloaded_parts = 0
    resumed_parts = 0
    total_logs = 0

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=workers
    ) as executor:
        future_map = {
            executor.submit(
                fetch_part,
                endpoint,
                output_dir,
                from_block,
                to_block,
            ): (from_block, to_block)
            for from_block, to_block in ranges
        }
        for future in concurrent.futures.as_completed(future_map):
            from_block, to_block, row_count, resumed = future.result()
            completed += 1
            total_logs += row_count
            if resumed:
                resumed_parts += 1
            else:
                downloaded_parts += 1
            with _PRINT_LOCK:
                print(
                    f"[{completed}/{len(ranges)}] "
                    f"{from_block}-{to_block}: {row_count} reference Sync logs"
                    f"{' (cached)' if resumed else ''}",
                    flush=True,
                )

    manifest: dict[str, object] = {
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "endpoint": endpoint,
        "pool_addresses": list(
            reproduction.constants.REFERENCE_POOL_ADDRESSES
        ),
        "sync_topic": reproduction.constants.SYNC_TOPIC,
        "start_block": start_block,
        "end_block": end_block,
        "chunk_blocks": chunk_blocks,
        "workers": workers,
        "part_count": len(ranges),
        "downloaded_parts": downloaded_parts,
        "resumed_parts": resumed_parts,
        "sync_log_count": total_logs,
    }
    manifest_path = output_dir / "manifest.json"
    temporary_manifest_path = manifest_path.with_suffix(".json.tmp")
    temporary_manifest_path.write_bytes(
        orjson.dumps(manifest, option=orjson.OPT_INDENT_2)
    )
    temporary_manifest_path.replace(manifest_path)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--endpoint",
        default=reproduction.fetch_sync_logs.DEFAULT_ENDPOINT,
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--start-block",
        type=int,
        default=reproduction.constants.SYNC_START_BLOCK,
    )
    parser.add_argument(
        "--end-block",
        type=int,
        default=reproduction.constants.SYNC_END_BLOCK,
    )
    parser.add_argument(
        "--chunk-blocks",
        type=int,
        default=reproduction.fetch_sync_logs.DEFAULT_CHUNK_BLOCKS,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=reproduction.fetch_sync_logs.DEFAULT_WORKERS,
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    try:
        manifest = backfill(
            endpoint=arguments.endpoint,
            output_dir=arguments.output_dir.resolve(),
            start_block=arguments.start_block,
            end_block=arguments.end_block,
            chunk_blocks=arguments.chunk_blocks,
            workers=arguments.workers,
        )
    except Exception as error:
        print(f"reference Sync backfill failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
