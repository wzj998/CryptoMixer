"""Backfill Uniswap V2 Sync logs from a keyless Ethereum archive RPC."""

import argparse
import concurrent.futures
import datetime
import pathlib
import random
import sys
import threading
import time
import urllib.error
import urllib.request

import orjson
import polars

import reproduction.constants


DEFAULT_ENDPOINT = "https://eth.drpc.org"
DEFAULT_CHUNK_BLOCKS = 10_000
DEFAULT_WORKERS = 4
MAX_ATTEMPTS = 8
REQUEST_TIMEOUT_SECONDS = 45

_PRINT_LOCK = threading.Lock()


def decode_sync_data(data: str) -> tuple[int, int]:
    """Decode reserve0 and reserve1 from a V2 Sync event payload."""
    if not isinstance(data, str):
        raise TypeError(f"Sync data must be text, received {type(data)!r}")
    payload = data[2:] if data.startswith("0x") else data
    if len(payload) != 128:
        raise ValueError(
            "Uniswap V2 Sync data must contain two uint256 ABI words; "
            f"received {len(payload)} hex characters"
        )
    try:
        reserve0 = int(payload[:64], 16)
        reserve1 = int(payload[64:], 16)
    except ValueError as error:
        raise ValueError("Sync data contains non-hexadecimal characters") from error
    uint112_max = (1 << 112) - 1
    if reserve0 > uint112_max or reserve1 > uint112_max:
        raise ValueError("Sync reserve exceeds the Uniswap V2 uint112 limit")
    return reserve0, reserve1


def rpc_request(
    endpoint: str,
    from_block: int,
    to_block: int,
    address_filter: str | list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    """Fetch one block range with retries for transient provider failures."""
    filter_object = {
        "fromBlock": hex(from_block),
        "toBlock": hex(to_block),
        "address": address_filter or reproduction.constants.POOL_ADDRESS,
        "topics": [reproduction.constants.SYNC_TOPIC],
    }
    body = orjson.dumps(
        {
            "jsonrpc": "2.0",
            "id": from_block,
            "method": "eth_getLogs",
            "params": [filter_object],
        }
    )
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "CryptoMixer-reproduction/1.0",
        },
        method="POST",
    )

    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT_SECONDS,
            ) as response:
                payload = orjson.loads(response.read())
            if payload.get("error") is not None:
                raise RuntimeError(f"RPC error: {payload['error']!r}")
            result = payload.get("result")
            if not isinstance(result, list):
                raise TypeError(f"RPC result is not a list: {type(result)!r}")
            return result
        except (
            OSError,
            TimeoutError,
            urllib.error.HTTPError,
            urllib.error.URLError,
            RuntimeError,
            TypeError,
            orjson.JSONDecodeError,
        ) as error:
            last_error = error
            if attempt + 1 >= MAX_ATTEMPTS:
                break
            delay = min(15.0, 1.5 * (2**attempt)) + random.random()
            time.sleep(delay)
    raise RuntimeError(
        f"failed to fetch blocks {from_block}-{to_block} "
        f"after {MAX_ATTEMPTS} attempts: {last_error}"
    )


def normalize_logs(
    logs: list[dict[str, object]],
    from_block: int,
    to_block: int,
) -> polars.DataFrame:
    """Validate RPC logs and convert reserve values to model-ready units."""
    rows: list[dict[str, object]] = []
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
        topics = log["topics"]
        if (
            not isinstance(topics, list)
            or not topics
            or str(topics[0]).lower() != reproduction.constants.SYNC_TOPIC
        ):
            raise ValueError(f"RPC log {row_index} is not a Sync event")
        if str(log["address"]).lower() != reproduction.constants.POOL_ADDRESS:
            raise ValueError(f"RPC log {row_index} came from another pool")
        if bool(log.get("removed", False)):
            raise ValueError(f"RPC log {row_index} is marked as removed")

        block_number = int(str(log["blockNumber"]), 16)
        if not from_block <= block_number <= to_block:
            raise ValueError(
                f"RPC returned block {block_number} outside "
                f"{from_block}-{to_block}"
            )
        reserve0_raw, reserve1_raw = decode_sync_data(str(log["data"]))
        if reserve0_raw == 0 or reserve1_raw == 0:
            raise ValueError(
                f"Sync log at block {block_number} contains a zero reserve"
            )
        rows.append(
            {
                "block_number": block_number,
                "transaction_index": int(
                    str(log["transactionIndex"]), 16
                ),
                "log_index": int(str(log["logIndex"]), 16),
                "transaction_hash": str(log["transactionHash"]).lower(),
                "block_hash": str(log["blockHash"]).lower(),
                "data": str(log["data"]).lower(),
                "reserve0": reserve0_raw
                / (10**reproduction.constants.TOKEN0_DECIMALS),
                "reserve1": reserve1_raw
                / (10**reproduction.constants.TOKEN1_DECIMALS),
            }
        )
    schema = {
        "block_number": polars.Int64,
        "transaction_index": polars.Int64,
        "log_index": polars.Int64,
        "transaction_hash": polars.String,
        "block_hash": polars.String,
        "data": polars.String,
        "reserve0": polars.Float64,
        "reserve1": polars.Float64,
    }
    return polars.DataFrame(rows, schema=schema).sort(
        ["block_number", "transaction_index", "log_index"]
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
    """Fetch and atomically persist one resumable block-range part."""
    output_path = part_path(output_dir, from_block, to_block)
    if output_path.exists():
        frame = polars.read_parquet(output_path)
        return from_block, to_block, frame.height, True

    logs = rpc_request(endpoint, from_block, to_block)
    frame = normalize_logs(logs, from_block, to_block)
    temporary_path = output_path.with_suffix(".parquet.tmp")
    frame.write_parquet(
        temporary_path,
        compression="zstd",
        statistics=True,
    )
    temporary_path.replace(output_path)
    return from_block, to_block, frame.height, False


def block_ranges(
    start_block: int,
    end_block: int,
    chunk_blocks: int,
) -> list[tuple[int, int]]:
    if start_block < 0 or end_block < start_block:
        raise ValueError("invalid block range")
    if chunk_blocks <= 0:
        raise ValueError("chunk size must be positive")
    return [
        (start, min(start + chunk_blocks - 1, end_block))
        for start in range(start_block, end_block + 1, chunk_blocks)
    ]


def backfill(
    endpoint: str,
    output_dir: pathlib.Path,
    start_block: int,
    end_block: int,
    chunk_blocks: int,
    workers: int,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ranges = block_ranges(start_block, end_block, chunk_blocks)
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
                    f"{from_block}-{to_block}: {row_count} Sync logs"
                    f"{' (cached)' if resumed else ''}",
                    flush=True,
                )

    manifest: dict[str, object] = {
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "endpoint": endpoint,
        "pool_address": reproduction.constants.POOL_ADDRESS,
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
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/pool_sync_2022"),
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
        default=DEFAULT_CHUNK_BLOCKS,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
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
        print(f"Sync backfill failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
