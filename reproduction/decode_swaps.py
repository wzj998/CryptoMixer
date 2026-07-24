"""Decode Uniswap V2 Swap logs and aggregate them to user-block samples."""

import argparse
import pathlib
import sys

import orjson
import polars

import reproduction.constants


SWAP_WORDS = 4
WORD_HEX_CHARS = 64
SWAP_DATA_HEX_CHARS = SWAP_WORDS * WORD_HEX_CHARS


def decode_swap_data(data: str) -> tuple[int, int, int, int]:
    """Decode amount0In, amount1In, amount0Out, amount1Out."""
    if not isinstance(data, str):
        raise TypeError(f"Swap data must be text, received {type(data)!r}")
    payload = data[2:] if data.startswith("0x") else data
    if len(payload) != SWAP_DATA_HEX_CHARS:
        raise ValueError(
            "Uniswap V2 Swap data must contain exactly four uint256 words; "
            f"received {len(payload)} hex characters"
        )
    try:
        values = tuple(
            int(payload[offset : offset + WORD_HEX_CHARS], 16)
            for offset in range(0, SWAP_DATA_HEX_CHARS, WORD_HEX_CHARS)
        )
    except ValueError as error:
        raise ValueError("Swap data contains non-hexadecimal characters") from error
    if len(values) != SWAP_WORDS:
        raise AssertionError("internal Swap decoder word-count error")
    return values


def decode_events(frame: polars.DataFrame) -> polars.DataFrame:
    """Add raw signed token flows to a raw Swap-event frame."""
    decoded = frame["data"].map_elements(
        lambda value: [
            float(word) for word in decode_swap_data(value)
        ],
        # Raw uint256 words can exceed Int64/UInt64. The lossless hexadecimal
        # source remains in `data`; model features use floating point anyway.
        return_dtype=polars.List(polars.Float64),
    )
    return frame.with_columns(
        decoded.list.get(0).alias("amount0_in_raw"),
        decoded.list.get(1).alias("amount1_in_raw"),
        decoded.list.get(2).alias("amount0_out_raw"),
        decoded.list.get(3).alias("amount1_out_raw"),
    ).with_columns(
        (
            polars.col("amount0_in_raw")
            - polars.col("amount0_out_raw")
        ).alias("value0_raw"),
        (
            polars.col("amount1_in_raw")
            - polars.col("amount1_out_raw")
        ).alias("value1_raw"),
    )


def aggregate_user_blocks(events: polars.DataFrame) -> polars.DataFrame:
    """Collapse duplicate Swap events and transactions at user-block granularity."""
    decoded = decode_events(events)
    transaction_flows = (
        decoded.group_by(
            [
                "user_address",
                "transaction_hash",
                "block_number",
                "block_timestamp",
                "transaction_index",
                "gas_price",
                "gas_used",
            ]
        )
        .agg(
            polars.col("value0_raw").sum(),
            polars.col("value1_raw").sum(),
            polars.len().alias("pool_swap_events"),
        )
        .sort(["block_number", "transaction_index", "user_address"])
        .with_columns(
            polars.when(polars.col("value0_raw") > 0)
            .then(polars.col("value0_raw"))
            .otherwise(0.0)
            .alias("token0_trx_amount_in_raw"),
            polars.when(polars.col("value1_raw") > 0)
            .then(polars.col("value1_raw"))
            .otherwise(0.0)
            .alias("token1_trx_amount_in_raw"),
            polars.when(polars.col("value0_raw") < 0)
            .then(-polars.col("value0_raw"))
            .otherwise(0.0)
            .alias("token0_trx_amount_out_raw"),
            polars.when(polars.col("value1_raw") < 0)
            .then(-polars.col("value1_raw"))
            .otherwise(0.0)
            .alias("token1_trx_amount_out_raw"),
        )
    )
    return (
        transaction_flows.group_by(
            ["user_address", "block_number", "block_timestamp"]
        )
        .agg(
            polars.col("value0_raw").sum(),
            polars.col("value1_raw").sum(),
            polars.col("gas_price").mean().alias("gas_price"),
            polars.col("gas_used").sum().alias("gas_used"),
            polars.len().alias("ethereum_transactions"),
            polars.col("pool_swap_events").sum(),
            polars.col("token0_trx_amount_in_raw").sum(),
            polars.col("token1_trx_amount_in_raw").sum(),
            polars.col("token0_trx_amount_out_raw").sum(),
            polars.col("token1_trx_amount_out_raw").sum(),
            (polars.col("value0_raw") > 0)
            .sum()
            .alias("trx_num_in_sum"),
            (polars.col("value0_raw") < 0)
            .sum()
            .alias("trx_num_out_sum"),
        )
        .with_columns(
            (
                polars.col("value0_raw")
                / (10**reproduction.constants.TOKEN0_DECIMALS)
            ).alias("value0"),
            (
                polars.col("value1_raw")
                / (10**reproduction.constants.TOKEN1_DECIMALS)
            ).alias("value1"),
            (
                polars.col("token0_trx_amount_in_raw")
                / (10**reproduction.constants.TOKEN0_DECIMALS)
            ).alias("token0_trx_amount_in_sum"),
            (
                polars.col("token1_trx_amount_in_raw")
                / (10**reproduction.constants.TOKEN1_DECIMALS)
            ).alias("token1_trx_amount_in_sum"),
            (
                polars.col("token0_trx_amount_out_raw")
                / (10**reproduction.constants.TOKEN0_DECIMALS)
            ).alias("token0_trx_amount_out_sum"),
            (
                polars.col("token1_trx_amount_out_raw")
                / (10**reproduction.constants.TOKEN1_DECIMALS)
            ).alias("token1_trx_amount_out_sum"),
            polars.lit(1, dtype=polars.Int8).alias("label"),
        )
        .sort(["block_number", "user_address"])
    )


def build_user_blocks(
    input_dir: pathlib.Path,
    output_path: pathlib.Path,
) -> dict[str, object]:
    """Decode all raw parts and write one local user-block Parquet artifact."""
    part_paths = sorted(input_dir.glob("part-*.parquet"))
    if not part_paths:
        raise FileNotFoundError(f"no Parquet parts found under {input_dir}")
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")

    events = polars.read_parquet(part_paths)
    user_blocks = aggregate_user_blocks(events)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".parquet.tmp")
    user_blocks.write_parquet(
        temporary_path,
        compression="zstd",
        statistics=True,
    )
    temporary_path.replace(output_path)

    return {
        "input_event_rows": events.height,
        "output_user_block_rows": user_blocks.height,
        "user_count": user_blocks["user_address"].n_unique(),
        "first_block": int(user_blocks["block_number"].min()),
        "last_block": int(user_blocks["block_number"].max()),
        "output_path": str(output_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/active_user_swaps_2022"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("data/processed/user_blocks_2022.parquet"),
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    try:
        result = build_user_blocks(
            input_dir=arguments.input_dir.resolve(),
            output_path=arguments.output.resolve(),
        )
    except Exception as error:
        print(f"decode failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(result, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
