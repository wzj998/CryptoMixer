"""Build previous-block CryptoMixer market features from V2 Sync history."""

import argparse
import pathlib
import sys

import orjson
import polars

import reproduction.constants


# The paper exposes seven volatility columns and defines volatility as current
# price divided by an average price over a period, but does not publish the
# seven periods. Geometric block windows are an explicit reproducible
# approximation; changing them does not require re-downloading raw data.
VOLATILITY_HORIZONS_BLOCKS = (1, 2, 4, 8, 16, 32, 64)


def _require_columns(
    frame: polars.DataFrame,
    names: tuple[str, ...],
    frame_name: str,
) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {missing}")


def _last_by_block(
    frame: polars.DataFrame,
    value_columns: tuple[str, ...],
) -> polars.DataFrame:
    return (
        frame.sort(["block_number", "transaction_index", "log_index"])
        .group_by("block_number", maintain_order=True)
        .agg(*(polars.col(name).last() for name in value_columns))
    )


def _target_pool_price_events(
    target_sync: polars.DataFrame,
) -> polars.DataFrame:
    states = _last_by_block(target_sync, ("reserve0", "reserve1"))
    return states.select(
        "block_number",
        (polars.col("reserve0") / polars.col("reserve1")).alias(
            "weth_price_usd"
        ),
    )


def _pool_price_events(
    pool_address: str,
    target_sync: polars.DataFrame,
    reference_sync: polars.DataFrame,
) -> polars.DataFrame:
    if pool_address == reproduction.constants.POOL_ADDRESS:
        return _target_pool_price_events(target_sync)
    pool_events = reference_sync.filter(
        polars.col("pool_address") == pool_address
    )
    if pool_events.is_empty():
        raise ValueError(f"no Sync events found for pool {pool_address}")
    return _last_by_block(pool_events, ("weth_price_usd",))


def build_market_features(
    target_blocks: polars.Series,
    target_sync: polars.DataFrame,
    reference_sync: polars.DataFrame,
    volatility_horizons: tuple[int, ...] = VOLATILITY_HORIZONS_BLOCKS,
) -> polars.DataFrame:
    """Construct market features at block T using state no later than T-1."""
    _require_columns(
        target_sync,
        (
            "block_number",
            "transaction_index",
            "log_index",
            "reserve0",
            "reserve1",
        ),
        "target Sync frame",
    )
    _require_columns(
        reference_sync,
        (
            "block_number",
            "transaction_index",
            "log_index",
            "pool_address",
            "weth_price_usd",
        ),
        "reference Sync frame",
    )
    if not volatility_horizons or any(
        horizon <= 0 for horizon in volatility_horizons
    ):
        raise ValueError("volatility horizons must be positive")

    unique_target_blocks = (
        polars.DataFrame(
            {
                "block_number": target_blocks.cast(
                    polars.Int64,
                    strict=True,
                )
            }
        )
        .unique()
        .sort("block_number")
        .with_columns(
            (polars.col("block_number") - 1).alias("market_block")
        )
    )
    if unique_target_blocks.is_empty():
        raise ValueError("target block list is empty")

    first_required_block = int(
        unique_target_blocks["market_block"].min()
    ) - max(volatility_horizons) + 1
    last_required_block = int(unique_target_blocks["market_block"].max())
    blocks = polars.DataFrame(
        {
            "market_block": polars.int_range(
                first_required_block,
                last_required_block + 1,
                dtype=polars.Int64,
                eager=True,
            )
        }
    )

    target_states = _last_by_block(
        target_sync,
        ("reserve0", "reserve1"),
    ).rename(
        {
            "block_number": "state_block",
            "reserve0": "last_balance0",
            "reserve1": "last_balance1",
        }
    )
    market = blocks.join_asof(
        target_states,
        left_on="market_block",
        right_on="state_block",
        strategy="backward",
    ).drop("state_block")

    price_columns: list[str] = []
    for pool_address, pool in (
        reproduction.constants.STABLE_WETH_POOLS.items()
    ):
        stable_symbol = str(pool["stable_symbol"])
        price_column = f"weth_price_{stable_symbol.lower()}"
        price_columns.append(price_column)
        price_events = _pool_price_events(
            pool_address,
            target_sync,
            reference_sync,
        ).rename(
            {
                "block_number": "price_block",
                "weth_price_usd": price_column,
            }
        )
        market = market.join_asof(
            price_events,
            left_on="market_block",
            right_on="price_block",
            strategy="backward",
        ).drop("price_block")

    required_state_columns = [
        "last_balance0",
        "last_balance1",
        *price_columns,
    ]
    unavailable = {
        name: int(market[name].null_count())
        for name in required_state_columns
        if market[name].null_count() != 0
    }
    if unavailable:
        raise ValueError(
            "market state is unavailable in the required lookback: "
            f"{unavailable}"
        )
    non_positive = market.select(
        polars.any_horizontal(
            *(polars.col(name) <= 0 for name in required_state_columns)
        ).sum()
    ).item()
    if non_positive:
        raise ValueError(
            f"market state contains {non_positive} non-positive rows"
        )

    market = market.with_columns(
        polars.lit(1.0).alias("max_dex_token0_price"),
        polars.lit(1.0).alias("min_dex_token0_price"),
        polars.lit(1.0).alias("mean_dex_token0_price"),
        polars.max_horizontal(*price_columns).alias(
            "max_dex_token1_price"
        ),
        polars.min_horizontal(*price_columns).alias(
            "min_dex_token1_price"
        ),
        polars.mean_horizontal(*price_columns).alias(
            "mean_dex_token1_price"
        ),
        (
            polars.col("last_balance0") / polars.col("last_balance1")
        ).alias("exchage_rate"),
    )
    volatility_expressions: list[polars.Expr] = []
    for index, horizon in enumerate(volatility_horizons):
        volatility_expressions.extend(
            [
                polars.lit(1.0).alias(
                    f"token0_dex_price_volatility{index}"
                ),
                (
                    polars.col("mean_dex_token1_price")
                    / polars.col("mean_dex_token1_price").rolling_mean(
                        window_size=horizon,
                        min_samples=horizon,
                    )
                ).alias(f"token1_dex_price_volatility{index}"),
            ]
        )
    market = market.with_columns(*volatility_expressions)

    feature_columns = [
        "last_balance0",
        "last_balance1",
        "max_dex_token0_price",
        "min_dex_token0_price",
        "mean_dex_token0_price",
        "max_dex_token1_price",
        "min_dex_token1_price",
        "mean_dex_token1_price",
        "exchage_rate",
        *[
            f"token0_dex_price_volatility{index}"
            for index in range(len(volatility_horizons))
        ],
        *[
            f"token1_dex_price_volatility{index}"
            for index in range(len(volatility_horizons))
        ],
    ]
    result = unique_target_blocks.join(
        market.select("market_block", *feature_columns),
        on="market_block",
        how="left",
        validate="1:1",
    )
    unavailable_result = {
        name: int(result[name].null_count())
        for name in feature_columns
        if result[name].null_count() != 0
    }
    if unavailable_result:
        raise ValueError(
            "target market features are unavailable: "
            f"{unavailable_result}"
        )
    return result.select(
        "block_number",
        "market_block",
        *feature_columns,
    )


def load_parts(input_dir: pathlib.Path) -> polars.DataFrame:
    part_paths = sorted(input_dir.glob("part-*.parquet"))
    if not part_paths:
        raise FileNotFoundError(f"no Parquet parts found under {input_dir}")
    return polars.read_parquet(part_paths)


def build_artifact(
    samples_path: pathlib.Path,
    target_sync_dir: pathlib.Path,
    reference_sync_dir: pathlib.Path,
    output_path: pathlib.Path,
) -> dict[str, object]:
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    samples = polars.read_parquet(samples_path)
    _require_columns(samples, ("block_number",), "sample frame")
    target_sync = load_parts(target_sync_dir)
    reference_sync = load_parts(reference_sync_dir)
    result = build_market_features(
        samples["block_number"],
        target_sync,
        reference_sync,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".parquet.tmp")
    result.write_parquet(
        temporary_path,
        compression="zstd",
        statistics=True,
    )
    temporary_path.replace(output_path)
    manifest = {
        "output_path": str(output_path),
        "row_count": result.height,
        "first_target_block": int(result["block_number"].min()),
        "last_target_block": int(result["block_number"].max()),
        "feature_count": result.width - 2,
        "volatility_horizons_blocks": list(
            VOLATILITY_HORIZONS_BLOCKS
        ),
        "volatility_horizon_status": (
            "explicit approximation; the paper does not publish its "
            "seven averaging periods"
        ),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_bytes(
        orjson.dumps(manifest, option=orjson.OPT_INDENT_2)
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=pathlib.Path,
        default=pathlib.Path(
            "data/processed/sample_candidates_2022.parquet"
        ),
    )
    parser.add_argument(
        "--target-sync-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/pool_sync_2022"),
    )
    parser.add_argument(
        "--reference-sync-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/reference_pool_sync_2022"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(
            "data/processed/market_features_2022.parquet"
        ),
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    try:
        manifest = build_artifact(
            arguments.samples.resolve(),
            arguments.target_sync_dir.resolve(),
            arguments.reference_sync_dir.resolve(),
            arguments.output.resolve(),
        )
    except Exception as error:
        print(f"market feature build failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
