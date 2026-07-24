"""Export reconstructed Parquet features to CryptoMixer's pickle contract."""

import argparse
import pathlib
import pickle
import sys

import numpy
import orjson
import polars


BASE_COLUMNS = [
    "block_num",
    "value0",
    "value1",
    "gas_price",
    "gas_used",
    "balance0",
    "balance1",
    "last_balance0",
    "last_balance1",
]
SELF_COLUMNS = [
    "token0_trx_amount_in_sum",
    "token1_trx_amount_in_sum",
    "token0_trx_amount_out_sum",
    "token1_trx_amount_out_sum",
    "trx_num_in_sum",
    "trx_num_out_sum",
]
DEX_PRICE_COLUMNS = [
    "max_dex_token0_price",
    "min_dex_token0_price",
    "mean_dex_token0_price",
    "max_dex_token1_price",
    "min_dex_token1_price",
    "mean_dex_token1_price",
]
EXCHANGE_RATE_COLUMNS = ["exchage_rate"]
VOLATILITY_COLUMNS = [
    *(f"token0_dex_price_volatility{i}" for i in range(7)),
    *(f"token1_dex_price_volatility{i}" for i in range(7)),
]
MARKET_COLUMNS = [
    "last_balance0",
    "last_balance1",
    *DEX_PRICE_COLUMNS,
    *EXCHANGE_RATE_COLUMNS,
    *VOLATILITY_COLUMNS,
]
CIRCLE_ARBITRAGE_COLUMNS = [
    "one_reward_for_token0",
    "one_reward_for_token1",
    "max_ex_for_token0",
    "max_ex_for_token1",
    "ifa2b_best_ex_for_token0",
    "ifa2b_best_ex_for_token1",
    "ifb2a_best_ex_for_token0",
    "ifb2a_best_ex_for_token1",
]
OTHER_USER_COLUMNS = [f"other_inform{i}" for i in range(13)]
CEX_COLUMNS = [
    *(f"token0_cex_price_volatility{i}" for i in range(7)),
    *(f"token0_cex_price_last{i}block" for i in range(1, 46)),
]
ALL_COLUMNS = [
    *BASE_COLUMNS,
    *SELF_COLUMNS,
    *DEX_PRICE_COLUMNS,
    *EXCHANGE_RATE_COLUMNS,
    *VOLATILITY_COLUMNS,
    *CIRCLE_ARBITRAGE_COLUMNS,
    *OTHER_USER_COLUMNS,
    *CEX_COLUMNS,
]
DISABLED_OPTIONAL_COLUMNS = [
    *CIRCLE_ARBITRAGE_COLUMNS,
    *OTHER_USER_COLUMNS,
    *CEX_COLUMNS,
]


def assemble_rows(
    samples: polars.DataFrame,
    market_features: polars.DataFrame,
) -> polars.DataFrame:
    required_sample_columns = {
        "user_address",
        "block_number",
        "label",
        "value0",
        "value1",
        "gas_price",
        "gas_used",
        *SELF_COLUMNS,
    }
    missing_samples = sorted(
        required_sample_columns.difference(samples.columns)
    )
    if missing_samples:
        raise ValueError(
            f"sample frame is missing columns: {missing_samples}"
        )
    required_market_columns = {
        "block_number",
        *MARKET_COLUMNS,
    }
    missing_market = sorted(
        required_market_columns.difference(market_features.columns)
    )
    if missing_market:
        raise ValueError(
            f"market frame is missing columns: {missing_market}"
        )
    if market_features["block_number"].is_duplicated().any():
        raise ValueError("market frame contains duplicate block rows")

    joined = samples.join(
        market_features.select("block_number", *MARKET_COLUMNS),
        on="block_number",
        how="left",
        validate="m:1",
    ).with_columns(
        polars.col("block_number")
        .cast(polars.Float64)
        .alias("block_num"),
        polars.col("last_balance0").alias("balance0"),
        polars.col("last_balance1").alias("balance1"),
        *(
            polars.lit(0.0).alias(name)
            for name in DISABLED_OPTIONAL_COLUMNS
        ),
    )
    required_output_columns = [
        "user_address",
        "block_number",
        "label",
        *ALL_COLUMNS,
    ]
    null_counts = {
        name: int(joined[name].null_count())
        for name in required_output_columns
        if joined[name].null_count() != 0
    }
    if null_counts:
        raise ValueError(f"joined features contain nulls: {null_counts}")
    return joined.select(*required_output_columns).sort(
        ["user_address", "block_number"]
    )


def build_pickle_objects(
    rows: polars.DataFrame,
) -> tuple[dict[str, dict[str, numpy.ndarray]], dict[int, numpy.ndarray]]:
    user_data: dict[str, dict[str, numpy.ndarray]] = {}
    for user_frame in rows.partition_by(
        "user_address",
        maintain_order=True,
    ):
        user_address = str(user_frame["user_address"][0])
        data = user_frame.select(*ALL_COLUMNS).to_numpy().astype(
            numpy.float32,
            copy=False,
        )
        labels = user_frame["label"].to_numpy().astype(
            numpy.float32,
            copy=False,
        )
        if not numpy.isfinite(data).all():
            raise ValueError(
                f"user {user_address} contains non-finite feature values"
            )
        user_data[user_address] = {
            "data": data,
            "label": labels,
        }

    positive_market = (
        rows.filter(polars.col("label") == 1)
        .select("block_number", *MARKET_COLUMNS)
        .unique(subset=["block_number"])
        .sort("block_number")
    )
    market_info: dict[int, numpy.ndarray] = {}
    for row in positive_market.iter_rows(named=True):
        block_number = int(row["block_number"])
        values = numpy.asarray(
            [row[name] for name in MARKET_COLUMNS],
            dtype=numpy.float32,
        )
        if not numpy.isfinite(values).all():
            raise ValueError(
                f"block {block_number} contains non-finite market values"
            )
        market_info[block_number] = values
    return user_data, market_info


def _write_pickle_atomic(path: pathlib.Path, value: object) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as output_file:
        pickle.dump(value, output_file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(path)


def build_artifacts(
    samples_path: pathlib.Path,
    market_path: pathlib.Path,
    output_dir: pathlib.Path,
    max_users: int | None = None,
) -> dict[str, object]:
    user_output = output_dir / "user_transaction_data.dat"
    market_output = output_dir / "additional_market_info.dat"
    existing = [
        str(path) for path in (user_output, market_output) if path.exists()
    ]
    if existing:
        raise FileExistsError(f"output already exists: {existing}")

    samples = polars.read_parquet(samples_path)
    if max_users is not None:
        if max_users <= 0:
            raise ValueError("max_users must be positive")
        selected_users = (
            samples.filter(polars.col("label") == 1)
            .group_by("user_address")
            .agg(polars.len().alias("positive_rows"))
            .sort(
                ["positive_rows", "user_address"],
                descending=[True, False],
            )
            .head(max_users)
            .select("user_address")
        )
        samples = samples.join(
            selected_users,
            on="user_address",
            how="semi",
        )
    market = polars.read_parquet(market_path)
    rows = assemble_rows(samples, market)
    user_data, market_info = build_pickle_objects(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_pickle_atomic(user_output, user_data)
    _write_pickle_atomic(market_output, market_info)

    manifest = {
        "output_dir": str(output_dir),
        "user_count": len(user_data),
        "sample_candidate_rows": rows.height,
        "positive_rows": int(rows["label"].eq(1).sum()),
        "negative_candidate_rows": int(rows["label"].eq(0).sum()),
        "positive_market_blocks": len(market_info),
        "all_column_count": len(ALL_COLUMNS),
        "market_column_count": len(MARKET_COLUMNS),
        "max_users": max_users,
        "disabled_optional_columns": DISABLED_OPTIONAL_COLUMNS,
    }
    (output_dir / "manifest.json").write_bytes(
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
        "--market",
        type=pathlib.Path,
        default=pathlib.Path(
            "data/processed/market_features_2022.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/official_reproduction"),
    )
    parser.add_argument("--max-users", type=int)
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    try:
        manifest = build_artifacts(
            arguments.samples.resolve(),
            arguments.market.resolve(),
            arguments.output_dir.resolve(),
            arguments.max_users,
        )
    except Exception as error:
        print(f"official data export failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
