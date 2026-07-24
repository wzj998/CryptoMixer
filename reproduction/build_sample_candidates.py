"""Create one deterministic negative candidate between positive user blocks."""

import argparse
import hashlib
import pathlib
import sys

import orjson
import polars


ACTION_COLUMNS = (
    "value0",
    "value1",
    "gas_price",
    "gas_used",
    "ethereum_transactions",
    "pool_swap_events",
    "token0_trx_amount_in_sum",
    "token1_trx_amount_in_sum",
    "token0_trx_amount_out_sum",
    "token1_trx_amount_out_sum",
    "trx_num_in_sum",
    "trx_num_out_sum",
)


def deterministic_negative_block(
    user_address: str,
    previous_block: int,
    next_block: int,
    seed: int,
) -> int | None:
    """Select a stable interior block without relying on Python hash state."""
    gap = next_block - previous_block - 1
    if gap <= 0:
        return None
    payload = (
        f"{seed}:{user_address.lower()}:{previous_block}:{next_block}"
    ).encode("utf-8")
    value = int.from_bytes(
        hashlib.blake2b(payload, digest_size=8).digest(),
        byteorder="big",
    )
    return previous_block + 1 + (value % gap)


def build_candidates(
    positive_rows: polars.DataFrame,
    seed: int,
) -> polars.DataFrame:
    required = {"user_address", "block_number", "label", *ACTION_COLUMNS}
    missing = sorted(required.difference(positive_rows.columns))
    if missing:
        raise ValueError(f"positive rows are missing columns: {missing}")
    if positive_rows["label"].ne(1).any():
        raise ValueError("input contains rows that are not positive samples")
    if positive_rows.select(
        polars.struct(["user_address", "block_number"])
        .is_duplicated()
        .any()
    ).item():
        raise ValueError("input contains duplicate user-block rows")

    positives = positive_rows.select(
        "user_address",
        "block_number",
        *ACTION_COLUMNS,
        polars.col("label").cast(polars.Int8),
    ).sort(["user_address", "block_number"])

    negative_rows: list[dict[str, object]] = []
    for user_frame in positives.partition_by(
        "user_address",
        maintain_order=True,
    ):
        user_address = str(user_frame["user_address"][0])
        blocks = user_frame["block_number"].to_list()
        for previous_block, next_block in zip(blocks, blocks[1:]):
            negative_block = deterministic_negative_block(
                user_address,
                int(previous_block),
                int(next_block),
                seed,
            )
            if negative_block is None:
                continue
            row: dict[str, object] = {
                "user_address": user_address,
                "block_number": negative_block,
                "label": 0,
            }
            for name in ACTION_COLUMNS:
                # This row is explicitly a no-pool-transaction sample, so
                # action amounts and counts are confirmed zero, not missing.
                row[name] = 0.0
            negative_rows.append(row)

    negative_schema = positives.schema
    negatives = polars.DataFrame(
        negative_rows,
        schema=negative_schema,
    )
    result = polars.concat([positives, negatives], how="vertical").sort(
        ["user_address", "block_number", "label"]
    )
    if result.select(
        polars.struct(["user_address", "block_number"])
        .is_duplicated()
        .any()
    ).item():
        raise ValueError(
            "negative candidate collided with a positive user block"
        )
    return result


def build_artifact(
    input_path: pathlib.Path,
    output_path: pathlib.Path,
    seed: int,
) -> dict[str, object]:
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    positives = polars.read_parquet(input_path)
    result = build_candidates(positives, seed)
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
        "seed": seed,
        "positive_rows": int(result["label"].eq(1).sum()),
        "negative_candidate_rows": int(result["label"].eq(0).sum()),
        "user_count": result["user_address"].n_unique(),
        "first_block": int(result["block_number"].min()),
        "last_block": int(result["block_number"].max()),
        "negative_selection": (
            "one deterministic uniform interior block per positive pair; "
            "the official loader subsequently retains each candidate with "
            "probability 0.5"
        ),
    }
    output_path.with_suffix(".manifest.json").write_bytes(
        orjson.dumps(manifest, option=orjson.OPT_INDENT_2)
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        default=pathlib.Path(
            "data/processed/user_blocks_enriched_2022.parquet"
        ),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(
            "data/processed/sample_candidates_2022.parquet"
        ),
    )
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    try:
        manifest = build_artifact(
            arguments.input.resolve(),
            arguments.output.resolve(),
            arguments.seed,
        )
    except Exception as error:
        print(f"sample candidate build failed: {error}", file=sys.stderr)
        return 1
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
