"""Compare sparse and upstream dense dataset samples on real exported data."""

import argparse
import copy
import pathlib
import pickle
import random
import time

import numpy
import orjson

import mylab.data
import mylab.sparse_data
import train_cryptomixer


def _time_bounds(
    user_data: dict[str, dict[str, numpy.ndarray]],
) -> tuple[float, float]:
    first = min(
        float(value["data"][:, 0].min())
        for value in user_data.values()
    )
    last = max(
        float(value["data"][:, 0].max())
        for value in user_data.values()
    )
    return first, last


def verify(
    data_root: pathlib.Path,
    sample_count: int,
) -> dict[str, object]:
    with (data_root / "user_transaction_data.dat").open("rb") as file:
        source_user_data = pickle.load(file)
    with (data_root / "additional_market_info.dat").open("rb") as file:
        market_info = pickle.load(file)
    with (data_root / "mean.npy").open("rb") as file:
        mean = pickle.load(file)
    with (data_root / "std.npy").open("rb") as file:
        std = pickle.load(file)

    arguments = train_cryptomixer.args
    arguments.use_sparse_loader = False
    start_time, end_time = _time_bounds(source_user_data)

    random.seed(1)
    dense_started = time.perf_counter()
    dense = mylab.data.get_train_test_data(
        copy.deepcopy(source_user_data),
        mean,
        std,
        start_time,
        end_time,
        arguments,
        copy.deepcopy(market_info),
    )
    dense_seconds = time.perf_counter() - dense_started

    random.seed(1)
    sparse_started = time.perf_counter()
    sparse = mylab.sparse_data.get_train_test_data_sparse(
        copy.deepcopy(source_user_data),
        mean,
        std,
        start_time,
        end_time,
        arguments,
        copy.deepcopy(market_info),
    )
    sparse_seconds = time.perf_counter() - sparse_started

    if dense[3] != sparse[3]:
        raise AssertionError("zero-variance feature indexes differ")

    compared = 0
    maximum_x_difference = 0.0
    maximum_xn_difference = 0.0
    for dense_split, sparse_split in zip(dense[:3], sparse[:3]):
        if len(dense_split) != len(sparse_split):
            raise AssertionError("dense and sparse split lengths differ")
        take = min(sample_count, len(dense_split))
        indices = numpy.unique(
            numpy.linspace(
                0,
                len(dense_split) - 1,
                num=take,
                dtype=numpy.int64,
            )
        )
        for index in indices:
            dense_x, dense_xn, dense_y = dense_split[int(index)]
            sparse_x, sparse_xn, sparse_y = sparse_split[int(index)]
            if dense_x.shape != sparse_x.shape:
                raise AssertionError(
                    f"sample {index} history shapes differ: "
                    f"{dense_x.shape} != {sparse_x.shape}"
                )
            x_difference = float(
                numpy.max(numpy.abs(dense_x - sparse_x))
            )
            xn_difference = float(
                numpy.max(numpy.abs(dense_xn - sparse_xn))
            )
            maximum_x_difference = max(
                maximum_x_difference,
                x_difference,
            )
            maximum_xn_difference = max(
                maximum_xn_difference,
                xn_difference,
            )
            numpy.testing.assert_allclose(
                sparse_x,
                dense_x,
                rtol=0,
                atol=1e-5,
            )
            numpy.testing.assert_allclose(
                sparse_xn,
                dense_xn,
                rtol=0,
                atol=1e-5,
            )
            numpy.testing.assert_array_equal(sparse_y, dense_y)
            compared += 1

    dense_bytes = int(dense[0].all_data_array.nbytes)
    sparse_bytes = int(sparse[0].storage.nbytes)
    return {
        "data_root": str(data_root),
        "dense_build_seconds": dense_seconds,
        "sparse_build_seconds": sparse_seconds,
        "dense_primary_array_bytes": dense_bytes,
        "sparse_storage_bytes": sparse_bytes,
        "storage_reduction_ratio": dense_bytes / sparse_bytes,
        "compared_samples": compared,
        "maximum_x_absolute_difference": maximum_x_difference,
        "maximum_xn_absolute_difference": maximum_xn_difference,
        "split_lengths": [len(split) for split in sparse[:3]],
        "status": "equivalent",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=pathlib.Path,
        default=pathlib.Path("data/official_smoke"),
    )
    parser.add_argument("--samples-per-split", type=int, default=128)
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    result = verify(
        arguments.data_root.resolve(),
        arguments.samples_per_split,
    )
    print(orjson.dumps(result, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
