"""Run the paper's three reported random seeds with resumable outputs."""

import argparse
import datetime
import os
import pathlib
import subprocess
import sys

import numpy
import orjson


PAPER_METRICS = {
    "auroc": "val_roauc",
    "precision": "val_precision",
    "recall": "val_recall",
    "f1": "val_f1Score",
}


def _load_completed_summary(path: pathlib.Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    payload = orjson.loads(path.read_bytes())
    result = payload.get("result")
    if not isinstance(result, dict):
        return None
    if not all(name in result for name in PAPER_METRICS.values()):
        return None
    return payload


def _write_atomic(path: pathlib.Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_bytes(
        orjson.dumps(value, option=orjson.OPT_INDENT_2)
    )
    temporary_path.replace(path)


def _aggregate(
    data_root: pathlib.Path,
    seeds: list[int],
) -> dict[str, object] | None:
    summaries: list[dict[str, object]] = []
    for seed in seeds:
        summary = _load_completed_summary(
            data_root / "result" / f"paper_seed_{seed}.json"
        )
        if summary is None:
            return None
        summaries.append(summary)

    aggregate_metrics: dict[str, dict[str, float]] = {}
    for output_name, result_name in PAPER_METRICS.items():
        values = numpy.asarray(
            [
                float(summary["result"][result_name])
                for summary in summaries
            ],
            dtype=numpy.float64,
        )
        aggregate_metrics[output_name] = {
            "mean": float(numpy.mean(values)),
            "std": float(numpy.std(values)),
        }

    aggregate = {
        "seeds": seeds,
        "metrics": aggregate_metrics,
        "runs": summaries,
    }
    _write_atomic(data_root / "result" / "paper_aggregate.json", aggregate)
    return aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=pathlib.Path,
        default=pathlib.Path("data/official_reproduction"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    data_root = arguments.data_root.resolve()
    repository_root = pathlib.Path(__file__).resolve().parents[1]
    logs_root = data_root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    for seed in arguments.seeds:
        summary_path = data_root / "result" / f"paper_seed_{seed}.json"
        if not arguments.force and _load_completed_summary(summary_path):
            print(f"seed {seed}: completed result exists, skipping")
            continue

        command = [
            sys.executable,
            "-u",
            "train_cryptomixer.py",
            "--data-root-dir",
            str(data_root),
            "--device",
            arguments.device,
            "--seed",
            str(seed),
            "--epochs",
            str(arguments.epochs),
            "--batch-size",
            "256",
            "--num-workers",
            str(arguments.num_workers),
            "--pin-memory",
            "--sparse-loader",
            "--keep-all-users",
            "--no-progress",
        ]
        log_path = logs_root / f"paper_seed_{seed}.log"
        print(f"seed {seed}: starting; log={log_path}")
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUNBUFFERED"] = "1"
        with log_path.open("ab") as log_file:
            timestamp = datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat()
            log_file.write(
                f"\n=== run started {timestamp} UTC ===\n".encode("utf-8")
            )
            log_file.flush()
            completed = subprocess.run(
                command,
                cwd=repository_root,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            print(
                f"seed {seed}: failed with exit code "
                f"{completed.returncode}; see {log_path}",
                file=sys.stderr,
            )
            return completed.returncode
        if _load_completed_summary(summary_path) is None:
            print(
                f"seed {seed}: process succeeded but summary is unavailable",
                file=sys.stderr,
            )
            return 3
        print(f"seed {seed}: completed")

    aggregate = _aggregate(data_root, arguments.seeds)
    if aggregate is not None:
        print(
            orjson.dumps(
                aggregate["metrics"],
                option=orjson.OPT_INDENT_2,
            ).decode("utf-8")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
