"""Run a bounded CUDA training benchmark with the full sparse dataset."""

import argparse
import ctypes
import os
import pathlib
import time

import numpy
import orjson
import torch

import train_cryptomixer


def _process_memory() -> dict[str, int]:
    if os.name != "nt":
        return {}

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCountersEx),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    success = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not success:
        return {}
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        "private_bytes": int(counters.PrivateUsage),
    }


def _configure(
    data_root: pathlib.Path,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> object:
    arguments = train_cryptomixer.args
    arguments.data_root_dir = str(data_root)
    arguments.device = "cuda:0"
    arguments.batch_size = batch_size
    arguments.num_workers = num_workers
    arguments.pin_memory = pin_memory
    arguments.use_sparse_loader = True
    # The exported cohort was already filtered by at least 100 distinct
    # Ethereum transactions. Reapplying the upstream row-count filter after
    # user-block aggregation would incorrectly remove 13 of the 812 users.
    arguments.use_drop_data = False
    arguments.use_market_mixing = True
    arguments.use_user_mixing = True
    arguments.use_time_mixing = True
    arguments.use_interp = True
    arguments.model = "cryptomixer"
    arguments.data_y_mode = "trx_or_not"
    arguments.save_path = str(data_root / "model_log")
    arguments.result_root_dir = str(data_root / "result")
    arguments.figure_path = str(data_root / "loss_fig")
    return arguments


def benchmark(
    data_root: pathlib.Path,
    batch_size: int,
    batches: int,
    num_workers: int,
    pin_memory: bool,
    warmup_batches: int,
) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    arguments = _configure(
        data_root,
        batch_size,
        num_workers,
        pin_memory,
    )

    preparation_started = time.perf_counter()
    train_loader, _, _ = train_cryptomixer.get_data()
    preparation_seconds = time.perf_counter() - preparation_started
    storage = train_loader.dataset.storage
    memory_after_preparation = _process_memory()

    model, loss_function, optimizer, _, _, _ = (
        train_cryptomixer.get_model()
    )
    device = torch.device(arguments.device)
    model.to(device)
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    data_seconds: list[float] = []
    transfer_seconds: list[float] = []
    compute_seconds: list[float] = []
    batch_people: list[int] = []
    batch_samples: list[int] = []
    loss_values: list[float] = []
    iterator = iter(train_loader)
    benchmark_started = time.perf_counter()

    for _ in range(batches):
        data_started = time.perf_counter()
        batch = next(iterator)
        data_seconds.append(time.perf_counter() - data_started)
        batch_people.append(int(batch[0].shape[1]))
        batch_samples.append(int(batch[0].shape[0]))

        transfer_started = time.perf_counter()
        model_input = [
            value.to(device, non_blocking=pin_memory)
            for value in batch[:-1]
        ]
        y_true = batch[-1].to(device, non_blocking=pin_memory)
        torch.cuda.synchronize(device)
        transfer_seconds.append(time.perf_counter() - transfer_started)

        compute_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(*model_input)
        loss = loss_function(prediction, y_true)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        compute_seconds.append(time.perf_counter() - compute_started)
        loss_values.append(float(loss.detach().cpu()))

    wall_seconds = time.perf_counter() - benchmark_started
    memory_after_benchmark = _process_memory()
    steady_start = min(warmup_batches, batches - 1)
    steady_data = data_seconds[steady_start:]
    steady_transfer = transfer_seconds[steady_start:]
    steady_compute = compute_seconds[steady_start:]
    steady_batch_total = (
        numpy.asarray(steady_data)
        + numpy.asarray(steady_transfer)
        + numpy.asarray(steady_compute)
    )
    train_batches_per_epoch = len(train_loader)

    dense_primary_bytes = (
        len(storage.index2hash)
        * len(storage.positive_times)
        * (storage.normalized_rows.shape[1] + 2)
        * numpy.dtype(numpy.float32).itemsize
    )
    result: dict[str, object] = {
        "data_root": str(data_root),
        "device": torch.cuda.get_device_name(0),
        "batch_size": batch_size,
        "completed_batches": batches,
        "warmup_batches_excluded": steady_start,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "preparation_seconds": preparation_seconds,
        "sparse_storage_bytes": storage.nbytes,
        "estimated_dense_primary_bytes": dense_primary_bytes,
        "storage_reduction_ratio": dense_primary_bytes / storage.nbytes,
        "train_samples": len(train_loader.dataset),
        "train_batches_per_epoch": train_batches_per_epoch,
        "wall_seconds_100_batches": wall_seconds,
        "steady_data_seconds_per_batch": float(
            numpy.mean(steady_data)
        ),
        "steady_transfer_seconds_per_batch": float(
            numpy.mean(steady_transfer)
        ),
        "steady_compute_seconds_per_batch": float(
            numpy.mean(steady_compute)
        ),
        "steady_total_seconds_per_batch": float(
            numpy.mean(steady_batch_total)
        ),
        "estimated_epoch_minutes": float(
            numpy.mean(steady_batch_total)
            * train_batches_per_epoch
            / 60
        ),
        "steady_samples_per_second": float(
            sum(batch_samples[steady_start:])
            / numpy.sum(steady_batch_total)
        ),
        "active_people_min": min(batch_people),
        "active_people_median": float(numpy.median(batch_people)),
        "active_people_max": max(batch_people),
        "last_loss": loss_values[-1],
        "peak_cuda_allocated_bytes": int(
            torch.cuda.max_memory_allocated(device)
        ),
        "peak_cuda_reserved_bytes": int(
            torch.cuda.max_memory_reserved(device)
        ),
        "memory_after_preparation": memory_after_preparation,
        "memory_after_benchmark": memory_after_benchmark,
    }
    output_dir = data_root.parent / "benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"sparse_cuda_{batches}_batches_bs{batch_size}.json"
    )
    output_path.write_bytes(
        orjson.dumps(result, option=orjson.OPT_INDENT_2)
    )
    result["output_path"] = str(output_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=pathlib.Path,
        default=pathlib.Path("data/official_reproduction"),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--warmup-batches", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    result = benchmark(
        arguments.data_root.resolve(),
        arguments.batch_size,
        arguments.batches,
        arguments.num_workers,
        arguments.pin_memory,
        arguments.warmup_batches,
    )
    print(orjson.dumps(result, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
