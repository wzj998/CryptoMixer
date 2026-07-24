"""Sparse equivalent of the CryptoMixer dense transaction dataset."""

import dataclasses
import random

import numpy
from torch.utils.data import Dataset
from tqdm import tqdm


@dataclasses.dataclass
class SparseStorage:
    """Shared normalized rows and event indexes for all dataset splits."""

    normalized_rows: numpy.ndarray
    positive_times: numpy.ndarray
    base_rows: numpy.ndarray
    event_offsets: numpy.ndarray
    event_people: numpy.ndarray
    event_row_ids: numpy.ndarray
    event_time_indices: numpy.ndarray
    sample_people: numpy.ndarray
    sample_starts: numpy.ndarray
    sample_ends: numpy.ndarray
    sample_row_ids: numpy.ndarray
    sample_y: numpy.ndarray
    index2hash: dict[int, str]
    std: numpy.ndarray

    @property
    def nbytes(self) -> int:
        arrays = (
            self.normalized_rows,
            self.positive_times,
            self.base_rows,
            self.event_offsets,
            self.event_people,
            self.event_row_ids,
            self.event_time_indices,
            self.sample_people,
            self.sample_starts,
            self.sample_ends,
            self.sample_row_ids,
            self.sample_y,
            self.std,
        )
        return sum(array.nbytes for array in arrays)


class SparseIrregularUserTransactionData(Dataset):
    """Materialize only the active users in a requested 64-step window."""

    def __init__(
        self,
        storage: SparseStorage,
        sample_indices: numpy.ndarray,
    ) -> None:
        super().__init__()
        self.storage = storage
        self.sample_indices = sample_indices.astype(
            numpy.int64,
            copy=False,
        )

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        sample_index = int(self.sample_indices[index])
        person_index = int(self.storage.sample_people[sample_index])
        start = int(self.storage.sample_starts[sample_index])
        end = int(self.storage.sample_ends[sample_index])

        event_start = int(self.storage.event_offsets[start])
        event_end = int(self.storage.event_offsets[end])
        window_people = self.storage.event_people[
            event_start:event_end
        ]
        active_people = numpy.unique(window_people)
        active_people = active_people[active_people != person_index]
        ordered_people = numpy.concatenate(
            [
                active_people,
                numpy.asarray([person_index], dtype=numpy.int32),
            ]
        )

        base_window = self.storage.base_rows[start:end]
        multiuser_x = numpy.broadcast_to(
            base_window[numpy.newaxis, :, :],
            (
                len(ordered_people),
                end - start,
                base_window.shape[1],
            ),
        ).copy()

        if event_end > event_start:
            people_lookup = numpy.full(
                len(self.storage.index2hash),
                -1,
                dtype=numpy.int32,
            )
            people_lookup[ordered_people] = numpy.arange(
                len(ordered_people),
                dtype=numpy.int32,
            )
            local_people = people_lookup[window_people]
            window_time_indices = (
                self.storage.event_time_indices[event_start:event_end]
                - start
            )
            row_ids = self.storage.event_row_ids[event_start:event_end]
            multiuser_x[
                local_people,
                window_time_indices,
                :-2,
            ] = self.storage.normalized_rows[row_ids]
            multiuser_x[
                local_people,
                window_time_indices,
                -1,
            ] = 1.0

        xn = self.storage.normalized_rows[
            self.storage.sample_row_ids[sample_index]
        ]
        now_y = self.storage.sample_y[sample_index]
        return multiuser_x, xn, now_y

    def get_std(self) -> numpy.ndarray:
        return self.storage.std

    def get_people_num(self) -> int:
        return len(self.storage.index2hash)


def _filter_user_rows(
    user_data: dict[str, dict[str, numpy.ndarray]],
    args: object,
) -> dict[str, numpy.ndarray]:
    user_data_y: dict[str, numpy.ndarray] = {}
    positive_counts: dict[str, int] = {}
    for user_address in tqdm(user_data):
        rows = user_data[user_address]["data"]
        now_y = numpy.zeros((rows.shape[0], 4), dtype=numpy.float64)
        remain_indices: list[int] = []
        positive_counts[user_address] = 0
        for row_index in range(len(rows)):
            if abs(user_data[user_address]["label"][row_index]) < 0.1:
                now_y[row_index, 2] = 1
                if args.data_y_mode == "trx_or_not":
                    if random.random() <= args.negetive_sample_rate:
                        remain_indices.append(row_index)
            else:
                positive_counts[user_address] += 1
                now_y[row_index, 3] = 1
                if rows[row_index, 1] > 0:
                    now_y[row_index, 0] = 1
                else:
                    now_y[row_index, 1] = 1
                remain_indices.append(row_index)
        user_data_y[user_address] = now_y[remain_indices]
        user_data[user_address]["data"] = rows[remain_indices]
        user_data[user_address]["label"] = user_data[user_address][
            "label"
        ][remain_indices]

    if args.use_drop_data:
        drop_list = [
            user_address
            for user_address, count in positive_counts.items()
            if count < args.drop_max_len
        ]
        for user_address in drop_list:
            del user_data[user_address]
            del user_data_y[user_address]
            del positive_counts[user_address]

    print(f"总数据量：{sum(positive_counts.values())}")
    print(f"用户量：{len(positive_counts)}")
    return user_data_y


def _normalize_rows(
    raw_rows: numpy.ndarray,
    positive_row_ids: numpy.ndarray,
    positive_times: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    positive_rows = raw_rows[positive_row_ids]
    if positive_rows.size == 0:
        raise ValueError("sparse dataset contains no positive rows")

    min_value = numpy.minimum(
        numpy.min(positive_rows[:, 1:], axis=0),
        numpy.float32(0.0),
    )
    normalized_rows = raw_rows.astype(numpy.float32, copy=True)
    normalized_rows[:, 1:] = numpy.log(
        normalized_rows[:, 1:] - min_value + numpy.float32(1.0)
    )

    transformed_positive_rows = normalized_rows[positive_row_ids]
    mean = numpy.mean(transformed_positive_rows, axis=0)
    std = numpy.std(transformed_positive_rows, axis=0)
    min_time = numpy.float64(numpy.min(transformed_positive_rows[:, 0]))
    max_time = numpy.float64(numpy.max(transformed_positive_rows[:, 0]))
    if max_time <= min_time:
        raise ValueError("positive transaction time range is not valid")

    varying_feature_mask = std[1:] != 0
    row_features = normalized_rows[:, 1:]
    row_features[:, varying_feature_mask] = (
        row_features[:, varying_feature_mask]
        - mean[1:][varying_feature_mask]
    ) / std[1:][varying_feature_mask]
    normalized_rows[:, 0] = (
        normalized_rows[:, 0] - min_time
    ) / (max_time - min_time)

    missing_features = numpy.log(
        numpy.zeros_like(min_value) - min_value + numpy.float32(1.0)
    )
    missing_features[varying_feature_mask] = (
        missing_features[varying_feature_mask]
        - mean[1:][varying_feature_mask]
    ) / std[1:][varying_feature_mask]

    normalized_times = (
        positive_times.astype(numpy.float32) - min_time
    ) / (max_time - min_time)
    return (
        normalized_rows,
        std.astype(numpy.float32, copy=False),
        numpy.column_stack(
            [
                normalized_times.astype(numpy.float32, copy=False),
                numpy.broadcast_to(
                    missing_features,
                    (len(positive_times), len(missing_features)),
                ),
                positive_times.astype(numpy.float32),
                numpy.zeros(len(positive_times), dtype=numpy.float32),
            ]
        ).astype(numpy.float32, copy=False),
    )


def build_sparse_storage(
    user_data: dict[str, dict[str, numpy.ndarray]],
    user_data_y: dict[str, numpy.ndarray],
    start_time: float,
    args: object,
) -> SparseStorage:
    """Build event CSR indexes while preserving the dense loader's order."""
    row_frames: list[numpy.ndarray] = []
    y_frames: list[numpy.ndarray] = []
    all_time_index: dict[
        int,
        dict[str, object],
    ] = {}
    row_offset = 0
    for user_address in user_data:
        rows = user_data[user_address]["data"].astype(
            numpy.float32,
            copy=False,
        )
        labels = user_data[user_address]["label"]
        row_frames.append(rows)
        y_frames.append(user_data_y[user_address].astype(
            numpy.float32,
            copy=False,
        ))
        for local_index in range(len(rows)):
            now_time = int(rows[local_index, 0])
            rows[local_index, 0] = now_time
            time_entry = all_time_index.setdefault(
                now_time,
                {"has_trx": False, "index": []},
            )
            is_transaction = not (
                abs(labels[local_index]) < 0.1
            )
            time_entry["index"].append(
                (
                    user_address,
                    row_offset + local_index,
                    is_transaction,
                )
            )
            if is_transaction:
                time_entry["has_trx"] = True
        row_offset += len(rows)

    raw_rows = numpy.concatenate(row_frames, axis=0)
    flat_y = numpy.concatenate(y_frames, axis=0)
    hash2pindex: dict[str, int] = {}
    positive_times: list[int] = []
    event_people: list[int] = []
    event_row_ids: list[int] = []
    event_time_indices: list[int] = []
    event_offsets: list[int] = [0]
    sample_people: list[int] = []
    sample_starts: list[int] = []
    sample_ends: list[int] = []
    sample_row_ids: list[int] = []
    sample_y: list[numpy.ndarray] = []

    now_time_index = 0
    sample_min_time = int(start_time + args.range_len)
    for now_time in sorted(all_time_index):
        time_entry = all_time_index[now_time]
        has_transaction = bool(time_entry["has_trx"])
        if has_transaction:
            positive_times.append(now_time)

        for user_address, row_id, is_transaction in time_entry["index"]:
            if user_address not in hash2pindex:
                hash2pindex[user_address] = len(hash2pindex)
            person_index = hash2pindex[user_address]
            if is_transaction:
                event_people.append(person_index)
                event_row_ids.append(row_id)
                event_time_indices.append(now_time_index)

            if now_time >= sample_min_time:
                if not has_transaction and not is_transaction:
                    end = now_time_index + 1
                else:
                    end = now_time_index
                start = end - args.seq_len
                if start >= 0:
                    if args.data_y_mode == "trx_or_not":
                        now_y = flat_y[row_id, 2:]
                    else:
                        now_y = flat_y[row_id, :2]
                    sample_people.append(person_index)
                    sample_starts.append(start)
                    sample_ends.append(end)
                    sample_row_ids.append(row_id)
                    sample_y.append(now_y)

        if has_transaction:
            now_time_index += 1
            event_offsets.append(len(event_people))

    positive_times_array = numpy.asarray(
        positive_times,
        dtype=numpy.int64,
    )
    event_people_array = numpy.asarray(event_people, dtype=numpy.int32)
    event_row_ids_array = numpy.asarray(event_row_ids, dtype=numpy.int32)
    event_time_indices_array = numpy.asarray(
        event_time_indices,
        dtype=numpy.int32,
    )
    dense_positive_order = numpy.lexsort(
        (event_time_indices_array, event_people_array)
    )
    positive_row_ids = event_row_ids_array[dense_positive_order]
    normalized_rows, internal_std, base_rows = _normalize_rows(
        raw_rows,
        positive_row_ids,
        positive_times_array,
    )
    index2hash = {
        person_index: user_address
        for user_address, person_index in hash2pindex.items()
    }
    storage = SparseStorage(
        normalized_rows=normalized_rows,
        positive_times=positive_times_array,
        base_rows=base_rows,
        event_offsets=numpy.asarray(event_offsets, dtype=numpy.int64),
        event_people=event_people_array,
        event_row_ids=event_row_ids_array,
        event_time_indices=event_time_indices_array,
        sample_people=numpy.asarray(sample_people, dtype=numpy.int32),
        sample_starts=numpy.asarray(sample_starts, dtype=numpy.int32),
        sample_ends=numpy.asarray(sample_ends, dtype=numpy.int32),
        sample_row_ids=numpy.asarray(sample_row_ids, dtype=numpy.int32),
        sample_y=numpy.asarray(sample_y, dtype=numpy.float32),
        index2hash=index2hash,
        std=internal_std,
    )
    return storage


def get_train_test_data_sparse(
    user_data: dict[str, dict[str, numpy.ndarray]],
    mean: numpy.ndarray,
    std: numpy.ndarray,
    start_time: float,
    end_time: float,
    args: object,
    market_info: dict[int, numpy.ndarray],
) -> list[object]:
    """Return sparse train/validation/test views with the dense split order."""
    del mean, std, end_time, market_info
    if args.data_split_by != "data":
        raise ValueError("sparse loader currently supports data split only")
    if args.model_type != "cryptomixer":
        raise ValueError("sparse loader currently supports CryptoMixer only")
    if not args.get_data_by_seq_len:
        raise ValueError("sparse loader requires fixed sequence length")

    user_data_y = _filter_user_rows(user_data, args)
    storage = build_sparse_storage(
        user_data,
        user_data_y,
        start_time,
        args,
    )
    sample_count = len(storage.sample_people)
    split_total = sum(args.split_rate)
    train_end = int(sample_count * args.split_rate[0] / split_total)
    validation_end = int(
        sample_count
        * (args.split_rate[0] + args.split_rate[1])
        / split_total
    )
    all_indices = numpy.arange(sample_count, dtype=numpy.int64)
    return [
        SparseIrregularUserTransactionData(
            storage,
            all_indices[:train_end],
        ),
        SparseIrregularUserTransactionData(
            storage,
            all_indices[train_end:validation_end],
        ),
        SparseIrregularUserTransactionData(
            storage,
            all_indices[validation_end:],
        ),
        list(numpy.where(storage.std == 0)[0]),
    ]
