import copy
import random
import types
import unittest

import numpy

import mylab.data
import mylab.sparse_data


def _make_user_data() -> dict[str, dict[str, numpy.ndarray]]:
    return {
        "alice": {
            "data": numpy.asarray(
                [
                    [10, 1, -1, 2, 100, 1000],
                    [15, 0, 0, 0, 105, 1005],
                    [20, -2, 2, 3, 110, 1010],
                    [30, 3, -3, 4, 120, 1020],
                    [40, -4, 4, 5, 130, 1030],
                ],
                dtype=numpy.float32,
            ),
            "label": numpy.asarray([1, 0, 1, 1, 1], dtype=numpy.float32),
        },
        "bob": {
            "data": numpy.asarray(
                [
                    [12, -1, 1, 2, 102, 1002],
                    [18, 2, -2, 3, 108, 1008],
                    [25, 0, 0, 0, 115, 1015],
                    [35, -3, 3, 4, 125, 1025],
                    [45, 4, -4, 5, 135, 1035],
                ],
                dtype=numpy.float32,
            ),
            "label": numpy.asarray([1, 1, 0, 1, 1], dtype=numpy.float32),
        },
    }


def _make_args() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        split_rate=[8, 1, 1],
        negetive_sample_rate=1.0,
        data_split_by="data",
        model_type="cryptomixer",
        model="cryptomixer",
        data_y_mode="trx_or_not",
        use_drop_data=False,
        drop_max_len=0,
        data_to_cuda=False,
        device="cpu",
        use_co_trx_sim_mask=False,
        range_len=0,
        seq_len=2,
        get_data_by_seq_len=True,
    )


class SparseDataEquivalenceTest(unittest.TestCase):
    def test_sparse_samples_equal_dense_samples(self) -> None:
        source = _make_user_data()
        all_rows = numpy.concatenate(
            [value["data"] for value in source.values()],
            axis=0,
        )
        mean = numpy.mean(all_rows, axis=0)
        std = numpy.std(all_rows, axis=0)
        positive_times = sorted(
            {
                int(row[0])
                for value in source.values()
                for row, label in zip(value["data"], value["label"])
                if label == 1
            }
        )
        market_info = {
            block: numpy.asarray([block, block + 1], dtype=numpy.float32)
            for block in positive_times
        }

        random.seed(1)
        dense = mylab.data.get_train_test_data(
            copy.deepcopy(source),
            mean,
            std,
            float(all_rows[:, 0].min()),
            float(all_rows[:, 0].max()),
            _make_args(),
            copy.deepcopy(market_info),
        )
        random.seed(1)
        sparse = mylab.sparse_data.get_train_test_data_sparse(
            copy.deepcopy(source),
            mean,
            std,
            float(all_rows[:, 0].min()),
            float(all_rows[:, 0].max()),
            _make_args(),
            copy.deepcopy(market_info),
        )

        self.assertEqual(dense[3], sparse[3])
        for dense_split, sparse_split in zip(dense[:3], sparse[:3]):
            self.assertEqual(len(dense_split), len(sparse_split))
            for index in range(len(dense_split)):
                dense_x, dense_xn, dense_y = dense_split[index]
                sparse_x, sparse_xn, sparse_y = sparse_split[index]
                numpy.testing.assert_allclose(
                    sparse_x,
                    dense_x,
                    rtol=0,
                    atol=1e-6,
                )
                numpy.testing.assert_allclose(
                    sparse_xn,
                    dense_xn,
                    rtol=0,
                    atol=1e-6,
                )
                numpy.testing.assert_array_equal(sparse_y, dense_y)


if __name__ == "__main__":
    unittest.main()
