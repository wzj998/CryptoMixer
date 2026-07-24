import unittest

import polars

import reproduction.build_market_features
import reproduction.build_sample_candidates
import reproduction.constants
import reproduction.decode_swaps
import reproduction.export_official_data
import reproduction.fetch_reference_sync_logs
import reproduction.fetch_sync_logs


def encode_words(values: list[int]) -> str:
    return "0x" + "".join(f"{value:064x}" for value in values)


class DecodeSwapDataTest(unittest.TestCase):
    def test_decodes_uniswap_v2_word_order(self) -> None:
        encoded = encode_words([100_000_000, 0, 0, 50_000_000_000_000_000])
        decoded = reproduction.decode_swaps.decode_swap_data(encoded)
        self.assertEqual(
            decoded,
            (100_000_000, 0, 0, 50_000_000_000_000_000),
        )

    def test_rejects_truncated_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly four"):
            reproduction.decode_swaps.decode_swap_data("0x01")

    def test_aggregates_duplicate_events_without_double_counting_gas(
        self,
    ) -> None:
        events = polars.DataFrame(
            {
                "user_address": ["0xuser", "0xuser", "0xuser"],
                "transaction_hash": ["0xtx1", "0xtx1", "0xtx2"],
                "block_number": [10, 10, 10],
                "block_timestamp": [
                    "2022-01-01T00:00:00Z",
                    "2022-01-01T00:00:00Z",
                    "2022-01-01T00:00:00Z",
                ],
                "transaction_index": [1, 1, 2],
                "gas_price": [20, 20, 30],
                "gas_used": [100, 100, 200],
                "data": [
                    encode_words([100_000_000, 0, 0, 10**17]),
                    encode_words([50_000_000, 0, 0, 5 * 10**16]),
                    encode_words([0, 10**17, 200_000_000, 0]),
                ],
            }
        )
        result = reproduction.decode_swaps.aggregate_user_blocks(events)

        self.assertEqual(result.height, 1)
        row = result.row(0, named=True)
        self.assertEqual(row["ethereum_transactions"], 2)
        self.assertEqual(row["pool_swap_events"], 3)
        self.assertEqual(row["gas_used"], 300)
        self.assertAlmostEqual(row["value0"], -50.0)
        self.assertAlmostEqual(row["value1"], -0.05)
        self.assertAlmostEqual(
            row["token0_trx_amount_in_sum"],
            150.0,
        )
        self.assertAlmostEqual(
            row["token0_trx_amount_out_sum"],
            200.0,
        )
        self.assertEqual(row["trx_num_in_sum"], 1)
        self.assertEqual(row["trx_num_out_sum"], 1)
        self.assertEqual(row["label"], 1)


class DecodeSyncDataTest(unittest.TestCase):
    def test_decodes_reserve_word_order(self) -> None:
        encoded = encode_words([12_345_678, 987_654_321_000_000_000])
        decoded = reproduction.fetch_sync_logs.decode_sync_data(encoded)
        self.assertEqual(decoded, (12_345_678, 987_654_321_000_000_000))

    def test_rejects_reserve_over_uint112(self) -> None:
        encoded = encode_words([1 << 112, 1])
        with self.assertRaisesRegex(ValueError, "uint112"):
            reproduction.fetch_sync_logs.decode_sync_data(encoded)

    def test_block_ranges_include_partial_final_chunk(self) -> None:
        ranges = reproduction.fetch_sync_logs.block_ranges(10, 25, 10)
        self.assertEqual(ranges, [(10, 19), (20, 25)])

    def test_reference_usdt_pool_handles_reversed_token_order(self) -> None:
        logs = [
            {
                "address": (
                    "0x0d4a11d5eeaac28ec3f61d100daf4d40471f1852"
                ),
                "blockHash": "0xblock",
                "blockNumber": hex(20),
                "data": encode_words([100 * 10**18, 200_000 * 10**6]),
                "logIndex": hex(2),
                "topics": [reproduction.constants.SYNC_TOPIC],
                "transactionHash": "0xtx",
                "transactionIndex": hex(1),
                "removed": False,
            }
        ]
        result = (
            reproduction.fetch_reference_sync_logs.normalize_reference_logs(
                logs,
                20,
                20,
            )
        )
        row = result.row(0, named=True)
        self.assertEqual(row["stable_symbol"], "USDT")
        self.assertEqual(row["weth_reserve"], 100.0)
        self.assertEqual(row["stable_reserve"], 200_000.0)
        self.assertEqual(row["weth_price_usd"], 2_000.0)


class MarketFeatureTest(unittest.TestCase):
    def test_target_block_uses_only_prior_block_state(self) -> None:
        target_sync = polars.DataFrame(
            {
                "block_number": [19, 20],
                "transaction_index": [1, 1],
                "log_index": [1, 1],
                "reserve0": [100_000.0, 200_000.0],
                "reserve1": [100.0, 100.0],
            }
        )
        reference_rows = []
        for pool_address in (
            reproduction.constants.REFERENCE_POOL_ADDRESSES
        ):
            reference_rows.extend(
                [
                    {
                        "block_number": 19,
                        "transaction_index": 1,
                        "log_index": 1,
                        "pool_address": pool_address,
                        "weth_price_usd": 1_000.0,
                    },
                    {
                        "block_number": 20,
                        "transaction_index": 1,
                        "log_index": 1,
                        "pool_address": pool_address,
                        "weth_price_usd": 2_000.0,
                    },
                ]
            )
        reference_sync = polars.DataFrame(reference_rows)
        result = reproduction.build_market_features.build_market_features(
            polars.Series("block_number", [20, 21]),
            target_sync,
            reference_sync,
            volatility_horizons=(1,),
        )

        first = result.row(0, named=True)
        second = result.row(1, named=True)
        self.assertEqual(first["market_block"], 19)
        self.assertEqual(first["last_balance0"], 100_000.0)
        self.assertEqual(first["mean_dex_token1_price"], 1_000.0)
        self.assertEqual(second["market_block"], 20)
        self.assertEqual(second["last_balance0"], 200_000.0)
        self.assertEqual(second["mean_dex_token1_price"], 2_000.0)


class SampleCandidateTest(unittest.TestCase):
    def test_negative_candidate_is_repeatable_and_strictly_interior(
        self,
    ) -> None:
        first = (
            reproduction.build_sample_candidates.deterministic_negative_block(
                "0xUser",
                10,
                20,
                seed=1,
            )
        )
        second = (
            reproduction.build_sample_candidates.deterministic_negative_block(
                "0xuser",
                10,
                20,
                seed=1,
            )
        )
        self.assertEqual(first, second)
        self.assertIsNotNone(first)
        self.assertGreater(first, 10)
        self.assertLess(first, 20)

    def test_adjacent_positive_blocks_have_no_negative_candidate(self) -> None:
        result = (
            reproduction.build_sample_candidates.deterministic_negative_block(
                "0xuser",
                10,
                11,
                seed=1,
            )
        )
        self.assertIsNone(result)


class OfficialExportTest(unittest.TestCase):
    def test_official_column_contract_matches_upstream(self) -> None:
        self.assertEqual(
            len(reproduction.export_official_data.MARKET_COLUMNS),
            23,
        )
        self.assertEqual(
            len(reproduction.export_official_data.ALL_COLUMNS),
            109,
        )
        self.assertEqual(
            reproduction.export_official_data.ALL_COLUMNS[:3],
            ["block_num", "value0", "value1"],
        )


if __name__ == "__main__":
    unittest.main()
