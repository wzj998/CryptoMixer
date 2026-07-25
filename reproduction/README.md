# CryptoMixer 2022 data reproduction

This directory reconstructs the public-data portion of the dataset used by
“CryptoMixer: Fine-grained market information-aware MLP Networks for
Individual Cryptocurrency Trading Prediction” (KDD 2025).

## Confirmed experimental contract

- Protocol: Uniswap V2 on Ethereum
- Pool: USDC-WETH (`0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc`)
- Period: 2022-01-01 00:00:00 UTC through 2023-01-01 00:00:00 UTC
- Paper cohort: 812 users and 187,450 transactions
- Activity filter: at least 100 distinct Ethereum transactions per user
- Prediction grain: one user at one Ethereum block
- History length: 64 block-level market time points
- Split: chronological 80% / 10% / 10%
- Negative sampling: 50% probability between consecutive positive samples

The paper is available at
<https://dl.acm.org/doi/10.1145/3711896.3736900>. The authors' Google Drive
dataset currently requires access approval, and their public GitHub repository
does not include the preprocessing code.

## Current result

The public BigQuery reconstruction identifies exactly 812 active users. It has
188,414 distinct Ethereum transactions and 187,329 distinct user-block time
points. The paper reports 187,450 transactions. The 121-row difference at
user-block grain is 0.065% and most likely comes from a difference between the
authors' self-hosted Ethereum-ETL snapshot and the current BigQuery public
snapshot or from an undocumented boundary/deduplication rule.

No missing value is converted to zero. Required chain fields fail validation
before any local artifact is written.

## Run

Use the isolated CUDA environment:

```powershell
$env:GOOGLE_CLOUD_PROJECT = "your-billing-project-id"
python -m reproduction.download_bigquery
python -m reproduction.decode_swaps --output data/processed/user_blocks_enriched_2022.parquet
python -m reproduction.build_sample_candidates
python -m reproduction.fetch_sync_logs
python -m reproduction.fetch_reference_sync_logs
python -m reproduction.build_market_features
python -m reproduction.export_official_data
python -m reproduction.export_official_data --output-dir data/official_smoke --max-users 16
python train_cryptomixer.py --data-root-dir data/official_smoke --device cuda:0 --epochs 1 --batch-size 32 --num-workers 0 --debug
python -m reproduction.verify_sparse_equivalence
python -m reproduction.benchmark_sparse_training --batch-size 128 --batches 100 --pin-memory
python train_cryptomixer.py --data-root-dir data/official_reproduction --device cuda:0 --batch-size 128 --num-workers 0 --pin-memory --sparse-loader --keep-all-users
python -m reproduction.run_paper_seeds --seeds 1 2 3 --num-workers 2
```

The three-seed runner is resumable. Each completed seed writes
`data/official_reproduction/result/paper_seed_<seed>.json`; after all three
finish it writes `paper_aggregate.json` with the mean and standard deviation
of positive-class AUROC, precision, recall, and F1. Per-seed console logs are
kept under `data/official_reproduction/logs/`.

The local BigQuery staging table has a seven-day expiration. The lossless
local Swap Parquet files are already present and are sufficient for every
downstream command. Do not repeat the full public-table scan merely because
the staging table expires.

Outputs are intentionally ignored by Git:

- `data/raw/active_user_swaps_2022/`: lossless staged Swap rows
- `data/raw/pool_sync_2022/`: resumable Uniswap V2 reserve-state history
- `data/raw/reference_pool_sync_2022/`: WETH Sync history for the paper's
  USDT, DAI, FEI, and FRAX reference pools
- `data/processed/user_blocks_2022.parquet`: decoded positive user-block rows
- `data/processed/user_blocks_enriched_2022.parquet`: positive rows with the
  official per-direction amount and transaction-count fields
- `data/processed/sample_candidates_2022.parquet`: positives plus one
  deterministic negative candidate between consecutive positives
- `data/processed/market_features_2022.parquet`: 23 market features keyed
  by target transaction block, calculated strictly from block `T-1` or older
- `data/official_reproduction/`: the upstream loader's two pickle files,
  with 109 columns in the exact order hard-coded by `train_cryptomixer.py`
- `data/official_smoke/`: the same contract for the 16 most active users,
  used to verify CUDA training without exhausting host memory

## Verified local result

- Target USDC-WETH pool: 1,116,452 `Sync` events
- Four reference pools combined: 901,942 `Sync` events
- Positive user-block rows: 187,329 across exactly 812 users
- Negative candidates: 185,268; the official loader keeps 92,542 with seed 1
- Market feature rows: 330,075 unique target blocks, 23 features each
- Official-format rows: 372,597 with 109 columns
- CUDA smoke test: `cuda:0`, RTX 3060 12 GB, 61,958 model parameters,
  21 successful forward/backward batches, no warning or error markers

The Python sparse loader is sample-equivalent to the upstream dense loader.
On the 16-user real dataset, 384 sampled train/validation/test items had an
exact maximum absolute difference of `0.0` for both history and current
features. Sparse storage was 26.8 MB versus a 163.3 MB dense primary array.

On the complete 812-user dataset, a 100-batch CUDA benchmark with batch size
128 produced:

- sparse storage: 208.8 MB versus an estimated 61.0 GB dense primary array
  (292x reduction);
- preparation: 4.1 seconds;
- 100 batches: 36.4 seconds after startup;
- steady batch: 0.258 seconds data assembly, 0.019 seconds transfer, and
  0.083 seconds GPU forward/backward;
- estimated full epoch: 10.5 minutes;
- peak host working set: 3.21 GB;
- peak CUDA allocation/reservation: 2.69 GB / 5.01 GB.

The benchmark confirms that Python sparse window assembly, not RTX 3060
compute, is the primary remaining bottleneck.

## Full three-seed training result

The complete paper-configured run finished for seeds 1, 2, and 3. The values
below are test-set results after restoring the checkpoint with the lowest
validation loss (the upstream trainer retains the legacy `val_*` result-key
prefix for its final test evaluation).

| Metric | Public-data reproduction | Paper |
| --- | ---: | ---: |
| AUROC | `0.640 ± 0.002` | `0.824 ± 0.015` |
| Precision | `0.698 ± 0.001` | `0.779 ± 0.026` |
| Recall | `0.950 ± 0.005` | `0.689 ± 0.020` |
| F1 | `0.805 ± 0.002` | `0.704 ± 0.022` |

The reported paper performance is therefore **not reproduced**. The higher
F1 is not evidence of a better model: positive samples make up 67.04% of the
local test set, so an always-positive classifier already has precision
`0.670`, recall `1.000`, and F1 `0.803`. CryptoMixer's F1 of `0.805` is only
about 0.002 higher than that trivial baseline. AUROC is the more informative
result here: `0.640` is above random ranking but 0.184 below the paper.

The three runs stopped after 29, 42, and 59 epochs, with best checkpoints at
epochs 9, 22, and 39 respectively. The most likely source of the performance
gap is the unpublished preprocessing contract, especially how negative
candidate blocks are generated. The authors publish only the loader-side 50%
filter, not the candidate population supplied to that filter. The omitted
volatility horizons and the unavailable original Ethereum-ETL snapshot add
further uncertainty. The 121-row raw-data difference alone is too small to
plausibly explain the 0.184 AUROC gap.

## Reproduction boundaries

The on-chain records, pool states, strict previous-block alignment, feature
order, model architecture, history length, split, and loader-side 50% sampling
are reproduced directly. Three details are not published by the authors:

- the self-hosted Ethereum-ETL snapshot differs from current public BigQuery
  by 121 user-block rows;
- the seven volatility averaging windows are not stated, so this pipeline
  records the explicit block windows `1, 2, 4, 8, 16, 32, 64`;
- the preprocessing rule that creates negative candidates before the public
  loader's 50% filter is absent, so one deterministic uniform interior block
  is created per consecutive positive pair.

The exported cohort is already filtered by at least 100 distinct Ethereum
transactions. After collapsing to user-block rows, 13 users have fewer than
100 rows, so reapplying the upstream `<100` row filter would reduce the cohort
to 799 users. Full reproduction training therefore uses `--keep-all-users` to
retain the paper's 812-user cohort.

The sparse loader intentionally preserves another upstream behavior for
equivalence: a negative candidate at a block with no global positive event
uses an end index of `now_time_index + 1`, which includes the next positive
global time slot in its history window. A leakage-free correction should be
evaluated as a separate ablation rather than silently changing reproduction
semantics.

V2 `Sync` is emitted after reserve changes from swaps, mints, burns, and
explicit synchronization, so the reserve state is reconstructed without
silently inferring missing values. The paper defines seven volatility values
as current price divided by an average over a period, but does not publish the
seven window sizes. The reproduction records its explicit approximation
(`1, 2, 4, 8, 16, 32, 64` Ethereum blocks) in the output manifest.
