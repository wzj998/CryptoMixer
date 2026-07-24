"""Dataset constants taken from the CryptoMixer paper and Uniswap V2."""

POOL_ADDRESS = "0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc"
SWAP_TOPIC = (
    "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
)
SYNC_TOPIC = (
    "0x1c411e9a96e071241c2f21f7726b17ae89e3cab4c78be50e062b03a9fffbbad1"
)

TOKEN0_SYMBOL = "USDC"
TOKEN0_DECIMALS = 6
TOKEN1_SYMBOL = "WETH"
TOKEN1_DECIMALS = 18

# Uniswap V2 WETH pairs used to reconstruct the paper's five-stablecoin
# fine-grained USD price estimate. Addresses are the factory getPair results.
STABLE_WETH_POOLS = {
    POOL_ADDRESS: {
        "stable_symbol": "USDC",
        "token0_symbol": "USDC",
        "token0_decimals": 6,
        "token1_symbol": "WETH",
        "token1_decimals": 18,
    },
    "0x0d4a11d5eeaac28ec3f61d100daf4d40471f1852": {
        "stable_symbol": "USDT",
        "token0_symbol": "WETH",
        "token0_decimals": 18,
        "token1_symbol": "USDT",
        "token1_decimals": 6,
    },
    "0xa478c2975ab1ea89e8196811f51a7b7ade33eb11": {
        "stable_symbol": "DAI",
        "token0_symbol": "DAI",
        "token0_decimals": 18,
        "token1_symbol": "WETH",
        "token1_decimals": 18,
    },
    "0x94b0a3d511b6ecdb17ebf877278ab030acb0a878": {
        "stable_symbol": "FEI",
        "token0_symbol": "FEI",
        "token0_decimals": 18,
        "token1_symbol": "WETH",
        "token1_decimals": 18,
    },
    "0xfd0a40bc83c5fae4203dec7e5929b446b07d1c76": {
        "stable_symbol": "FRAX",
        "token0_symbol": "FRAX",
        "token0_decimals": 18,
        "token1_symbol": "WETH",
        "token1_decimals": 18,
    },
}
REFERENCE_POOL_ADDRESSES = tuple(
    address for address in STABLE_WETH_POOLS if address != POOL_ADDRESS
)

START_TIMESTAMP = "2022-01-01"
END_TIMESTAMP_EXCLUSIVE = "2023-01-01"
MIN_UNIQUE_TRANSACTIONS_PER_USER = 100

PAPER_USER_COUNT = 812
PAPER_TRANSACTION_COUNT = 187_450

# A short lookback before the first positive sample supplies the last reserve
# state preceding the first prediction point.
SYNC_START_BLOCK = 13_910_000
SYNC_END_BLOCK = 16_308_129
