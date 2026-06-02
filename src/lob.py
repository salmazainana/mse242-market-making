"""
LOBSTER limit order book loader utilities.

Price encoding: all prices in LOBSTER files are integer dollar-cents × 10000.
  e.g. 5853300 → $585.33
Dummy levels: ask sentinel = 9999999999, bid sentinel = -9999999999, volume = 0.
"""

from pathlib import Path
import polars as pl

MESSAGE_COLS = ["time", "event_type", "order_id", "size", "price", "direction"]

# 4 columns per level: ask_price, ask_vol, bid_price, bid_vol
def _ob_cols(n_levels: int) -> list[str]:
    cols = []
    for lvl in range(1, n_levels + 1):
        cols += [f"ask_p{lvl}", f"ask_v{lvl}", f"bid_p{lvl}", f"bid_v{lvl}"]
    return cols


def load_message(path: Path) -> pl.DataFrame:
    df = (
        pl.scan_csv(path, has_header=False, new_columns=MESSAGE_COLS)
        # Divide message-file price by 10000 to get real dollars
        .with_columns(pl.col("price") / 10_000)
        .collect()
    )
    return df


def load_orderbook(path: Path, n_levels: int = 10) -> pl.DataFrame:
    cols = _ob_cols(n_levels)
    price_cols = [c for c in cols if c.startswith("ask_p") or c.startswith("bid_p")]
    df = (
        pl.scan_csv(path, has_header=False, new_columns=cols)
        # Convert all price levels from integer encoding to real dollars
        .with_columns([pl.col(c) / 10_000 for c in price_cols])
        .collect()
    )
    return df


def load_lobster_day(folder: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Auto-discover message and orderbook files in folder and load both.
    Returns (messages, orderbook).
    """
    folder = Path(folder)
    msg_files = list(folder.glob("*_message_*.csv"))
    ob_files = list(folder.glob("*_orderbook_*.csv"))

    if not msg_files or not ob_files:
        raise FileNotFoundError(f"Could not find LOBSTER CSVs in {folder}")

    # Infer n_levels from filename suffix (e.g. _orderbook_10.csv → 10)
    n_levels = int(ob_files[0].stem.split("_")[-1])

    msg = load_message(msg_files[0])
    ob = load_orderbook(ob_files[0], n_levels=n_levels)
    return msg, ob


def compute_mid(orderbook: pl.DataFrame) -> pl.Series:
    """Mid-price in dollars from best ask/bid. Dummy rows (vol=0) not filtered here."""
    return ((orderbook["ask_p1"] + orderbook["bid_p1"]) / 2).alias("mid_price")