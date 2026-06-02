"""
LOB feature engineering for fill-probability and markout models.
"""

from __future__ import annotations
import polars as pl


def _to_datetime_us(col: pl.Expr) -> pl.Expr:
    """Convert float-seconds expression to Datetime[us]."""
    return pl.from_epoch((col * 1_000_000).cast(pl.Int64), time_unit="us")

def _backward_rolling_signed_volume(
    exec_times: pl.Series,
    exec_dirs: pl.Series,
    exec_sizes: pl.Series,
    lob_times: pl.Series,
    lob_row_ids: pl.Series,
    window_s: float,
) -> pl.Series:
    """
    For each LOB event at time t, sum(direction * size) for executions in [t-W, t].
    Returns Float64 Series of length len(lob_times), 0.0 where no execution in window.
    """
    signed_vol = (exec_dirs.cast(pl.Float64) * exec_sizes.cast(pl.Float64)).rename("sv")
    n_exec = len(exec_times)
    n_lob = len(lob_times)

    exec_tagged = pl.DataFrame(
        {
            "time": exec_times.cast(pl.Float64),
            "sv": signed_vol,
            "row_id": pl.Series([-1] * n_exec, dtype=pl.Int64),
        }
    )
    lob_tagged = pl.DataFrame(
        {
            "time": lob_times.cast(pl.Float64),
            "sv": pl.Series([None] * n_lob, dtype=pl.Float64),
            "row_id": lob_row_ids.cast(pl.Int64),
        }
    )

    combined = (
        pl.concat([exec_tagged, lob_tagged])
        .with_columns(_to_datetime_us(pl.col("time")).alias("t_dt"))
        .sort("t_dt")
    )

    combined = combined.with_columns(
        pl.col("sv")
        .rolling_sum_by("t_dt", window_size=f"{int(window_s * 1000)}ms", closed="both")
        .fill_null(0.0)
        .alias("sv_roll")
    )

    return (
        combined.filter(pl.col("row_id") >= 0).sort("row_id")["sv_roll"]
    )


def _level_ofi_expr(i: int) -> pl.Expr:
    """
    Cont et al. style OFI contribution for level i.
    """
    bid_p = pl.col(f"bid_p{i}")
    ask_p = pl.col(f"ask_p{i}")
    bid_v = pl.col(f"bid_v{i}").cast(pl.Float64)
    ask_v = pl.col(f"ask_v{i}").cast(pl.Float64)

    bid_p_prev = bid_p.shift(1)
    ask_p_prev = ask_p.shift(1)
    bid_v_prev = bid_v.shift(1)
    ask_v_prev = ask_v.shift(1)

    dB = (
        pl.when(bid_p > bid_p_prev)
        .then(bid_v)
        .when(bid_p == bid_p_prev)
        .then(bid_v - bid_v_prev)
        .otherwise(-bid_v_prev)
    )

    dA = (
        pl.when(ask_p < ask_p_prev)
        .then(ask_v)
        .when(ask_p == ask_p_prev)
        .then(ask_v - ask_v_prev)
        .otherwise(-ask_v_prev)
    )

    return (dB - dA).alias(f"OFI_L{i}")


def make_features(messages: pl.DataFrame, orderbook: pl.DataFrame) -> pl.DataFrame:
    """
    Compute per-event LOB features. Returns orderbook with feature columns appended.

    Features
    --------
    spread           : ask_p1 - bid_p1
    mid              : (ask_p1 + bid_p1) / 2
    microprice       : volume-weighted best bid/ask price
    imbalance_L1     : (bid_v1 - ask_v1) / (bid_v1 + ask_v1)
    imbalance_L5     : sum(bid_vi - ask_vi) / sum(bid_vi + ask_vi) across top-5 levels
    bid_depth_L5     : sum of bid volumes at levels 1..5
    ask_depth_L5     : sum of ask volumes at levels 1..5
    OFI_L1..OFI_L5   : order-flow imbalance per depth level
    OFI_L1_5         : sum of OFI across levels 1..5
    OFI_L1_5_avg     : average OFI across levels 1..5
    rolling_vol_30s  : rolling std of mid-price changes over last 30 s
    signed_volume_1s  : sum(direction * size) for executions in last 1 s
    signed_volume_5s  : same over last 5 s
    """
    ob = orderbook.with_columns(messages["time"].alias("time"))

    # ── Level-1 to L5 sums ──────────────────────────────────────────────────
    bid_vol_sum5 = pl.sum_horizontal([pl.col(f"bid_v{i}") for i in range(1, 6)])
    ask_vol_sum5 = pl.sum_horizontal([pl.col(f"ask_v{i}") for i in range(1, 6)])
    bid_diff_sum5 = pl.sum_horizontal(
        [pl.col(f"bid_v{i}") - pl.col(f"ask_v{i}") for i in range(1, 6)]
    )
    bid_plus_ask_sum5 = pl.sum_horizontal(
        [pl.col(f"bid_v{i}") + pl.col(f"ask_v{i}") for i in range(1, 6)]
    )

    ob = ob.with_columns(
        [
            (pl.col("ask_p1") - pl.col("bid_p1")).alias("spread"),
            ((pl.col("ask_p1") + pl.col("bid_p1")) / 2).alias("mid"),
            (
                (
                    pl.col("ask_p1") * pl.col("bid_v1").cast(pl.Float64)
                    + pl.col("bid_p1") * pl.col("ask_v1").cast(pl.Float64)
                )
                / (pl.col("bid_v1") + pl.col("ask_v1")).cast(pl.Float64)
            ).alias("microprice"),
            (
                (pl.col("bid_v1") - pl.col("ask_v1")).cast(pl.Float64)
                / (pl.col("bid_v1") + pl.col("ask_v1")).cast(pl.Float64)
            ).alias("imbalance_L1"),
            (bid_diff_sum5.cast(pl.Float64) / bid_plus_ask_sum5.cast(pl.Float64)).alias(
                "imbalance_L5"
            ),
            bid_vol_sum5.alias("bid_depth_L5"),
            ask_vol_sum5.alias("ask_depth_L5"),
        ]
    )

    # ── OFI across levels 1..5 ───────────────────────────────────────────────
    # Compute OFI_L1..OFI_L5, then sum and average across levels 1..5
    ofi_cols = []
    for i in range(1, 6):
        ofi_col = _level_ofi_expr(i)
        ob = ob.with_columns(ofi_col)
        ofi_cols.append(ofi_col.alias(f"OFI_L{i}"))
    # print(ob.columns)
    ob = ob.with_columns(
        [
            pl.sum_horizontal(ofi_cols).alias("OFI_L1_5"),
            (pl.sum_horizontal(ofi_cols) / len(ofi_cols)).alias("OFI_L1_5_avg"),
        ]
    )

    # ── Rolling mid-price volatility (30 s backward window) ─────────────────
    ob = ob.with_columns(
        [
            pl.col("mid").diff().alias("_mid_ret"),
            _to_datetime_us(pl.col("time")).alias("_t_dt"),
        ]
    ).with_columns(
        pl.col("_mid_ret") # mid_t / mid_{t-1} - 1
        .rolling_std_by("_t_dt", window_size="30s", closed="both", min_samples=2)
        .fill_null(0.0)
        .alias("rolling_vol_30s")
    ).drop("_mid_ret")

    # ── Signed volume (1 s and 5 s backward windows) ────────────────────────
    exec_df = messages.filter(pl.col("event_type").is_in([4, 5]))

    row_ids = pl.Series(range(len(ob)), dtype=pl.Int64)
    lob_times = ob["time"]

    for window_s, col_name in [(1.0, "signed_volume_1s"), (5.0, "signed_volume_5s")]:
        sv = _backward_rolling_signed_volume(
            exec_df["time"],
            exec_df["direction"],
            exec_df["size"],
            lob_times,
            row_ids,
            window_s,
        )
        ob = ob.with_columns(sv.alias(col_name))

    return ob.drop("_t_dt")