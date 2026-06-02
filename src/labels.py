"""
Fill-probability and markout label construction for LOBSTER LOB data.

Fill label rule (simplified, infinite queue priority):
  Y_bid(t, d) = 1 if any execution (event_type in {4,5}, direction=-1)
                has price <= mid_t - d within (t, t + horizon_sec]
  Y_ask(t, d) = 1 if any execution (event_type in {4,5}, direction=+1)
                has price >= mid_t + d within (t, t + horizon_sec]

Markout label rule:
  For each (t, d, side), find the FIRST qualifying execution tau in (t, t+H].
  markout = m_{tau + H'} - m_tau  (same formula for both sides).
"""

from __future__ import annotations
import numpy as np
import polars as pl


def _to_datetime_us(col: pl.Expr) -> pl.Expr:
    """Convert float-seconds expression to Datetime[us] (microsecond precision)."""
    return pl.from_epoch((col * 1_000_000).cast(pl.Int64), time_unit="us")


def _forward_rolling_min(
    exec_times: pl.Series,
    exec_prices: pl.Series,
    lob_times: pl.Series,
    H: float,
) -> pl.Series:
    """
    For each LOB event time t, compute min(exec_price) for executions in [t, t+H].

    Uses the reverse-time trick: sort by (max_t - time) ascending so that a
    standard backward-looking rolling window becomes a forward-looking window
    in real time.

    Returns Float64 Series of length len(lob_times), null where no execution
    falls in the window.
    """
    N_lob = len(lob_times)
    N_exec = len(exec_times)

    lob_df = pl.DataFrame({
        "time": lob_times.cast(pl.Float64),
        "exec_price": pl.Series([None] * N_lob, dtype=pl.Float64),
        "row_id": pl.Series(range(N_lob), dtype=pl.Int64),
    })
    exec_df = pl.DataFrame({
        "time": exec_times.cast(pl.Float64),
        "exec_price": exec_prices.cast(pl.Float64),
        "row_id": pl.Series([-1] * N_exec, dtype=pl.Int64),
    })

    combined = pl.concat([lob_df, exec_df])

    # Reverse time so backward rolling = forward in real time
    max_t = combined["time"].max() + H + 1.0
    combined = combined.with_columns(
        _to_datetime_us(pl.lit(max_t) - pl.col("time")).alias("rev_dt")
    ).sort("rev_dt")

    combined = combined.with_columns(
        pl.col("exec_price")
        .rolling_min_by("rev_dt", window_size=f"{int(H * 1000)}ms", closed="both")
        .alias("fwd_min_price")
    )

    return (
        combined
        .filter(pl.col("row_id") >= 0)
        .sort("row_id")
        ["fwd_min_price"]
    )


def _forward_rolling_max(
    exec_times: pl.Series,
    exec_prices: pl.Series,
    lob_times: pl.Series,
    H: float,
) -> pl.Series:
    """
    For each LOB event time t, compute max(exec_price) for executions in [t, t+H].
    """
    N_lob = len(lob_times)
    N_exec = len(exec_times)

    lob_df = pl.DataFrame({
        "time": lob_times.cast(pl.Float64),
        "exec_price": pl.Series([None] * N_lob, dtype=pl.Float64),
        "row_id": pl.Series(range(N_lob), dtype=pl.Int64),
    })
    exec_df = pl.DataFrame({
        "time": exec_times.cast(pl.Float64),
        "exec_price": exec_prices.cast(pl.Float64),
        "row_id": pl.Series([-1] * N_exec, dtype=pl.Int64),
    })

    combined = pl.concat([lob_df, exec_df])

    max_t = combined["time"].max() + H + 1.0
    combined = combined.with_columns(
        _to_datetime_us(pl.lit(max_t) - pl.col("time")).alias("rev_dt")
    ).sort("rev_dt")

    combined = combined.with_columns(
        pl.col("exec_price")
        .rolling_max_by("rev_dt", window_size=f"{int(H * 1000)}ms", closed="both")
        .alias("fwd_max_price")
    )

    return (
        combined
        .filter(pl.col("row_id") >= 0)
        .sort("row_id")
        ["fwd_max_price"]
    )


def make_fill_labels(
    messages: pl.DataFrame,
    orderbook: pl.DataFrame,
    distances: list[float],
    horizon_sec: float,
) -> pl.DataFrame:
    """
    Build binary fill-probability labels for each (event_index, distance, side).

    Parameters
    ----------
    messages   : LOBSTER message file (row-aligned with orderbook)
    orderbook  : LOBSTER orderbook file
    distances  : list of quote distances in dollars (e.g. [0.01, 0.02, ...])
    horizon_sec: fill horizon H in seconds

    Returns
    -------
    Long-format DataFrame with columns:
      t_idx        int64   — event (row) index in the original orderbook
      time         f64     — event timestamp (seconds since midnight)
      mid          f64     — mid-price at event time
      d            f64     — quote distance in dollars
      side         str     — "bid" or "ask"
      Y            i8      — 1 if fill would occur, 0 otherwise
      target_price f64     — hypothetical quote price (mid ± d)
    """
    ob = orderbook.with_row_index("t_idx").with_columns(
        messages["time"].alias("time"),
        ((pl.col("ask_p1") + pl.col("bid_p1")) / 2).alias("mid"),
    )

    # Execution events only; split by direction
    exec_df = messages.filter(pl.col("event_type").is_in([4, 5]))
    bid_exec = exec_df.filter(pl.col("direction") == -1)   # sells hit bids
    ask_exec = exec_df.filter(pl.col("direction") == 1)    # buys hit asks

    lob_times = ob["time"]

    # Compute forward rolling aggregates once (reused across all distances)
    fwd_min_bid = _forward_rolling_min(
        bid_exec["time"], bid_exec["price"], lob_times, horizon_sec
    ) # fwd_min[t] = le prix minimum parmi toutes les executions réelles qui ont eu lieu dans [t, t+H']
    fwd_max_ask = _forward_rolling_max(
        ask_exec["time"], ask_exec["price"], lob_times, horizon_sec
    )

    base = ob.select(["t_idx", "time", "mid"])
    mid = ob["mid"]

    chunks: list[pl.DataFrame] = []
    for d in distances:
        bid_price = mid - d
        ask_price = mid + d

        # Null fwd value → no execution in window → Y=0
        y_bid = (fwd_min_bid <= bid_price).fill_null(False).cast(pl.Int8)
        y_ask = (fwd_max_ask >= ask_price).fill_null(False).cast(pl.Int8)

        chunks.append(
            base.with_columns(
                pl.lit(d).cast(pl.Float64).alias("d"),
                pl.lit("bid").alias("side"),
                y_bid.alias("Y"),
                bid_price.alias("target_price"),
            )
        )
        chunks.append(
            base.with_columns(
                pl.lit(d).cast(pl.Float64).alias("d"),
                pl.lit("ask").alias("side"),
                y_ask.alias("Y"),
                ask_price.alias("target_price"),
            )
        )

    return pl.concat(chunks).select(
        ["t_idx", "time", "mid", "d", "side", "Y", "target_price"]
    )


def make_markout_labels(
    messages: pl.DataFrame,
    orderbook: pl.DataFrame,
    distances: list[float],
    horizon_sec: float,
    markout_sec: float,
) -> pl.DataFrame:
    """
    Build post-fill markout labels for each (event_index, distance, side).

    For each LOB event t and distance d, finds the FIRST execution within
    (t, t + horizon_sec] that would have filled a counterfactual quote at mid_t ± d,
    then measures the subsequent mid-price change over markout_sec seconds.

    Parameters
    ----------
    messages     : LOBSTER message file (row-aligned with orderbook)
    orderbook    : LOBSTER orderbook file
    distances    : quote distances in dollars (e.g. [0.01, 0.02, ...])
    horizon_sec  : fill-search horizon H in seconds
    markout_sec  : markout horizon H' in seconds (how far ahead to measure mid change)

    Returns
    -------
    Long-format DataFrame with columns:
      t_idx    int64  — event (row) index in the original orderbook
      time     f64    — event timestamp (seconds since midnight)
      mid      f64    — mid-price at event time
      d        f64    — quote distance in dollars
      side     str    — "bid" or "ask"
      markout  f64    — m_{tau + H'} - m_tau, in dollars (same sign convention both sides)
      tau      f64    — timestamp of the qualifying fill execution
      m_tau    f64    — mid-price at the fill event (orderbook row of that execution)
    Only rows where a fill occurred AND a future mid is available are returned.

    Implementation note
    -------------------
    The outer loop over exec events (O(N_exec) where N_exec << N_lob) with vectorised
    numpy inner operations is used because the "first qualifying fill" condition couples
    the event time t to the execution time τ and price p in a way that precludes a
    simple rolling-window aggregation: the price threshold m_t - d varies per LOB event.
    """
    ob = orderbook.with_row_index("t_idx").with_columns(
        messages["time"].alias("time"),
        ((pl.col("ask_p1") + pl.col("bid_p1")) / 2).alias("mid"),
    )

    lob_times = ob["time"].to_numpy()
    lob_mids = ob["mid"].to_numpy()
    N_lob = len(lob_times)

    # Preserve original message/orderbook row index so we can look up m_tau
    msgs_with_idx = messages.with_row_index("msg_idx")
    exec_msgs = msgs_with_idx.filter(pl.col("event_type").is_in([4, 5])) # execution visible or hidden

    chunks: list[pl.DataFrame] = []

    for side, direction in [("bid", -1), ("ask", 1)]:
        exec_side = (
            exec_msgs
            .filter(pl.col("direction") == direction)
            .sort("time")
        )
        exec_times = exec_side["time"].to_numpy()
        exec_prices = exec_side["price"].to_numpy()
        exec_orig_idx = exec_side["msg_idx"].to_numpy()  # original LOB/orderbook row
        N_exec = len(exec_times)

        for d in distances:
            # fill_exec_i[t] = index into exec_times of the first qualifying fill for
            # LOB event t; -1 means no qualifying fill found.
            fill_exec_i = np.full(N_lob, -1, dtype=np.int64)

            # Sweep execs in ascending time order.  For each exec at (tau, p), the
            # LOB events whose fill window (t, t+H] contains tau are those with
            # t in [tau-H, tau).  Among unfilled LOB events in that slice that also
            # satisfy the price condition, this exec is their first qualifying fill.
            for i in range(N_exec):
                tau = exec_times[i]
                p = exec_prices[i]

                lo = int(np.searchsorted(lob_times, tau - horizon_sec, side="left"))
                hi = int(np.searchsorted(lob_times, tau, side="left"))
                if lo >= hi:
                    continue

                unfilled = fill_exec_i[lo:hi] < 0
                if not unfilled.any():
                    continue

                if side == "bid":
                    # exec at p fills bid quote at m_t - d iff p <= m_t - d
                    qual = lob_mids[lo:hi] >= p + d
                else:
                    # exec at p fills ask quote at m_t + d iff p >= m_t + d
                    qual = lob_mids[lo:hi] <= p - d

                mask = unfilled & qual
                if mask.any():
                    abs_idx = np.nonzero(mask)[0] + lo
                    fill_exec_i[abs_idx] = i

            # Collect filled LOB events
            filled_mask = fill_exec_i >= 0
            if not filled_mask.any():
                continue

            filled_lob_idx = np.nonzero(filled_mask)[0]  # global LOB row indices
            ei = fill_exec_i[filled_lob_idx]             # exec_times index for each

            tau_arr = exec_times[ei]
            orig_row = exec_orig_idx[ei]  # original orderbook row of the fill exec
            m_tau_arr = lob_mids[orig_row]

            # Forward search: first LOB row at or after tau + markout_sec
            future_idx = np.searchsorted(lob_times, tau_arr + markout_sec, side="left")
            valid = future_idx < N_lob
            if not valid.any():
                continue

            sel_lob = filled_lob_idx[valid]
            tau_v = tau_arr[valid]
            m_tau_v = m_tau_arr[valid]
            m_future_v = lob_mids[future_idx[valid]]
            markout_v = m_future_v - m_tau_v

            chunks.append(pl.DataFrame({
                "t_idx": ob["t_idx"].to_numpy()[sel_lob].astype(np.int64),
                "time": lob_times[sel_lob],
                "mid": lob_mids[sel_lob],
                "d": np.full(len(sel_lob), d, dtype=np.float64),
                "side": pl.Series([side] * len(sel_lob)),
                "markout": markout_v,
                "tau": tau_v,
                "m_tau": m_tau_v,
            }))

    if not chunks:
        return pl.DataFrame(schema={
            "t_idx": pl.Int64, "time": pl.Float64, "mid": pl.Float64,
            "d": pl.Float64, "side": pl.Utf8, "markout": pl.Float64,
            "tau": pl.Float64, "m_tau": pl.Float64,
        })

    return (
        pl.concat(chunks)
        .sort(["t_idx", "side", "d"])
        .select(["t_idx", "time", "mid", "d", "side", "markout", "tau", "m_tau"])
    )
