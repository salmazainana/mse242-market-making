from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd


REGULAR_START = "09:30:00"
REGULAR_END = "16:00:00"


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.name.endswith(".csv.gz"):
        return pd.read_csv(path, compression="gzip")
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def _timestamp_from_parts(df: pd.DataFrame, date_col: str = "date", time_col: str = "time_m", nano_col: str = "time_m_nano") -> pd.Series:
    base = pd.to_datetime(df[date_col].astype(str) + " " + df[time_col].astype(str), errors="coerce")
    if nano_col in df.columns:
        nano = pd.to_numeric(df[nano_col], errors="coerce").fillna(0)
        base = base + pd.to_timedelta(nano, unit="ns")
    return base


def _family_dir(data_root: Path, family: str) -> Path:
    return Path(data_root) / family


def available_ticker_dates(data_root: Path, family: str = "complete_nbbo") -> pd.DataFrame:
    """List downloaded ticker/date files produced by download_wrds_taq.py."""
    folder = _family_dir(Path(data_root), family)
    rows = []
    if not folder.exists():
        return pd.DataFrame(columns=["family", "ticker", "date", "path"])
    for path in sorted(folder.glob("*")):
        name = path.name
        if not (name.endswith(".parquet") or name.endswith(".csv.gz") or name.endswith(".csv")):
            continue
        stem = name.replace(".csv.gz", "").replace(".parquet", "").replace(".csv", "")
        marker = f"_{family}_"
        if marker not in stem:
            continue
        ticker, yyyymmdd = stem.split(marker, 1)
        if len(yyyymmdd) != 8 or not yyyymmdd.isdigit():
            continue
        rows.append({"family": family, "ticker": ticker, "date": yyyymmdd, "path": str(path)})
    return pd.DataFrame(rows)


def resolve_file(data_root: Path, family: str, ticker: str, yyyymmdd: str) -> Path:
    folder = _family_dir(Path(data_root), family)
    stems = [
        folder / f"{ticker}_{family}_{yyyymmdd}.parquet",
        folder / f"{ticker}_{family}_{yyyymmdd}.csv.gz",
        folder / f"{ticker}_{family}_{yyyymmdd}.csv",
    ]
    for path in stems:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {family} for {ticker} on {yyyymmdd}. Expected one of:\n" +
        "\n".join(str(p) for p in stems)
    )


def load_nbbo_day(data_root: Path, ticker: str, yyyymmdd: str,
                  start_time: str = REGULAR_START, end_time: str = REGULAR_END) -> pd.DataFrame:
    path = resolve_file(data_root, "complete_nbbo", ticker, yyyymmdd)
    df = _read_frame(path).copy()
    if "sym_root" in df.columns:
        df = df[df["sym_root"].astype(str).str.upper() == ticker.upper()].copy()
    df["timestamp"] = _timestamp_from_parts(df)
    for col in ["best_bid", "best_bidsizeshares", "best_ask", "best_asksizeshares"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    # Complete NBBO messages may update only one side. Reconstruct the full current state.
    state_cols = ["best_bid", "best_bidsizeshares", "best_ask", "best_asksizeshares"]
    df[state_cols] = df[state_cols].ffill()
    t = df["timestamp"].dt.time
    df = df[(t >= pd.to_datetime(start_time).time()) & (t < pd.to_datetime(end_time).time())]
    df = df[(df["best_bid"] > 0) & (df["best_ask"] > 0) & (df["best_ask"] >= df["best_bid"])].copy()
    df["ticker"] = ticker.upper()
    df["trade_date"] = yyyymmdd
    return df.reset_index(drop=True)


def load_trades_day(data_root: Path, ticker: str, yyyymmdd: str,
                    start_time: str = REGULAR_START, end_time: str = REGULAR_END) -> pd.DataFrame:
    path = resolve_file(data_root, "ctm", ticker, yyyymmdd)
    df = _read_frame(path).copy()
    if "sym_root" in df.columns:
        df = df[df["sym_root"].astype(str).str.upper() == ticker.upper()].copy()
    df["timestamp"] = _timestamp_from_parts(df)
    for col in ["price", "size"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "tr_corr" in df.columns:
        # Keep regular, uncorrected records. If values were parsed numerically, accept 0 too.
        ok = df["tr_corr"].astype(str).isin(["00", "0", "0.0", "nan", "<NA>"])
        df = df[ok | df["tr_corr"].isna()].copy()
    t = df["timestamp"].dt.time
    df = df[(t >= pd.to_datetime(start_time).time()) & (t < pd.to_datetime(end_time).time())]
    df = df[(df["price"] > 0) & (df["size"] > 0)].copy()
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["ticker"] = ticker.upper()
    df["trade_date"] = yyyymmdd
    return df


def load_optional_day(data_root: Path, family: str, ticker: str, yyyymmdd: str) -> pd.DataFrame | None:
    try:
        path = resolve_file(data_root, family, ticker, yyyymmdd)
    except FileNotFoundError:
        return None
    df = _read_frame(path).copy()
    if "sym_root" in df.columns:
        df = df[df["sym_root"].astype(str).str.upper() == ticker.upper()].copy()
    if "date" in df.columns and "time_m" in df.columns:
        df["timestamp"] = _timestamp_from_parts(df)
    return df


def load_taq_day(data_root: Path, ticker: str, yyyymmdd: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return reconstructed top-of-book NBBO state and consolidated trades."""
    return load_nbbo_day(data_root, ticker, yyyymmdd), load_trades_day(data_root, ticker, yyyymmdd)


def _ofi_events(nbbo: pd.DataFrame) -> pd.DataFrame:
    q = nbbo[["timestamp", "best_bid", "best_bidsizeshares", "best_ask", "best_asksizeshares"]].copy()
    pb = q["best_bid"].to_numpy(float)
    qb = q["best_bidsizeshares"].to_numpy(float)
    pa = q["best_ask"].to_numpy(float)
    qa = q["best_asksizeshares"].to_numpy(float)
    pb0, qb0 = np.roll(pb, 1), np.roll(qb, 1)
    pa0, qa0 = np.roll(pa, 1), np.roll(qa, 1)
    e = ((pb >= pb0) * qb - (pb <= pb0) * qb0 - (pa <= pa0) * qa + (pa >= pa0) * qa0).astype(float)
    e[0] = 0.0
    q["OFI_event"] = e
    return q[["timestamp", "OFI_event"]]


def _sign_trades(trades: pd.DataFrame, nbbo: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        out = trades.copy()
        out["mid_at_trade"] = np.nan
        out["trade_sign"] = np.nan
        out["signed_volume"] = np.nan
        return out
    state = nbbo[["timestamp", "best_bid", "best_ask"]].copy().sort_values("timestamp")
    state["mid_at_trade"] = (state["best_bid"] + state["best_ask"]) / 2.0
    t = pd.merge_asof(trades.sort_values("timestamp"), state[["timestamp", "mid_at_trade"]], on="timestamp", direction="backward")
    px = t["price"].to_numpy(float)
    mid = t["mid_at_trade"].to_numpy(float)
    sign = np.where(px > mid, 1.0, np.where(px < mid, -1.0, np.nan))
    # Tick-test fallback for midpoint trades.
    tick = np.sign(np.diff(px, prepend=np.nan))
    tick = pd.Series(tick).replace(0, np.nan).ffill().fillna(0).to_numpy(float)
    sign = np.where(np.isnan(sign), tick, sign)
    t["trade_sign"] = sign
    t["signed_volume"] = t["trade_sign"] * t["size"]
    return t


def make_topbook_features(nbbo: pd.DataFrame, trades: pd.DataFrame, snapshot_freq: str = "1s") -> pd.DataFrame:
    """Build leakage-free top-of-book features at a regular snapshot frequency."""
    if nbbo.empty:
        raise ValueError("NBBO dataframe is empty.")
    nbbo = nbbo.sort_values("timestamp").copy()
    trades = trades.sort_values("timestamp").copy()

    q = nbbo.set_index("timestamp")[["best_bid", "best_bidsizeshares", "best_ask", "best_asksizeshares"]]
    snapshots = q.resample(snapshot_freq).last().ffill().dropna().copy()
    snapshots["mid"] = (snapshots["best_bid"] + snapshots["best_ask"]) / 2.0
    snapshots["spread"] = snapshots["best_ask"] - snapshots["best_bid"]
    snapshots["relative_spread_bps"] = 1e4 * snapshots["spread"] / snapshots["mid"]
    denom = snapshots["best_bidsizeshares"] + snapshots["best_asksizeshares"]
    snapshots["imbalance_L1"] = np.where(denom > 0, (snapshots["best_bidsizeshares"] - snapshots["best_asksizeshares"]) / denom, 0.0)
    snapshots["microprice"] = np.where(
        denom > 0,
        (snapshots["best_ask"] * snapshots["best_bidsizeshares"] + snapshots["best_bid"] * snapshots["best_asksizeshares"]) / denom,
        snapshots["mid"],
    )

    ofi = _ofi_events(nbbo).set_index("timestamp")["OFI_event"].resample(snapshot_freq).sum().reindex(snapshots.index, fill_value=0.0)
    snapshots["OFI_L1_1s"] = ofi
    snapshots["OFI_L1_5s"] = snapshots["OFI_L1_1s"].rolling(5, min_periods=1).sum()
    snapshots["quote_updates_1s"] = nbbo.set_index("timestamp")["best_bid"].resample(snapshot_freq).count().reindex(snapshots.index, fill_value=0)

    signed = _sign_trades(trades, nbbo)
    if signed.empty:
        snapshots["signed_volume_1s"] = 0.0
        snapshots["trade_volume_1s"] = 0.0
        snapshots["trade_count_1s"] = 0.0
    else:
        sx = signed.set_index("timestamp")
        snapshots["signed_volume_1s"] = sx["signed_volume"].resample(snapshot_freq).sum().reindex(snapshots.index, fill_value=0.0)
        snapshots["trade_volume_1s"] = sx["size"].resample(snapshot_freq).sum().reindex(snapshots.index, fill_value=0.0)
        snapshots["trade_count_1s"] = sx["size"].resample(snapshot_freq).count().reindex(snapshots.index, fill_value=0.0)
    snapshots["signed_volume_5s"] = snapshots["signed_volume_1s"].rolling(5, min_periods=1).sum()
    snapshots["trade_volume_5s"] = snapshots["trade_volume_1s"].rolling(5, min_periods=1).sum()
    snapshots["mid_return_1s"] = snapshots["mid"].pct_change().fillna(0.0)
    snapshots["rolling_vol_30s"] = snapshots["mid_return_1s"].rolling(30, min_periods=5).std().fillna(0.0)
    snapshots = snapshots.reset_index()
    snapshots["ticker"] = nbbo["ticker"].iloc[0] if "ticker" in nbbo.columns else ""
    snapshots["trade_date"] = nbbo["trade_date"].iloc[0] if "trade_date" in nbbo.columns else snapshots["timestamp"].dt.strftime("%Y%m%d")
    snapshots["t_idx"] = np.arange(len(snapshots), dtype=int)
    return snapshots


def _future_trade_window_arrays(snapshots: pd.DataFrame, trades: pd.DataFrame, horizon_s: float):
    ts = snapshots["timestamp"].to_numpy(dtype="datetime64[ns]")
    trade_ts = trades["timestamp"].to_numpy(dtype="datetime64[ns]")
    trade_px = trades["price"].to_numpy(float)
    starts = np.searchsorted(trade_ts, ts, side="right")
    ends = np.searchsorted(trade_ts, ts + np.timedelta64(int(round(horizon_s * 1e9)), "ns"), side="right")
    return ts, trade_ts, trade_px, starts, ends


def make_fill_dataset(snapshots: pd.DataFrame, trades: pd.DataFrame, distances: Sequence[float], horizon_s: float = 7.0, rule: str = "cross") -> pd.DataFrame:
    """Create top-of-book fill labels. `cross` requires a trade through the quote; `touch` accepts equality."""
    if rule not in {"cross", "touch"}:
        raise ValueError("rule must be 'cross' or 'touch'")
    _, _, trade_px, starts, ends = _future_trade_window_arrays(snapshots, trades, horizon_s)
    min_px = np.full(len(snapshots), np.nan)
    max_px = np.full(len(snapshots), np.nan)
    for i, (a, b) in enumerate(zip(starts, ends)):
        if b > a:
            arr = trade_px[a:b]
            min_px[i] = np.nanmin(arr)
            max_px[i] = np.nanmax(arr)
    bid0 = snapshots["best_bid"].to_numpy(float)
    ask0 = snapshots["best_ask"].to_numpy(float)
    rows = []
    base = snapshots[["t_idx", "timestamp", "ticker", "trade_date"]].copy()
    for d in distances:
        bid_quote = bid0 - float(d)
        ask_quote = ask0 + float(d)
        if rule == "cross":
            yb = (min_px < bid_quote).astype(int)
            ya = (max_px > ask_quote).astype(int)
        else:
            yb = (min_px <= bid_quote).astype(int)
            ya = (max_px >= ask_quote).astype(int)
        bdf = base.copy(); bdf["d"] = float(d); bdf["side"] = "bid"; bdf["quote_price"] = bid_quote; bdf["Y"] = yb
        adf = base.copy(); adf["d"] = float(d); adf["side"] = "ask"; adf["quote_price"] = ask_quote; adf["Y"] = ya
        rows.extend([bdf, adf])
    return pd.concat(rows, ignore_index=True)


def _first_cross(trade_ts: np.ndarray, trade_px: np.ndarray, start: int, end: int, quote: float, side: str, rule: str):
    if end <= start:
        return None
    arr = trade_px[start:end]
    if side == "bid":
        mask = arr < quote if rule == "cross" else arr <= quote
    else:
        mask = arr > quote if rule == "cross" else arr >= quote
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None
    j = start + int(idx[0])
    return trade_ts[j]


def make_markout_dataset(snapshots: pd.DataFrame, trades: pd.DataFrame, distances: Sequence[float], fill_horizon_s: float = 7.0, markout_horizon_s: float = 5.0, rule: str = "cross") -> pd.DataFrame:
    """Create markout labels for proxy fills. Target is raw mid-price movement after the first proxy fill."""
    ts, trade_ts, trade_px, starts, ends = _future_trade_window_arrays(snapshots, trades, fill_horizon_s)
    snap_ts = snapshots["timestamp"].to_numpy(dtype="datetime64[ns]")
    snap_mid = snapshots["mid"].to_numpy(float)
    bid0 = snapshots["best_bid"].to_numpy(float)
    ask0 = snapshots["best_ask"].to_numpy(float)
    rows = []
    add_ns = np.timedelta64(int(round(markout_horizon_s * 1e9)), "ns")
    for i in range(len(snapshots)):
        for d in distances:
            for side, quote in (("bid", bid0[i] - float(d)), ("ask", ask0[i] + float(d))):
                fill_time = _first_cross(trade_ts, trade_px, starts[i], ends[i], quote, side, rule)
                if fill_time is None:
                    continue
                target_t = fill_time + add_ns
                j = np.searchsorted(snap_ts, target_t, side="right") - 1
                if j < 0 or j >= len(snap_mid):
                    continue
                rows.append({
                    "t_idx": int(snapshots["t_idx"].iloc[i]),
                    "timestamp": snapshots["timestamp"].iloc[i],
                    "ticker": snapshots["ticker"].iloc[i],
                    "trade_date": snapshots["trade_date"].iloc[i],
                    "d": float(d),
                    "side": side,
                    "fill_time": pd.Timestamp(fill_time),
                    "quote_price": float(quote),
                    "capture": float(snap_mid[i] - quote) if side == "bid" else float(quote - snap_mid[i]),
                    "Y": float(snap_mid[j] - snap_mid[i]),
                })
    return pd.DataFrame(rows)


def build_feature_panel(data_root: Path, tickers: Sequence[str] | None = None, dates: Sequence[str] | None = None,
                        max_days_per_ticker: int | None = None, snapshot_freq: str = "1s") -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    inventory = available_ticker_dates(data_root, "complete_nbbo")
    if inventory.empty:
        raise FileNotFoundError(f"No complete_nbbo files found below {data_root}")
    if tickers is not None:
        wanted = {x.upper() for x in tickers}
        inventory = inventory[inventory["ticker"].str.upper().isin(wanted)]
    if dates is not None:
        wanted_dates = {str(x).replace("-", "") for x in dates}
        inventory = inventory[inventory["date"].isin(wanted_dates)]
    inventory = inventory.sort_values(["ticker", "date"])
    if max_days_per_ticker is not None:
        inventory = inventory.groupby("ticker", group_keys=False).head(max_days_per_ticker)
    feats, trades_map = [], {}
    for _, row in inventory.iterrows():
        ticker, day = row["ticker"], row["date"]
        nbbo, trades = load_taq_day(data_root, ticker, day)
        features = make_topbook_features(nbbo, trades, snapshot_freq=snapshot_freq)
        feats.append(features)
        trades_map[(ticker, day)] = trades
    if not feats:
        raise ValueError("No ticker/day files matched the requested configuration.")
    return pd.concat(feats, ignore_index=True), trades_map


def chronological_day_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2):
    """Split by complete ticker-day groups; no row shuffling and no within-day leakage."""
    groups = df[["ticker", "trade_date"]].drop_duplicates().sort_values(["trade_date", "ticker"]).reset_index(drop=True)
    n = len(groups)
    if n < 3:
        raise ValueError("Need at least 3 ticker-day groups for train/validation/test splitting.")
    n_train = max(1, int(np.floor(train_frac * n)))
    n_val = max(1, int(np.floor(val_frac * n)))
    if n_train + n_val >= n:
        n_val = 1
        n_train = n - 2
    key = lambda x: set(map(tuple, x[["ticker", "trade_date"]].to_numpy()))
    trk, vak, tek = key(groups.iloc[:n_train]), key(groups.iloc[n_train:n_train+n_val]), key(groups.iloc[n_train+n_val:])
    keys = list(zip(df["ticker"], df["trade_date"]))
    return df[[k in trk for k in keys]].copy(), df[[k in vak for k in keys]].copy(), df[[k in tek for k in keys]].copy(), groups


@dataclass
class SimResult:
    state_log: pd.DataFrame
    trades: pd.DataFrame
    summary: dict


def fixed_distance_policy(distance: float) -> Callable:
    def _policy(state: pd.Series, inventory: int):
        return float(distance), float(distance)
    return _policy


def simulate_topbook(snapshots: pd.DataFrame, trades: pd.DataFrame, policy: Callable,
                     quote_size: int = 100, start_idx: int = 0, end_idx: int | None = None,
                     max_abs_inventory: int = 1000, rule: str = "cross") -> SimResult:
    """Replay a simple top-of-book simulator. Quotes live until the next regular snapshot."""
    if rule not in {"cross", "touch"}:
        raise ValueError("rule must be 'cross' or 'touch'")
    s = snapshots.sort_values("timestamp").reset_index(drop=True).copy()
    tr = trades.sort_values("timestamp").reset_index(drop=True).copy()
    if end_idx is None:
        end_idx = len(s) - 1
    end_idx = min(end_idx, len(s) - 1)
    trade_ts = tr["timestamp"].to_numpy(dtype="datetime64[ns]")
    trade_px = tr["price"].to_numpy(float)
    cash = 0.0
    inv = 0
    fills = []
    logs = []
    for i in range(start_idx, end_idx):
        row = s.iloc[i]
        now = np.datetime64(row["timestamp"], "ns")
        nxt = np.datetime64(s.iloc[i+1]["timestamp"], "ns")
        d_bid, d_ask = policy(row, inv)
        our_bid = float(row["best_bid"] - d_bid)
        our_ask = float(row["best_ask"] + d_ask)
        a = int(np.searchsorted(trade_ts, now, side="right"))
        b = int(np.searchsorted(trade_ts, nxt, side="right"))
        bid_t = _first_cross(trade_ts, trade_px, a, b, our_bid, "bid", rule)
        ask_t = _first_cross(trade_ts, trade_px, a, b, our_ask, "ask", rule)
        events = []
        if bid_t is not None: events.append((bid_t, "bid"))
        if ask_t is not None: events.append((ask_t, "ask"))
        events.sort(key=lambda x: x[0])
        for fill_time, side in events:
            if side == "bid" and inv + quote_size <= max_abs_inventory:
                cash -= quote_size * our_bid
                inv += quote_size
                fills.append({"timestamp": pd.Timestamp(fill_time), "side": side, "price": our_bid, "size": quote_size, "inventory_after": inv})
            elif side == "ask" and inv - quote_size >= -max_abs_inventory:
                cash += quote_size * our_ask
                inv -= quote_size
                fills.append({"timestamp": pd.Timestamp(fill_time), "side": side, "price": our_ask, "size": quote_size, "inventory_after": inv})
        pnl = cash + inv * float(row["mid"])
        logs.append({"timestamp": row["timestamp"], "mid": float(row["mid"]), "our_bid": our_bid, "our_ask": our_ask, "inventory": inv, "cash": cash, "mark_to_market_pnl": pnl})
    state_log = pd.DataFrame(logs)
    fills_df = pd.DataFrame(fills)
    pnl = state_log["mark_to_market_pnl"] if not state_log.empty else pd.Series(dtype=float)
    invs = state_log["inventory"] if not state_log.empty else pd.Series(dtype=float)
    summary = {
        "total_pnl": float(pnl.iloc[-1]) if len(pnl) else 0.0,
        "number_of_fills": int(len(fills_df)),
        "filled_shares": int(fills_df["size"].sum()) if not fills_df.empty else 0,
        "mean_inventory": float(invs.mean()) if len(invs) else 0.0,
        "std_inventory": float(invs.std(ddof=0)) if len(invs) else 0.0,
        "max_abs_inventory": int(invs.abs().max()) if len(invs) else 0,
    }
    return SimResult(state_log=state_log, trades=fills_df, summary=summary)
