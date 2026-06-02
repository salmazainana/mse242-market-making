"""
Event replay simulator for LOBSTER limit order book data.

The replay loop treats LOBSTER orderbook row i as the book state after
message i. Active quotes from the previous row are tested against message i,
then the policy is called using row i features to set quotes for future events.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from inspect import Parameter, signature
from math import ceil, floor, sqrt
from statistics import mean, pstdev
from typing import Any, Callable, NamedTuple

import polars as pl

from src.features import make_features


STATE_COLUMNS = [
    "time",
    "mid",
    "microprice",
    "spread",
    "imbalance_L1",
    "imbalance_L5",
    "bid_depth_L5",
    "ask_depth_L5",
    "OFI_L1",
    "rolling_vol_30s",
    "signed_volume_1s",
    "signed_volume_5s",
]


class BacktestResult(NamedTuple):
    trades: pl.DataFrame
    state_log: pl.DataFrame
    summary: dict[str, Any]


@dataclass
class QuoteState:
    side: str
    price: float | None = None
    remaining_size: int = 0
    queue_position: int = 0
    filled_this_event: bool = False

    @property
    def active(self) -> bool:
        return self.price is not None and self.remaining_size > 0


def fixed_distance_policy(
    state: dict[str, Any],
    inventory: int,
    params: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """Dummy policy: quote the same distance on both sides."""
    del state, inventory
    params = params or {}
    distance = float(params.get("fixed_distance", params.get("distance", 0.03)))
    return distance, distance


def replay(
    messages: pl.DataFrame,
    orderbook: pl.DataFrame,
    policy_fn: Callable[..., tuple[float, float]],
    params: dict[str, Any] | None = None,
) -> BacktestResult:
    """
    Replay LOBSTER messages with two synthetic limit orders.

    Parameters
    ----------
    messages
        LOBSTER message DataFrame from ``src.lob.load_lobster_day``.
    orderbook
        Row-aligned LOBSTER orderbook DataFrame from the same loader.
    policy_fn
        Callable returning ``(d_bid, d_ask)`` in dollars. It may accept either
        ``(state, inventory, params)`` or ``(state, inventory)``.
    params
        Optional simulator parameters. Common keys:
        ``quote_size`` (default 100), ``tick_size`` (default 0.01),
        ``initial_inventory`` (default 0), ``initial_cash`` (default 0.0),
        ``start_idx``, ``end_idx``, ``start_time``, ``end_time``,
        ``features`` (optional output of ``make_features``),
        ``include_hidden_executions`` (default False), and
        ``requote_after_fill`` (default True).
    """
    params = dict(params or {})
    if len(messages) != len(orderbook):
        raise ValueError("messages and orderbook must be row-aligned and equal length")

    tick_size = float(params.get("tick_size", 0.01))
    quote_size = int(params.get("quote_size", 100))
    include_hidden = bool(params.get("include_hidden_executions", False))
    requote_after_fill = bool(params.get("requote_after_fill", True))

    features = params.get("features")
    if features is None:
        features = _make_state_features(messages, orderbook)
    else:
        features = _prepare_state_features(features)
        if len(features) != len(messages):
            raise ValueError("precomputed features must have the same length as messages")
    n_rows = len(messages)
    times = messages["time"].to_list()
    start_idx, end_idx = _resolve_bounds(params, times, n_rows)
    call_policy = _make_policy_caller(policy_fn)

    msg_time = messages["time"].to_list()
    msg_type = messages["event_type"].to_list()
    msg_size = messages["size"].to_list()
    msg_price_ticks = [_price_to_ticks(p, tick_size) for p in messages["price"]]
    msg_direction = messages["direction"].to_list()
    mids = features["mid"].to_list()
    state_rows = features.select(STATE_COLUMNS).iter_rows(named=True)
    state_iter = enumerate(state_rows)

    bid_quote = QuoteState(side="bid")
    ask_quote = QuoteState(side="ask")
    inventory = int(params.get("initial_inventory", 0))
    cash = float(params.get("initial_cash", 0.0))

    trades: list[dict[str, Any]] = []
    state_log: list[dict[str, Any]] = []
    pnl_path: list[float] = []
    inventory_path: list[int] = []

    for i, state in state_iter:
        if i < start_idx:
            continue
        if i >= end_idx:
            break

        bid_quote.filled_this_event = False
        ask_quote.filled_this_event = False

        if bid_quote.active or ask_quote.active:
            fill_records = _process_message(
                i=i,
                time=msg_time[i],
                event_type=int(msg_type[i]),
                direction=int(msg_direction[i]),
                size=int(msg_size[i]),
                price_ticks=msg_price_ticks[i],
                tick_size=tick_size,
                include_hidden_executions=include_hidden,
                bid_quote=bid_quote,
                ask_quote=ask_quote,
            )
            for record in fill_records:
                if record["side"] == "bid":
                    inventory += record["size"]
                    cash -= record["price"] * record["size"]
                else:
                    inventory -= record["size"]
                    cash += record["price"] * record["size"]
                record["inventory_after"] = inventory
                record["cash_after"] = cash
                trades.append(record)

        _bound_queue_to_visible_book(bid_quote, orderbook, i, tick_size)
        _bound_queue_to_visible_book(ask_quote, orderbook, i, tick_size)

        d_bid, d_ask = call_policy(state, inventory, params)
        desired_bid = _round_bid_price(float(state["mid"]) - float(d_bid), tick_size)
        desired_ask = _round_ask_price(float(state["mid"]) + float(d_ask), tick_size)

        _sync_quote(
            quote=bid_quote,
            desired_price=desired_bid,
            quote_size=quote_size,
            orderbook=orderbook,
            row_idx=i,
            tick_size=tick_size,
            requote_after_fill=requote_after_fill,
        )
        _sync_quote(
            quote=ask_quote,
            desired_price=desired_ask,
            quote_size=quote_size,
            orderbook=orderbook,
            row_idx=i,
            tick_size=tick_size,
            requote_after_fill=requote_after_fill,
        )

        pnl = cash + inventory * float(mids[i])
        pnl_path.append(pnl)
        inventory_path.append(inventory)
        state_log.append(
            {
                "event_idx": i,
                "time": msg_time[i],
                "mid": mids[i],
                "our_bid": bid_quote.price,
                "our_ask": ask_quote.price,
                "bid_queue_position": bid_quote.queue_position,
                "ask_queue_position": ask_quote.queue_position,
                "inventory": inventory,
                "cash": cash,
                "mark_to_market_pnl": pnl,
            }
        )

    trades_df = _trades_frame(trades)
    state_log_df = _state_log_frame(state_log)
    summary = _build_summary(trades_df, state_log_df, pnl_path, inventory_path)
    return BacktestResult(trades=trades_df, state_log=state_log_df, summary=summary)


def _make_state_features(messages: pl.DataFrame, orderbook: pl.DataFrame) -> pl.DataFrame:
    return _prepare_state_features(make_features(messages, orderbook))


def _prepare_state_features(features: pl.DataFrame) -> pl.DataFrame:
    missing = [col for col in STATE_COLUMNS if col not in features.columns]
    if missing:
        raise ValueError(f"features is missing required state columns: {missing}")
    existing = [col for col in STATE_COLUMNS if col in features.columns]
    return features.with_columns(
        [pl.col(col).fill_null(0).fill_nan(0).alias(col) for col in existing]
    )


def _resolve_bounds(
    params: dict[str, Any],
    times: list[float],
    n_rows: int,
) -> tuple[int, int]:
    start_idx = int(params.get("start_idx", 0))
    end_idx = params.get("end_idx", n_rows)
    end_idx = n_rows if end_idx is None else int(end_idx)

    if "start_time" in params and params["start_time"] is not None:
        start_idx = max(start_idx, bisect_left(times, float(params["start_time"])))
    if "end_time" in params and params["end_time"] is not None:
        end_idx = min(end_idx, bisect_right(times, float(params["end_time"])))

    start_idx = max(0, min(start_idx, n_rows))
    end_idx = max(start_idx, min(end_idx, n_rows))
    return start_idx, end_idx


def _process_message(
    i: int,
    time: float,
    event_type: int,
    direction: int,
    size: int,
    price_ticks: int,
    tick_size: float,
    include_hidden_executions: bool,
    bid_quote: QuoteState,
    ask_quote: QuoteState,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    visible_execution = event_type == 4
    hidden_execution = event_type == 5
    deletion_or_cancel = event_type in (2, 3)

    if visible_execution or (hidden_execution and include_hidden_executions):
        # LOBSTER execution direction is the side of the resting limit order:
        # direction=+1 executes a buy limit order, so an incoming sell hits bids.
        if direction == 1:
            record = _apply_execution(
                quote=bid_quote,
                i=i,
                time=time,
                size=size,
                price_ticks=price_ticks,
                tick_size=tick_size,
                fill_type="hidden_execution" if hidden_execution else "visible_execution",
            )
            if record:
                records.append(record)
        elif direction == -1:
            record = _apply_execution(
                quote=ask_quote,
                i=i,
                time=time,
                size=size,
                price_ticks=price_ticks,
                tick_size=tick_size,
                fill_type="hidden_execution" if hidden_execution else "visible_execution",
            )
            if record:
                records.append(record)

    if deletion_or_cancel:
        if direction == 1:
            _apply_cancel_or_delete(bid_quote, size, price_ticks, tick_size)
        elif direction == -1:
            _apply_cancel_or_delete(ask_quote, size, price_ticks, tick_size)

    return records


def _apply_execution(
    quote: QuoteState,
    i: int,
    time: float,
    size: int,
    price_ticks: int,
    tick_size: float,
    fill_type: str,
) -> dict[str, Any] | None:
    if not quote.active or _price_to_ticks(quote.price, tick_size) != price_ticks:
        return None

    if size <= quote.queue_position:
        quote.queue_position -= size
        return None

    fill_size = min(size - quote.queue_position, quote.remaining_size)
    quote.queue_position = 0
    quote.remaining_size -= fill_size
    quote.filled_this_event = fill_size > 0

    if fill_size <= 0:
        return None

    price = _ticks_to_price(price_ticks, tick_size)
    return {
        "event_idx": i,
        "time": time,
        "side": quote.side,
        "price": price,
        "size": fill_size,
        "fill_type": fill_type,
    }


def _apply_cancel_or_delete(
    quote: QuoteState,
    size: int,
    price_ticks: int,
    tick_size: float,
) -> None:
    if not quote.active or _price_to_ticks(quote.price, tick_size) != price_ticks:
        return
    quote.queue_position = max(0, quote.queue_position - size)


def _bound_queue_to_visible_book(
    quote: QuoteState,
    orderbook: pl.DataFrame,
    row_idx: int,
    tick_size: float,
) -> None:
    if not quote.active:
        return
    visible_volume = _visible_volume_at_price(orderbook, row_idx, quote.side, quote.price, tick_size)
    quote.queue_position = min(quote.queue_position, visible_volume)


def _sync_quote(
    quote: QuoteState,
    desired_price: float,
    quote_size: int,
    orderbook: pl.DataFrame,
    row_idx: int,
    tick_size: float,
    requote_after_fill: bool,
) -> None:
    same_price = quote.active and (
        _price_to_ticks(quote.price, tick_size) == _price_to_ticks(desired_price, tick_size)
    )
    should_rejoin = (
        not same_price
        or quote.remaining_size <= 0
        or (quote.filled_this_event and requote_after_fill)
    )
    if not should_rejoin:
        return

    quote.price = desired_price
    quote.remaining_size = quote_size
    quote.queue_position = _visible_volume_at_price(
        orderbook, row_idx, quote.side, desired_price, tick_size
    )
    quote.filled_this_event = False


def _visible_volume_at_price(
    orderbook: pl.DataFrame,
    row_idx: int,
    side: str,
    price: float | None,
    tick_size: float,
) -> int:
    if price is None:
        return 0

    target_ticks = _price_to_ticks(price, tick_size)
    price_prefix = "bid_p" if side == "bid" else "ask_p"
    volume_prefix = "bid_v" if side == "bid" else "ask_v"
    levels = _available_levels(orderbook, price_prefix)

    for level in levels:
        level_price = orderbook[f"{price_prefix}{level}"][row_idx]
        if _price_to_ticks(level_price, tick_size) == target_ticks:
            return int(orderbook[f"{volume_prefix}{level}"][row_idx])
    return 0


def _available_levels(orderbook: pl.DataFrame, price_prefix: str) -> list[int]:
    levels = []
    level = 1
    while f"{price_prefix}{level}" in orderbook.columns:
        levels.append(level)
        level += 1
    return levels


def _make_policy_caller(
    policy_fn: Callable[..., tuple[float, float]],
) -> Callable[[dict[str, Any], int, dict[str, Any]], tuple[float, float]]:
    sig = signature(policy_fn)
    positional = [
        param
        for param in sig.parameters.values()
        if param.kind
        in (
            Parameter.POSITIONAL_ONLY,
            Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        param.kind == Parameter.VAR_POSITIONAL for param in sig.parameters.values()
    )
    if has_varargs or len(positional) >= 3:
        return policy_fn

    def call_without_params(
        state: dict[str, Any],
        inventory: int,
        params: dict[str, Any],
    ) -> tuple[float, float]:
        del params
        return policy_fn(state, inventory)

    return call_without_params


def _round_bid_price(price: float, tick_size: float) -> float:
    return _ticks_to_price(floor((price + 1e-12) / tick_size), tick_size)


def _round_ask_price(price: float, tick_size: float) -> float:
    return _ticks_to_price(ceil((price - 1e-12) / tick_size), tick_size)


def _price_to_ticks(price: float | None, tick_size: float) -> int:
    if price is None:
        return 0
    return int(round(float(price) / tick_size))


def _ticks_to_price(ticks: int, tick_size: float) -> float:
    return round(ticks * tick_size, 10)


def _trades_frame(records: list[dict[str, Any]]) -> pl.DataFrame:
    schema = {
        "event_idx": pl.Int64,
        "time": pl.Float64,
        "side": pl.Utf8,
        "price": pl.Float64,
        "size": pl.Int64,
        "fill_type": pl.Utf8,
        "inventory_after": pl.Int64,
        "cash_after": pl.Float64,
    }
    if not records:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(records, schema=schema)


def _state_log_frame(records: list[dict[str, Any]]) -> pl.DataFrame:
    schema = {
        "event_idx": pl.Int64,
        "time": pl.Float64,
        "mid": pl.Float64,
        "our_bid": pl.Float64,
        "our_ask": pl.Float64,
        "bid_queue_position": pl.Int64,
        "ask_queue_position": pl.Int64,
        "inventory": pl.Int64,
        "cash": pl.Float64,
        "mark_to_market_pnl": pl.Float64,
    }
    if not records:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(records, schema=schema)


def _build_summary(
    trades: pl.DataFrame,
    state_log: pl.DataFrame,
    pnl_path: list[float],
    inventory_path: list[int],
) -> dict[str, Any]:
    pnl_diffs = [pnl_path[i] - pnl_path[i - 1] for i in range(1, len(pnl_path))]
    pnl_std = pstdev(pnl_diffs) if len(pnl_diffs) > 1 else 0.0
    sharpe = (mean(pnl_diffs) / pnl_std * sqrt(len(pnl_diffs))) if pnl_std > 0 else None

    final_pnl = pnl_path[-1] if pnl_path else 0.0
    mean_inventory = mean(inventory_path) if inventory_path else 0.0
    std_inventory = pstdev(inventory_path) if len(inventory_path) > 1 else 0.0
    max_abs_inventory = max((abs(q) for q in inventory_path), default=0)

    return {
        "total_pnl": final_pnl,
        "mean_inventory": mean_inventory,
        "std_inventory": std_inventory,
        "max_abs_inventory": max_abs_inventory,
        "number_of_fills": trades.height,
        "filled_shares": int(trades["size"].sum()) if trades.height else 0,
        "sharpe_ratio": sharpe,
        "start_time": state_log["time"][0] if state_log.height else None,
        "end_time": state_log["time"][-1] if state_log.height else None,
        "number_of_events": state_log.height,
    }
