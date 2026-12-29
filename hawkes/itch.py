"""Filter and replay Nasdaq TotalView-ITCH 5.0 records."""

from __future__ import annotations

import numpy as np
from numba import njit
from numba.core import types
from numba.typed import Dict

EXECUTION_DTYPE = np.dtype([
    ("ts", "i8"), ("side", "i1"), ("kind", "u1"), ("price", "i4"),
    ("shares", "i4"), ("ref", "u8"), ("match", "u8"), ("bid", "i4"),
    ("ask", "i4"),
])
_ORDER_VALUE = types.Tuple((types.int8, types.int32, types.int64))
CROSS_DTYPE = np.dtype([
    ("ts", "i8"), ("type", "u1"), ("price", "i4"), ("shares", "i8"),
])


@njit
def _integer(data, start, size):
    value = 0
    for pos in range(start, start + size):
        value = (value << 8) | int(data[pos])
    return value


@njit
def _scan(data, names, locates):
    output = np.empty((len(names), len(data)), dtype=np.uint8)
    sizes = np.zeros(len(names), dtype=np.int64)
    pos = 0
    while pos + 2 <= len(data):
        length = _integer(data, pos, 2)
        end = pos + 2 + length
        if end > len(data):
            break
        if length == 0:  # end-of-session marker in some files
            pos = end
            continue
        kind = data[pos + 2]
        locate = _integer(data, pos + 3, 2)
        if kind == 82 and length >= 19:  # R supplies the day's locate mapping.
            for symbol in range(len(names)):
                equal = True
                for char in range(8):
                    if data[pos + 13 + char] != names[symbol, char]:
                        equal = False
                        break
                if equal:
                    locates[locate] = symbol
                    break
        symbol = locates[locate]
        if symbol >= 0:
            start = sizes[symbol]
            output[symbol, start:start + end - pos] = data[pos:end]
            sizes[symbol] += end - pos
        pos = end
    return output, sizes, pos


def filter_messages(stream, symbols, chunk_size=16 * 1024 * 1024):
    """Return one contiguous record buffer per symbol, in stream order."""
    symbols = tuple(symbols)
    if len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be unique")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if any(len(symbol.encode("ascii")) > 8 for symbol in symbols):
        raise ValueError("symbols must fit in eight bytes")
    names = np.array([list(symbol.ljust(8).encode("ascii")) for symbol in symbols],
                     dtype=np.uint8).reshape((len(symbols), 8))
    locates = np.full(65536, -1, dtype=np.int32)
    pieces = [[] for _ in symbols]
    tail = b""
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        data = np.frombuffer(tail + chunk, dtype=np.uint8)
        output, sizes, used = _scan(data, names, locates)
        for symbol, size in enumerate(sizes):
            if size:
                pieces[symbol].append(output[symbol, :size].tobytes())
        tail = data[used:].tobytes()
    if tail:
        raise ValueError("incomplete ITCH record")
    for symbol, name in enumerate(symbols):
        if not np.any(locates == symbol):
            raise KeyError(name)
    return {name: np.frombuffer(b"".join(pieces[i]), dtype=np.uint8)
            for i, name in enumerate(symbols)}


@njit
def _best(depth, buy):
    best = np.int32(0)
    for price, shares in depth.items():
        if shares > 0 and (best == 0 or (buy and price > best) or (not buy and price < best)):
            best = price
    return best


@njit
def _change_depth(depth, price, change):
    remaining = depth.get(price, 0) + change
    if remaining <= 0:
        if price in depth:
            del depth[price]
    else:
        depth[price] = remaining


@njit
def _counts(data):
    execution_count = 0
    cross_count = 0
    pos = 0
    while pos < len(data):
        length = _integer(data, pos, 2)
        kind = data[pos + 2]
        execution_count += kind == 69 or kind == 67 or kind == 80
        cross_count += kind == 81
        pos += length + 2
    return execution_count, cross_count


@njit
def _replay(data, executions, crosses):
    # Message types are compared by code: 65 A, 66 B, 67 C, 68 D, 69 E, 70 F, 80 P, 81 Q, 85 U, 88 X.
    orders = Dict.empty(key_type=types.uint64,
                        value_type=_ORDER_VALUE)
    bids = Dict.empty(key_type=types.int32, value_type=types.int64)
    asks = Dict.empty(key_type=types.int32, value_type=types.int64)
    matches = Dict.empty(key_type=types.uint64, value_type=types.int64)
    keep = np.ones(len(executions), dtype=np.bool_)
    best_bid = np.int32(0)
    best_ask = np.int32(0)
    execution_count = 0
    cross_count = 0
    pos = 0
    while pos < len(data):
        length = _integer(data, pos, 2)
        start = pos + 2  # skip the length field
        kind = data[start]
        ts = _integer(data, start + 5, 6)
        if kind == 65 or kind == 70:
            ref = _integer(data, start + 11, 8)
            side = np.int8(1 if data[start + 19] == 66 else -1)
            shares = _integer(data, start + 20, 4)
            price = np.int32(_integer(data, start + 32, 4))
            orders[np.uint64(ref)] = (side, price, np.int64(shares))
            if side == 1:
                _change_depth(bids, price, shares)
                if price > best_bid:
                    best_bid = price
            else:
                _change_depth(asks, price, shares)
                if best_ask == 0 or price < best_ask:
                    best_ask = price
        elif kind == 69 or kind == 67:
            ref = np.uint64(_integer(data, start + 11, 8))
            if ref not in orders:
                raise ValueError("execution on unknown order reference")
            side, resting_price, remaining = orders[ref]
            shares = _integer(data, start + 19, 4)
            match = np.uint64(_integer(data, start + 23, 8))
            price = (np.int32(_integer(data, start + 32, 4))
                     if kind == 67 else resting_price)
            printable = kind == 69 or data[start + 31] == 89
            if printable:
                executions[execution_count]["ts"] = ts
                executions[execution_count]["side"] = -side
                executions[execution_count]["kind"] = kind
                executions[execution_count]["price"] = price
                executions[execution_count]["shares"] = shares
                executions[execution_count]["ref"] = ref
                executions[execution_count]["match"] = match
                executions[execution_count]["bid"] = best_bid
                executions[execution_count]["ask"] = best_ask
                matches[match] = execution_count
                execution_count += 1
            depth = bids if side == 1 else asks
            _change_depth(depth, resting_price, -shares)
            if remaining <= shares:
                del orders[ref]
            else:
                orders[ref] = (side, resting_price, remaining - shares)
            if side == 1 and resting_price == best_bid and resting_price not in bids:
                best_bid = _best(bids, True)
            if side == -1 and resting_price == best_ask and resting_price not in asks:
                best_ask = _best(asks, False)
        elif kind == 88 or kind == 68:
            ref = np.uint64(_integer(data, start + 11, 8))
            if ref in orders:
                side, price, remaining = orders[ref]
                shares = min(remaining, _integer(data, start + 19, 4)) if kind == 88 else remaining
                depth = bids if side == 1 else asks
                _change_depth(depth, price, -shares)
                if shares == remaining:
                    del orders[ref]
                else:
                    orders[ref] = (side, price, remaining - shares)
                if side == 1 and price == best_bid and price not in bids:
                    best_bid = _best(bids, True)
                if side == -1 and price == best_ask and price not in asks:
                    best_ask = _best(asks, False)
        elif kind == 85:
            old = np.uint64(_integer(data, start + 11, 8))
            new = np.uint64(_integer(data, start + 19, 8))
            if old in orders:
                side, old_price, remaining = orders[old]
                depth = bids if side == 1 else asks
                _change_depth(depth, old_price, -remaining)
                del orders[old]
                shares = _integer(data, start + 27, 4)
                price = np.int32(_integer(data, start + 31, 4))
                orders[new] = (side, price, np.int64(shares))
                _change_depth(depth, price, shares)
                # Scan all the levels only when the best one has just disappeared.
                if side == 1:
                    best_bid = max(best_bid, price)
                    if best_bid not in bids:
                        best_bid = _best(bids, True)
                else:
                    best_ask = price if best_ask == 0 else min(best_ask, price)
                    if best_ask not in asks:
                        best_ask = _best(asks, False)
        elif kind == 80:
            ref = np.uint64(_integer(data, start + 11, 8))
            shares = _integer(data, start + 20, 4)
            price = _integer(data, start + 32, 4)
            match = np.uint64(_integer(data, start + 36, 8))
            executions[execution_count]["ts"] = ts
            executions[execution_count]["side"] = 0
            executions[execution_count]["kind"] = kind
            executions[execution_count]["price"] = price
            executions[execution_count]["shares"] = shares
            executions[execution_count]["ref"] = ref
            executions[execution_count]["match"] = match
            executions[execution_count]["bid"] = best_bid
            executions[execution_count]["ask"] = best_ask
            matches[match] = execution_count
            execution_count += 1
        elif kind == 81:
            crosses[cross_count]["ts"] = ts
            crosses[cross_count]["type"] = data[start + 39]
            crosses[cross_count]["price"] = _integer(data, start + 27, 4)
            crosses[cross_count]["shares"] = _integer(data, start + 11, 8)
            cross_count += 1
        elif kind == 66:
            match = np.uint64(_integer(data, start + 11, 8))
            if match in matches:
                keep[matches[match]] = False
                del matches[match]
        pos += length + 2
    return execution_count, cross_count, keep


def replay(buffer):
    """Replay one filtered symbol and return executions and cross trades."""
    data = np.asarray(buffer, dtype=np.uint8)
    execution_count, cross_count = _counts(data)
    executions = np.empty(execution_count, dtype=EXECUTION_DTYPE)
    crosses = np.empty(cross_count, dtype=CROSS_DTYPE)
    used, cross_used, keep = _replay(data, executions, crosses)
    return executions[:used][keep[:used]], crosses[:cross_used]


@njit
def _message_count(data):
    count = 0
    pos = 0
    while pos < len(data):
        pos += _integer(data, pos, 2) + 2
        count += 1
    return count
