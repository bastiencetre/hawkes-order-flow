"""Synthetic byte-level checks for the ITCH reader."""

import gzip
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from hawkes.itch import EXECUTION_DTYPE, filter_messages, replay


def number(value, size):
    return value.to_bytes(size, "big")


def record(kind, locate, payload=b"", ts=1):
    message = kind.encode() + number(locate, 2) + b"\0\0" + number(ts, 6) + payload
    return number(len(message), 2) + message


def stock(value):
    return value.encode().ljust(8, b" ")


def directory(symbol, locate):
    return record("R", locate, stock(symbol))


def add(ref, side, shares, price, locate=1, symbol="AAPL", kind="A"):
    payload = (number(ref, 8) + side.encode() + number(shares, 4) + stock(symbol)
               + number(price, 4))
    if kind == "F":
        payload += b"ABCD"
    return record(kind, locate, payload)


def executed(ref, shares, match, locate=1):
    return record("E", locate, number(ref, 8) + number(shares, 4) + number(match, 8))


def priced(ref, shares, match, printable, price, locate=1):
    payload = (number(ref, 8) + number(shares, 4) + number(match, 8)
               + printable.encode() + number(price, 4))
    return record("C", locate, payload)


def cancel(ref, shares, locate=1):
    return record("X", locate, number(ref, 8) + number(shares, 4))


def delete(ref, locate=1):
    return record("D", locate, number(ref, 8))


def replace(old, new, shares, price, locate=1):
    return record("U", locate, number(old, 8) + number(new, 8)
                  + number(shares, 4) + number(price, 4))


def hidden(ref, shares, price, match, locate=1, symbol="AAPL"):
    payload = (number(ref, 8) + b"B" + number(shares, 4) + stock(symbol)
               + number(price, 4) + number(match, 8))
    return record("P", locate, payload)


def cross(shares, price, match, locate=1, symbol="AAPL", kind="O"):
    payload = (number(shares, 8) + stock(symbol) + number(price, 4)
               + number(match, 8) + kind.encode())
    return record("Q", locate, payload)


def broken(match, locate=1):
    return record("B", locate, number(match, 8))


def read(*messages, symbols=("AAPL",), chunk_size=7):
    buffers = filter_messages(BytesIO(b"".join(messages)), symbols, chunk_size)
    return {name: replay(buffer) for name, buffer in buffers.items()}


def test_aggressor_sides_partial_execution_and_best_levels():
    events, crosses = read(
        directory("AAPL", 1), add(1, "B", 10, 100), add(2, "B", 10, 99),
        add(3, "S", 10, 102), add(4, "S", 10, 103),
        executed(3, 4, 10), executed(3, 6, 11), executed(1, 10, 12),
    )["AAPL"]
    assert events.dtype == EXECUTION_DTYPE
    assert events["side"].tolist() == [1, 1, -1]
    assert events["price"].tolist() == [102, 102, 100]
    assert events["shares"].tolist() == [4, 6, 10]
    assert list(zip(events["bid"], events["ask"])) == [(100, 102), (100, 102), (100, 103)]
    assert crosses.size == 0


def test_replace_inherits_side_and_changes_price():
    events, _ = read(directory("AAPL", 1), add(1, "S", 8, 105, kind="F"),
                     replace(1, 2, 5, 101), executed(2, 5, 7))["AAPL"]
    assert (events[0]["side"], events[0]["price"], events[0]["ask"]) == (1, 101, 101)


def test_cancel_delete_and_nonprintable_execution_update_book():
    events, _ = read(directory("AAPL", 1), add(1, "B", 6, 100),
                     add(2, "B", 5, 99), cancel(1, 5),
                     priced(1, 1, 8, "N", 110), executed(2, 1, 9),
                     delete(2), add(3, "S", 2, 105),
                     priced(3, 1, 10, "Y", 104))["AAPL"]
    assert events["match"].tolist() == [9, 10]
    assert events["bid"].tolist() == [99, 0]
    assert events["price"].tolist() == [99, 104]
    assert events["side"].tolist() == [-1, 1]


def test_hidden_cross_and_broken_trade():
    events, crosses = read(directory("AAPL", 1), add(1, "B", 2, 100),
                           hidden(99, 3, 110, 5), cross(1000, 101, 6),
                           executed(1, 1, 7), broken(7))["AAPL"]
    assert events["kind"].tolist() == [ord("P")]
    assert events["side"].tolist() == [0]
    assert events["ref"].tolist() == [99]
    assert events["bid"].tolist() == [100]
    assert (crosses[0]["type"], crosses[0]["price"], crosses[0]["shares"]) == (
        ord("O"), 101, 1000)


def test_interleaved_symbols_and_straddled_records():
    result = read(directory("AAPL", 1), directory("MSFT", 2),
                  add(1, "B", 2, 100), add(2, "S", 3, 200, 2, "MSFT"),
                  executed(2, 1, 8, 2), executed(1, 1, 9),
                  symbols=("AAPL", "MSFT"), chunk_size=3)
    assert result["AAPL"][0]["match"].tolist() == [9]
    assert result["MSFT"][0]["match"].tolist() == [8]


def test_missing_symbol_raises_with_name():
    with pytest.raises(KeyError, match="MSFT"):
        read(directory("AAPL", 1), symbols=("MSFT",))


def test_unknown_execution_reference_raises():
    with pytest.raises(ValueError, match="unknown order"):
        read(directory("AAPL", 1), executed(42, 1, 1))


def test_incomplete_record_raises():
    with pytest.raises(ValueError, match="incomplete ITCH"):
        filter_messages(BytesIO(directory("AAPL", 1)[:-1]), ("AAPL",), 3)


def run_script(path, out):
    script = Path(__file__).resolve().parents[1] / "scripts" / "extract_itch.py"
    return subprocess.run([sys.executable, str(script), str(path), "--symbols", "AAPL",
                           "--out", str(out)], capture_output=True, text=True)


def test_script_end_to_end_and_truncated_gzip(tmp_path):
    source = tmp_path / "sample.gz"
    source.write_bytes(gzip.compress(directory("AAPL", 1) + add(1, "S", 3, 101)
                                     + executed(1, 2, 17) + cross(50, 102, 18)))
    out = tmp_path / "out"
    result = run_script(source, out)
    assert result.returncode == 0, result.stderr
    assert "messages=4 executions=1 E=1 C=0 P=0" in result.stdout
    with np.load(out / "sample_AAPL.npz") as data:
        assert data["executions"]["match"].tolist() == [17]
        assert data["crosses"]["shares"].tolist() == [50]
    truncated = tmp_path / "truncated.gz"
    truncated.write_bytes(source.read_bytes()[:-5])
    failure = run_script(truncated, tmp_path / "other")
    assert failure.returncode != 0
    assert not (tmp_path / "other" / "truncated_AAPL.npz").exists()
    corrupt = tmp_path / "corrupt.gz"
    damaged = bytearray(source.read_bytes())
    damaged[-8] ^= 1  # The gzip trailer holds the CRC before the uncompressed size.
    corrupt.write_bytes(damaged)
    failure = run_script(corrupt, tmp_path / "other")
    assert failure.returncode != 0
    assert not (tmp_path / "other" / "corrupt_AAPL.npz").exists()
