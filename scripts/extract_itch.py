"""Extract executions and crosses from a gzip ITCH 5.0 file."""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hawkes.itch import _message_count, filter_messages, replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, metavar="FILE.gz")
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    with gzip.open(args.file, "rb") as stream:
        buffers = filter_messages(stream, args.symbols)
    args.out.mkdir(parents=True, exist_ok=True)
    for symbol, buffer in buffers.items():
        executions, crosses = replay(buffer)
        destination = args.out / f"{args.file.stem}_{symbol}.npz"
        np.savez(destination, executions=executions, crosses=crosses)
        counts = " ".join(f"{kind}={np.count_nonzero(executions['kind'] == ord(kind))}"
                          for kind in "ECP")
        print(f"{symbol}: messages={_message_count(buffer)} executions={len(executions)} {counts}")


if __name__ == "__main__":
    main()
