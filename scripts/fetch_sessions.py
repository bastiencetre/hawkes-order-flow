"""Download Nasdaq sample files one at a time, extract a few symbols, record the checksums.

    python scripts/fetch_sessions.py development     # one session, 3.7 GB
    python scripts/fetch_sessions.py study           # eight sessions, 88 GB, one file at a time

Raw files go to $HAWKES_DATA/raw and are deleted after extraction unless --keep is given. Market
data are never committed: only the file names, sizes and checksums are, in results/data_files.json.
"""

import argparse
import hashlib
import json
import subprocess
import sys

from common import DATA, ROOT, SESSIONS, SYMBOLS

URL = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/"
REGISTER = ROOT / "results" / "data_files.json"


def fetch(name, keep):
    raw = DATA / "raw" / name
    raw.parent.mkdir(parents=True, exist_ok=True)
    extracts = DATA / "extracts"
    if all((extracts / f"{raw.stem}_{s}.npz").exists() for s in SYMBOLS):
        print(name, "already extracted")
        return
    # Two processes appending to one file would corrupt it: hence the lock file.
    partial = raw.with_suffix(".part")
    lock = raw.with_suffix(".lock")
    if not raw.exists():
        lock.touch(exist_ok=False)
        try:
            subprocess.run(["curl", "-fL", "-sS", "-C", "-", "--retry", "10",
                            "--retry-all-errors", "-o", str(partial), URL + name], check=True)
        finally:
            lock.unlink()
        partial.rename(raw)
    # The gzip reader checks the file to its end: a truncated download fails here.
    subprocess.run([sys.executable, str(ROOT / "scripts" / "extract_itch.py"), str(raw),
                    "--symbols", *SYMBOLS, "--out", str(extracts)], check=True)
    with raw.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    register = json.loads(REGISTER.read_text()) if REGISTER.exists() else {}
    register[name] = {"bytes": raw.stat().st_size, "sha256": digest}
    REGISTER.parent.mkdir(exist_ok=True)
    REGISTER.write_text(json.dumps(dict(sorted(register.items())), indent=2) + "\n")
    if not keep:
        raw.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=SESSIONS)
    parser.add_argument("--keep", action="store_true", help="keep the raw files")
    args = parser.parse_args()
    for name in SESSIONS[args.which].values():
        fetch(name, args.keep)


if __name__ == "__main__":
    main()
