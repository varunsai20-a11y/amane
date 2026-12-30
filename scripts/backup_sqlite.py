"""Create a private, consistent SQLite snapshot without replacing any file."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time


def backup(source: Path, destination: Path) -> str:
    source = source.resolve(strict=True)
    destination.mkdir(mode=0o700)
    snapshot = destination / "amane.db"
    snapshot.touch(mode=0o600, exist_ok=False)
    deadline = time.monotonic() + 60

    def check_deadline(status, remaining, total):
        if time.monotonic() >= deadline:
            raise TimeoutError("SQLite backup could not complete within 60 seconds.")

    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=3)) as current:
            current.execute("PRAGMA query_only=ON")
            with closing(sqlite3.connect(snapshot, timeout=3)) as copy:
                current.backup(copy, pages=128, progress=check_deadline, sleep=.1)
                copy.execute("PRAGMA journal_mode=DELETE")
                if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise RuntimeError("SQLite snapshot did not pass its integrity check.")
        with snapshot.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = destination / "manifest.json"
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump({"file": snapshot.name, "bytes": snapshot.stat().st_size, "sha256": digest,
                       "sqlite_version": sqlite3.sqlite_version}, stream, indent=2)
            stream.write("\n")
    except BaseException:
        # Only remove files in the new, exclusively created snapshot directory.
        for name in ("manifest.json", "amane.db-shm", "amane.db-wal", "amane.db-journal", "amane.db"):
            (destination / name).unlink(missing_ok=True)
        destination.rmdir()
        raise
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("new_destination_directory", type=Path)
    args = parser.parse_args()
    print("Snapshot verified, SHA-256", backup(args.source, args.new_destination_directory))
