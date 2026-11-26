"""Project timestamps from the checksum-pinned publisher CSV after checking every ID."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_csv", type=Path)
    parser.add_argument("archived_pairs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    expected = "5e29679063c6e416c2ae741d94a8f2b8e996f21e7cbf278488687fb6cb1df15a"
    if hashlib.sha256(args.source_csv.read_bytes()).hexdigest() != expected:
        raise ValueError("Source CSV differs from the registered JODIE input")
    times = []
    with args.source_csv.open(newline="") as f, gzip.open(args.archived_pairs, "rt") as existing:
        for row, pair in zip(csv.DictReader(f), existing, strict=True):
            if tuple(map(int, pair.split())) != (int(row["user_id"]), int(row["item_id"])):
                raise ValueError("Source endpoint does not match archived projection")
            times.append(row["timestamp"])
    if len(times) != 411749:
        raise ValueError("Unexpected MOOC size")
    args.out.write_bytes(gzip.compress(("\n".join(times)+"\n").encode(), mtime=0))
