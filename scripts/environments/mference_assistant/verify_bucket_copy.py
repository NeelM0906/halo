#!/usr/bin/env python
"""Checks a directory's copy in a storage bucket: the ``hf buckets ls -R --json`` listing of ``prefix`` must hold every
file of the local directory at its size and nothing else, such as a ``.tmp`` copy a bucket mount left behind. Exits
non-zero naming each difference.

    python scripts/environments/mference_assistant/verify_bucket_copy.py LOCAL_DIR LISTING_JSON PREFIX
"""

import argparse
import json
import pathlib


def bucket_copy_differences(local: pathlib.Path, listing: list[dict], prefix: str) -> list[str]:
    """Each file missing from, resized in or extra to the bucket listing under ``prefix``; empty when they match."""
    want = {str(path.relative_to(local)): path.stat().st_size for path in local.rglob("*") if path.is_file()}
    root = prefix.rstrip("/") + "/"
    have = {entry["path"].removeprefix(root): entry["size"] for entry in listing if entry["type"] == "file"}
    differences = [f"missing {name}" for name in sorted(want.keys() - have.keys())]
    differences += [f"extra {name}" for name in sorted(have.keys() - want.keys())]
    differences += [
        f"size of {name}: {have[name]} in the bucket, {want[name]} on disk"
        for name in sorted(want.keys() & have.keys())
        if have[name] != want[name]
    ]
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("local", type=pathlib.Path, help="The directory that was copied.")
    parser.add_argument("listing", type=pathlib.Path, help="The bucket listing, as hf buckets ls -R --json prints it.")
    parser.add_argument("prefix", help="The directory's path in the bucket.")
    args = parser.parse_args()
    differences = bucket_copy_differences(args.local, json.loads(args.listing.read_text()), args.prefix)
    if differences:
        raise SystemExit(f"{args.local} differs from its bucket copy at {args.prefix}:\n" + "\n".join(differences))
    print(f"{args.local} matches its bucket copy at {args.prefix}")


if __name__ == "__main__":
    main()
