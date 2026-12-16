"""Verify the nine named source editions supplied in a local folder."""

import argparse
import hashlib
import json
from pathlib import Path

from ten.books import supplemental
from text.train_text import corpus


def prepare(folder, primary_only=False):
    expected = json.loads(Path(__file__).with_name("sources.json").read_text())
    editions = {"1661": expected}
    if not primary_only:
        editions.update(expected["extra"]["books"])
    for number, edition in editions.items():
        path = folder / f"pg{number}.txt"
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        if edition["url"] != url:
            raise ValueError("Unexpected edition URL")
        if hashlib.sha256(path.read_bytes()).hexdigest() != edition["raw_sha256"]:
            raise ValueError(f"Wrong edition at {path}")
    splits, info = corpus(folder / "pg1661.txt")
    if primary_only:
        expected.pop("extra")
    else:
        _, info["extra"] = supplemental(folder, splits)
    if info != expected:
        raise ValueError("Normalized corpus or partition mismatch")
    print(
        "Verified",
        len(editions),
        "raw sources. Primary train/validation/test lengths:",
        [len(x) for x in splits],
        "additional training characters:",
        info.get("extra", {}).get("characters", 0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Only check the ten-story training source",
    )
    args = parser.parse_args()
    prepare(args.folder, args.primary_only)
