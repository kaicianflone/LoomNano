"""Prepare eight distinct books with no exact 80-character overlap with held-out stories."""

import hashlib
import re
import unicodedata

import numpy as np
import torch
from text.train_text import CHARS

BOOKS = {
    244: "A Study in Scarlet",
    2097: "The Sign of the Four",
    2852: "The Hound of the Baskervilles",
    3289: "The Valley of Fear",
    834: "The Memoirs of Sherlock Holmes",
    108: "The Return of Sherlock Holmes",
    2350: "His Last Bow",
    139: "The Lost World",
}


def supplemental(root, splits):
    notes = {}
    books = []
    for num, title in BOOKS.items():
        raw = (root / f"pg{num}.txt").read_bytes()
        data = raw.decode("utf-8-sig").replace("\r\n", "\n")
        start = re.search(r"^\*\*\* START OF .*?\*\*\* *$", data, re.M)
        end = re.search(r"^\*\*\* END OF .*?\*\*\* *$", data, re.M)
        if not start or not end or start.end() >= end.start():
            raise ValueError(f"Bad source {num}")
        story = data[start.end() : end.start()]
        story = story.translate(
            str.maketrans(
                {
                    "“": '"',
                    "”": '"',
                    "’": "'",
                    "‘": "'",
                    "—": "--",
                    "–": "-",
                    "…": "...",
                }
            )
        )
        story = unicodedata.normalize("NFKD", story).encode("ascii", "ignore").decode()
        story = "\n\n".join(
            " ".join(p.split())
            for p in re.split(r"\n\s*\n", story.strip())
            if p.strip()
        )
        if "gutenberg" in story.lower() or len(story) < 150000:
            raise ValueError(f"Check book {num}")
        books.append(story)
        notes[str(num)] = dict(
            title=title,
            characters=len(story),
            url=f"https://www.gutenberg.org/cache/epub/{num}/pg{num}.txt",
            raw_sha256=hashlib.sha256(raw).hexdigest(),
            normalized_sha256=hashlib.sha256(story.encode()).hexdigest(),
        )
    full = "\n\n".join(books)
    held = set()
    for seq in splits[1:]:
        s = "".join(CHARS[i] for i in seq.tolist()).lower()
        held.update(s[i : i + 80] for i in range(len(s) - 79))
    for source in [full, "".join(CHARS[i] for i in splits[0].tolist())]:
        lower = source.lower()
        if any(lower[i : i + 80] in held for i in range(len(lower) - 79)):
            raise ValueError("80-character match with validation or test")
    table = np.full(128, -1, dtype=np.int64)
    for i, c in enumerate(CHARS[:96]):
        table[ord(c)] = i
    mapped = table[np.frombuffer(full.encode("ascii"), dtype=np.uint8)]
    assert mapped.min() >= 0
    return torch.from_numpy(mapped), dict(
        books=notes, characters=len(mapped), heldout_matches_80=0
    )
