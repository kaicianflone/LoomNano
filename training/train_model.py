"""Train a released model from random initialization, then export it for Transformers."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(folder, *args):
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=folder, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["100K", "1M", "10M"])
    parser.add_argument("--books", type=Path, default=Path("books"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a fresh output folder")
    books = args.books.resolve()
    if args.size == "100K":
        out.mkdir(parents=True)
        # Both digit stages keep each seed's best validation checkpoint.
        run(out, ROOT / "train.py")
        run(out, ROOT / "refine.py")
        source = out / "refined"
    else:
        small = args.size == "1M"
        run(ROOT, "prepare_books.py", books, *(["--primary-only"] if small else []))
        source = out / "training"
        run(
            ROOT,
            "-m",
            "text.train_text" if small else "ten.train",
            books / "pg1661.txt",
            "--out",
            source,
            *([] if small else ["--extra", books]),
        )
    run(ROOT, "export_model.py", args.size, source, out / "model")


if __name__ == "__main__":
    main()
