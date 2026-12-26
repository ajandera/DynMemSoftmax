"""Recompute published tables or train all experiments in a new directory."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TABLES = [
    ("01-primary", "summarize_primary.py"), ("02-memory", "summarize_memory.py"),
    ("03-04-factorial", "summarize_factorial.py"), ("05-matched-synthetic", "summarize_matched.py"),
    ("06-matched-measured", "summarize_matched.py", "--measured"),
    ("07-08-detection", "summarize_detection.py"), ("09-10-threshold", "summarize_threshold.py"),
    ("all-methods", "summarize.py"),
]


def run(directory, script, *args, **kwargs):
    return subprocess.run([sys.executable, str(ROOT/script), *map(str,args)],
                          cwd=directory, check=True, **kwargs)


def check_files(directory, manifest):
    for line in manifest.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        if hashlib.sha256((directory/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {filename}")


def tables(data, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, script, *args in TABLES:
        result = run(data, script, *args, capture_output=True, text=True)
        (output/f"{name}.tex").write_text(result.stdout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("tables")
    a.add_argument("--data", type=Path, default=ROOT/"reference")
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("train")
    a.add_argument("--work", type=Path, required=True, help="New directory for inputs and run outputs")
    args = p.parse_args()
    if args.action == "tables":
        if args.data.resolve() == (ROOT/"reference").resolve():
            check_files(args.data, ROOT/"reference-sha256.txt")
        tables(args.data.resolve(), args.out.resolve())
    else:
        work = args.work.resolve()
        work.mkdir(parents=True, exist_ok=False)
        run(work, "fetch.py")
        check_files(work, ROOT/"data-sha256.txt")
        for script, cells, options in [
            ("experiment.py",16,()), ("memory_ablation.py",16,()), ("synthetic_factorial.py",8,()),
            ("matched_softmax.py",8,()), ("matched_softmax.py",8,("--measured",)),
            ("matched_softmax.py",8,("--detection",)), ("matched_softmax.py",8,("--measured","--detection")),
            ("validation_threshold.py",16,()),
        ]:
            for cell in range(cells):
                run(work, script, cell, *options)
        tables(work, work/"tables")
