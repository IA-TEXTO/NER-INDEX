#!/usr/bin/env python3
"""Create the dated directories used to archive experiments and reports."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path


def create_run_directories(root: Path, run_date: str | None = None) -> dict[str, Path]:
    stamp = run_date or date.today().isoformat()
    try:
        date.fromisoformat(stamp)
    except ValueError as exc:
        raise ValueError("A data deve estar no formato AAAA-MM-DD") from exc

    experiment_dir = root / "experiments" / "runs" / stamp
    report_dir = root / "reports" / stamp
    experiment_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    return {"experiment_dir": experiment_dir, "report_dir": report_dir}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", dest="run_date", help="Data no formato AAAA-MM-DD")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    directories = create_run_directories(args.root, args.run_date)
    for name, path in directories.items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
