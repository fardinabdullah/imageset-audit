"""Command-line interface: audit a dataset folder with one command."""

import argparse
import importlib.util
from functools import partial
from pathlib import Path

from imageset_audit.audit import load_settings, run_audit
from imageset_audit.report import SEVERITY, STATUS_NAMES, write_report


def build_parser() -> argparse.ArgumentParser:
    """Describe the command and its options."""
    parser = argparse.ArgumentParser(
        prog="audit", description="Find quality problems in an image dataset, and write a report."
    )
    parser.add_argument("dataset", type=Path, help="a folder, or a CSV with a 'path' column")
    parser.add_argument("--out", type=Path, default=Path("report.html"), help="the HTML report")
    parser.add_argument("--title", help="name of the dataset in the report")
    parser.add_argument(
        "--group", action="append", help="ID column that must not be shared, such as patient_id"
    )
    parser.add_argument("--settings", type=Path, help="YAML file that changes default settings")
    parser.add_argument("--cache", type=Path, help="folder that keeps slow results for next time")
    parser.add_argument(
        "--fast", action="store_true", help="skip the neural network: no label check"
    )
    return parser


def main(arguments: list[str] | None = None) -> None:
    """Audit one dataset, write the report and print a summary."""
    parser = build_parser()
    args = parser.parse_args(arguments)
    try:
        settings = load_settings(extra=args.settings)
        if args.group:
            settings["leakage"]["group_columns"] = args.group
        if args.title:
            settings["report"]["title"] = args.title
        embeddings = not args.fast and importlib.util.find_spec("torch") is not None
        if not args.fast and not embeddings:
            print("PyTorch is not installed: the label check is skipped.")
        audit = run_audit(
            args.dataset, settings, args.cache, embeddings, log=partial(print, flush=True)
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    sections = write_report(audit, args.out, args.dataset.stem)
    print()
    for status in SEVERITY:
        for section in sections:
            if section.status == status:
                print(f"[{STATUS_NAMES[status]}] {section.title}: {section.answer}")
    print(f"\nReport: {args.out}")


if __name__ == "__main__":
    main()
