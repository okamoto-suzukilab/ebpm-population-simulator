"""Measure baseline noise from two independent three-trial legacy reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.chatbot.cross_screen.scorers import (
    category_rates, majority_by_case, noninferiority_margins,
)


def compare(first: dict, second: dict) -> dict:
    first_rows, second_rows = first["rows"], second["rows"]
    if first["configuration"]["model"] != second["configuration"]["model"]:
        raise ValueError("baseline models differ")
    if first["configuration"]["trials"] != 3 or second["configuration"]["trials"] != 3:
        raise ValueError("both baseline reports require three trials")
    first_votes, second_votes = majority_by_case(first_rows), majority_by_case(second_rows)
    return {
        "model": first["configuration"]["model"],
        "first_category_rates": category_rates(first_rows),
        "second_category_rates": category_rates(second_rows),
        "noninferiority_margins": noninferiority_margins(first_rows, second_rows),
        "first_overall_rate": sum(first_votes.values()) / len(first_votes),
        "second_overall_rate": sum(second_votes.values()) / len(second_votes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first = json.loads(args.first.read_text(encoding="utf-8"))
    second = json.loads(args.second.read_text(encoding="utf-8"))
    result = compare(first, second)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
