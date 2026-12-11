"""Strict submission & rule-compliance auditor for nyu-dl-f26-project-2."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def audit_submission(sub_csv: str, sample_csv: str = "data/sample_submission.csv") -> dict:
    with open(sample_csv, newline="", encoding="utf-8") as f:
        sample_rows = list(csv.DictReader(f))
    with open(sub_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        sub_rows = list(reader)

    assert fieldnames == ["id", "answer"], f"Bad header: {fieldnames}"
    assert len(sub_rows) == len(sample_rows), f"Row count mismatch: {len(sub_rows)} != {len(sample_rows)}"

    sample_ids = [r["id"] for r in sample_rows]
    sub_ids = [r["id"] for r in sub_rows]
    assert sub_ids == sample_ids, "ID ordering or values do not match sample_submission.csv"

    vals = []
    missing_sentinel = 0
    negatives = 0
    for r in sub_rows:
        s = r["answer"].strip()
        assert s != "", f"Empty answer for {r['id']}"
        v = int(s)  # raises ValueError if float/NaN/non-integer
        vals.append(v)
        if v == -999999:
            missing_sentinel += 1
        elif v < 0:
            negatives += 1

    return {
        "submission_csv": sub_csv,
        "rows": len(sub_rows),
        "header_ok": True,
        "ids_exact_match": True,
        "all_integers": True,
        "missing_sentinel_count": missing_sentinel,
        "negative_count": negatives,
        "min_val": min(vals),
        "max_val": max(vals),
        "unique_answers": len(set(vals)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission_csv")
    ap.add_argument("--sample_csv", default="data/sample_submission.csv")
    args = ap.parse_args()
    res = audit_submission(args.submission_csv, args.sample_csv)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
