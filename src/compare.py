"""Generate the final comparison table across all multimodal experiments.

This is a thin wrapper around :mod:`src.validate` so the CSV schema stays identical
(validation + test metrics + measured training time) no matter which command is used.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import validate

RESULTS_DIR = Path(r"C:/Users/HP/Desktop/projet2000/results")
RESULTS_PATH = RESULTS_DIR / "metrics.json"
TEST_PATH = RESULTS_DIR / "test_metrics.json"
RUN_INFO_PATH = RESULTS_DIR / "run_info.json"
OUTPUT_PATH = RESULTS_DIR / "comparison.csv"


def run_start_from_disk() -> datetime | None:
    if RUN_INFO_PATH.exists():
        info = json.loads(RUN_INFO_PATH.read_text())
        start = info.get("run_start")
        if start:
            return datetime.fromisoformat(start)
    return None


def build_comparison_table(
    results: dict,
    test_results: dict | None = None,
    run_start: datetime | None = None,
) -> pd.DataFrame:
    df = validate.comparison_rows(results).drop(columns=["status"])
    durations = validate.stage_durations(run_start)
    df["train_seconds"] = [round(float(durations[e]), 1) if e in durations else None for e in df["experiment"]]
    if test_results:
        exps = test_results.get("experiments", {})
        df["test_accuracy"] = [round(float(exps[e]["accuracy"]), 4) if e in exps else None for e in df["experiment"]]
        df["test_macro_f1"] = [round(float(exps[e]["macro_f1"]), 4) if e in exps else None for e in df["experiment"]]
    return df


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text())
    test_results = json.loads(TEST_PATH.read_text()) if TEST_PATH.exists() else None
    df = build_comparison_table(results, test_results, run_start_from_disk())
    df.to_csv(OUTPUT_PATH, index=False)
    print(df.to_string(index=False))
    print("splits:", results.get("split_sizes"))
    print("patient counts:", results.get("patient_level_split"))


if __name__ == "__main__":
    main()
