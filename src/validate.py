"""Post-training validation: experiment results, leakage checks, checkpoints, comparison table."""

from __future__ import annotations

import json
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from . import config, data as d

ROOT = Path(r"C:/Users/HP/Desktop/projet2000")
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EXPECTED = [
    "image",
    "tabular",
    "text",
    "image+tabular",
    "image+text",
    "tabular+text",
    "image+tabular+text",
]
CHECKPOINTS = {
    "image": "image_branch.pt",
    "tabular": "tabular_encoder.pt",
    "text": "text_encoder.pt",
    "image+tabular": "fusion_image_tabular.pt",
    "image+text": "fusion_image_text.pt",
    "tabular+text": "fusion_tabular_text.pt",
    "image+tabular+text": "fusion_image_tabular_text.pt",
}
SINGLE = ["image", "tabular", "text"]
FUSION = [e for e in EXPECTED if "+" in e]


def comparison_rows(results: Dict[str, Any]) -> pd.DataFrame:
    exps = results["experiments"]
    rows = []
    for name in EXPECTED:
        entry = exps.get(name)
        if not entry:
            rows.append({"experiment": name, "accuracy": np.nan, "precision_macro": np.nan,
                         "recall_macro": np.nan, "macro_f1": np.nan, "weighted_f1": np.nan, "status": "MISSING"})
            continue
        rep = entry["classification_report"].get("macro avg", {})
        rows.append(
            {
                "experiment": name,
                "accuracy": round(float(entry["accuracy"]), 4),
                "precision_macro": round(float(rep.get("precision", np.nan)), 4),
                "recall_macro": round(float(rep.get("recall", np.nan)), 4),
                "macro_f1": round(float(rep.get("f1-score", entry.get("macro_f1", np.nan))), 4),
                "weighted_f1": round(float(entry["weighted_f1"]), 4),
                "status": "ok",
            }
        )
    return pd.DataFrame(rows)


def stage_durations(run_start: Optional[datetime]) -> Dict[str, float]:
    """Reconstruct wall-clock stage durations from saved checkpoint timestamps."""
    times = {name: (MODELS / fname).stat().st_mtime for name, fname in CHECKPOINTS.items() if (MODELS / fname).exists()}
    order = [e for e in EXPECTED if e in times]
    durations: Dict[str, float] = {}
    for i, name in enumerate(order):
        if i == 0:
            if run_start is not None:
                durations[name] = times[name] - run_start.timestamp()
        else:
            durations[name] = times[name] - times[order[i - 1]]
    return durations


def check_leakage(records: List[Dict[str, Any]], results: Dict[str, Any]) -> None:
    train_idx, val_idx, test_idx = d.patient_level_split(records)
    patients = lambda idx: {records[i]["patient_id"] for i in idx}
    tr, va, te = patients(train_idx), patients(val_idx), patients(test_idx)
    assert not (tr & va), "patient overlap train/val"
    assert not (tr & te), "patient overlap train/test"
    assert not (va & te), "patient overlap val/test"
    print(f"[leakage] OK - no patient shared between splits (patients: train={len(tr)} val={len(va)} test={len(te)})")

    sizes = results["split_sizes"]
    assert (sizes["train"], sizes["val"], sizes["test"]) == (len(train_idx), len(val_idx), len(test_idx)), (
        f"split size mismatch: metrics={sizes} recomputed={(len(train_idx), len(val_idx), len(test_idx))}"
    )
    print(f"[leakage] OK - split sizes in metrics.json match: {sizes}")

    fold_of = {}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for i in idx:
            fold_of[i] = name
    # every lesion of a patient is in the same fold, by construction of the split
    patient_folds: Dict[str, set] = {}
    for i, r in enumerate(records):
        patient_folds.setdefault(r["patient_id"], set()).add(fold_of[i])
    leaked = {p: f for p, f in patient_folds.items() if len(f) > 1}
    assert not leaked, f"patients with lesions in several folds: {leaked}"
    print("[leakage] OK - every lesion of a patient lands in exactly one split")

    for cls in config.CLASS_NAMES:
        pattern = re.compile(rf"\b{re.escape(cls)}\b", re.IGNORECASE)
        hits = [t for t in (d.text_for_record(r) for r in records) if pattern.search(t)]
        assert not hits, f"diagnostic label {cls} leaked into text: {hits[:1]}"
    print("[leakage] OK - structured text never contains the diagnostic label")


def check_checkpoints() -> None:
    for name, fname in CHECKPOINTS.items():
        path = MODELS / fname
        assert path.exists(), f"missing checkpoint {path}"
        state = torch.load(path, map_location="cpu")
        assert isinstance(state, dict) and state, f"empty/invalid state dict: {path}"
    for fname in ["tabular_rf.pkl", "text_vectorizer.pkl", "text_lr.pkl"]:
        path = MODELS / fname
        assert path.exists(), f"missing {path}"
        with open(path, "rb") as f:
            pickle.load(f)
    print(f"[checkpoints] OK - {len(CHECKPOINTS)} checkpoints + 3 sklearn artifacts present and loadable")


def main() -> None:
    run_start = datetime.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else None
    run_info = RESULTS / "run_info.json"
    if run_start is None and run_info.exists():
        meta = json.loads(run_info.read_text())
        if meta.get("run_start"):
            run_start = datetime.fromisoformat(meta["run_start"])
    results_path = RESULTS / "metrics.json"
    assert results_path.exists(), "results/metrics.json missing - training did not finish"
    results = json.loads(results_path.read_text())
    exps = results.get("experiments", {})
    print("[results] experiments found:", sorted(exps))
    missing = [e for e in EXPECTED if e not in exps]
    if missing:
        raise SystemExit(f"[results] MISSING EXPERIMENTS: {missing}")
    for e in EXPECTED:
        assert exps[e].get("classification_report"), f"experiment {e} has no classification report"

    df = comparison_rows(results)
    durations = stage_durations(run_start)
    df["train_seconds"] = [round(float(durations[e]), 1) if e in durations else None for e in df["experiment"]]
    test_path = RESULTS / "test_metrics.json"
    if test_path.exists():
        test_exps = json.loads(test_path.read_text())["experiments"]
        df["test_accuracy"] = [round(float(test_exps[e]["accuracy"]), 4) if e in test_exps else None for e in df["experiment"]]
        df["test_macro_f1"] = [round(float(test_exps[e]["macro_f1"]), 4) if e in test_exps else None for e in df["experiment"]]
    df = df.drop(columns=["status"])
    df.to_csv(RESULTS / "comparison.csv", index=False)

    print("\n=== COMPARISON (validation split, identical patient-level split) ===")
    print(df.to_string(index=False))

    records = d.build_records(d.load_metadata())
    check_leakage(records, results)
    check_checkpoints()

    best_acc = df.loc[df["accuracy"].idxmax()]
    best_f1 = df.loc[df["macro_f1"].idxmax()]
    best_single_acc = df[df["experiment"].isin(SINGLE)]["accuracy"].max()
    best_single_f1 = df[df["experiment"].isin(SINGLE)]["macro_f1"].max()
    best_fusion_acc = df[df["experiment"].isin(FUSION)]["accuracy"].max()
    best_fusion_f1 = df[df["experiment"].isin(FUSION)]["macro_f1"].max()

    print("\n=== HONEST INTERPRETATION ===")
    print(f"best accuracy: {best_acc['experiment']} = {best_acc['accuracy']} (best single = {best_single_acc}, best fusion = {best_fusion_acc})")
    print(f"best macro-F1: {best_f1['experiment']} = {best_f1['macro_f1']} (best single = {best_single_f1}, best fusion = {best_fusion_f1})")
    if best_fusion_f1 > best_single_f1 and best_fusion_acc > best_single_acc:
        print("fusion beats the best single modality on both accuracy and macro-F1")
    else:
        print("fusion does NOT beat the best single modality on both metrics")
    print("[done] validation complete")


if __name__ == "__main__":
    main()
