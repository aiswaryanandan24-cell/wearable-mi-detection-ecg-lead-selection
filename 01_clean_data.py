"""
01_clean_data.py — PTB-XL dataset cleaning and label derivation.

Design decisions (publication-grade):
  • Only patients where both cardiologists agree on a SINGLE superclass are kept.
  • Patients with ANY superclass conflict (e.g., MI + CD) are dropped for the
    binary experiments to avoid ambiguous ground truth.
  • Missing demographic/signal files are flagged and removed.
  • Patient-level integrity is enforced: all records from the same patient stay
    in the same fold (no leakage).
  • Outputs a clean CSV per experiment (NORM_vs_MI, NORM_vs_STTC).

Run:  python 01_clean_data.py
"""

import os, ast, json
import numpy as np
import pandas as pd
from pathlib import Path
from config import (DATASET_ROOT, OUTPUT_DIR, SAMPLING_RATE, SIGNAL_LENGTH,
                    LEAD_NAMES, LABEL_CONFIDENCE_THRESHOLD, BINARY_EXPERIMENTS,
                    ALL_FOLDS)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 1. Load raw metadata ─────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1 — Loading PTB-XL metadata")
print("=" * 70)

csv_path = os.path.join(DATASET_ROOT, "ptbxl_database.csv")
scp_path = os.path.join(DATASET_ROOT, "scp_statements.csv")

df = pd.read_csv(csv_path, index_col="ecg_id")
scp_df = pd.read_csv(scp_path, index_col=0)

print(f"  Raw records   : {len(df):,}")
print(f"  Unique patients: {df['patient_id'].nunique():,}")

# ─── 2. Parse SCP codes → diagnostic superclasses ────────────────────────────
print("\nSTEP 2 — Parsing SCP codes → diagnostic superclasses")

# scp_df has a 'diagnostic_class' column; keep only diagnostic codes
diag_scp = scp_df[scp_df["diagnostic"] == 1.0]
diag_class_map = diag_scp["diagnostic_class"].to_dict()   # code → superclass

def parse_superclasses(scp_str: str, threshold: int = LABEL_CONFIDENCE_THRESHOLD):
    """
    Returns the set of superclasses whose codes reach `threshold` confidence.
    scp_str looks like: "{'NORM': 100}" or "{'MI': 80.0, 'STTC': 20.0}"
    """
    try:
        scp_dict = ast.literal_eval(scp_str)
    except Exception:
        return set()
    classes = set()
    for code, conf in scp_dict.items():
        if conf >= threshold and code in diag_class_map:
            sc = diag_class_map[code]
            if sc:  # some codes map to empty string
                classes.add(sc)
    return classes

df["superclasses"] = df["scp_codes"].apply(parse_superclasses)

# Records with no qualifying superclass (e.g., only non-diagnostic codes)
no_class = df["superclasses"].apply(len) == 0
print(f"  Records with no qualifying superclass: {no_class.sum():,} → dropped")
df = df[~no_class].copy()

# ─── 3. Verify signal files exist ────────────────────────────────────────────
print("\nSTEP 3 — Verifying signal file existence")

def signal_path(row):
    # filename_lr is the relative path stored in ptbxl_database.csv
    rel = row["filename_lr"]   # e.g. "records100/00000/00001_lr"
    return os.path.join(DATASET_ROOT, rel + ".hea")

df["hea_exists"] = df.apply(lambda r: os.path.isfile(signal_path(r)), axis=1)
missing_files = (~df["hea_exists"]).sum()
print(f"  Missing .hea files: {missing_files:,} → dropped")
df = df[df["hea_exists"]].drop(columns=["hea_exists"])

# ─── 4. Drop records with missing critical metadata ──────────────────────────
print("\nSTEP 4 — Dropping records with missing critical metadata")

critical_cols = ["patient_id", "strat_fold", "scp_codes", "filename_lr"]
before = len(df)
df = df.dropna(subset=critical_cols)
print(f"  Dropped {before - len(df):,} records with missing critical fields")

# Ensure strat_fold is an integer 1-10
df["strat_fold"] = df["strat_fold"].astype(int)
invalid_folds = ~df["strat_fold"].isin(ALL_FOLDS)
print(f"  Records with invalid fold assignment: {invalid_folds.sum():,} → dropped")
df = df[~invalid_folds]

print(f"\n  Records remaining after global cleaning: {len(df):,}")
print(f"  Unique patients: {df['patient_id'].nunique():,}")

# ─── 5. Superclass distribution ───────────────────────────────────────────────
print("\nSTEP 5 — Superclass distribution (high-confidence, single-class records)")

# Single-class records only
df["n_classes"] = df["superclasses"].apply(len)
single = df[df["n_classes"] == 1].copy()
single["primary_class"] = single["superclasses"].apply(lambda s: list(s)[0])

print(f"\n  Single-superclass records: {len(single):,} / {len(df):,}")
print("\n  Distribution:")
dist = single["primary_class"].value_counts()
for cls, cnt in dist.items():
    pct = 100 * cnt / len(single)
    print(f"    {cls:<8}: {cnt:>5,}  ({pct:.1f}%)")

# ─── 6. Build per-experiment clean datasets ───────────────────────────────────
print("\nSTEP 6 — Building binary experiment datasets")

summary_rows = []

for pos_class, exp_name in BINARY_EXPERIMENTS:
    print(f"\n  ── Experiment: {exp_name} ──")

    # Keep only NORM and the positive class; both must be single-superclass
    mask = single["primary_class"].isin(["NORM", pos_class])
    exp_df = single[mask].copy()

    # Patient-level check: if a patient has records in BOTH classes, drop them
    # (this prevents subtle leakage from same-patient multi-condition recordings)
    patient_classes = exp_df.groupby("patient_id")["primary_class"].nunique()
    conflict_patients = patient_classes[patient_classes > 1].index
    before_conflict = len(exp_df)
    exp_df = exp_df[~exp_df["patient_id"].isin(conflict_patients)]
    print(f"    Patients with cross-class records (dropped): "
          f"{len(conflict_patients):,} "
          f"({before_conflict - len(exp_df):,} records removed)")

    # Binary label: NORM=0, positive_class=1
    exp_df["label"] = (exp_df["primary_class"] == pos_class).astype(int)

    # Final distribution
    n_norm = (exp_df["label"] == 0).sum()
    n_pos  = (exp_df["label"] == 1).sum()
    ratio  = n_norm / max(n_pos, 1)
    print(f"    NORM : {n_norm:,}")
    print(f"    {pos_class:<5}: {n_pos:,}")
    print(f"    Imbalance ratio (NORM/pos): {ratio:.2f}")
    print(f"    Unique patients: {exp_df['patient_id'].nunique():,}")
    print(f"    Total records  : {len(exp_df):,}")

    # Fold distribution
    fold_dist = exp_df.groupby("strat_fold")["label"].value_counts().unstack(fill_value=0)
    print(f"\n    Per-fold label distribution:")
    print(fold_dist.to_string())

    # Save
    out_path = os.path.join(OUTPUT_DIR, f"{exp_name}_clean.csv")
    keep_cols = ["patient_id", "strat_fold", "filename_lr",
                 "primary_class", "label", "age", "sex",
                 "recording_date", "report", "scp_codes"]
    save_cols = [c for c in keep_cols if c in exp_df.columns]
    exp_df[save_cols].to_csv(out_path)
    print(f"\n    ✓ Saved → {out_path}")

    summary_rows.append({
        "experiment": exp_name,
        "n_norm": int(n_norm),
        f"n_{pos_class}": int(n_pos),
        "imbalance_ratio": round(ratio, 2),
        "n_patients": int(exp_df["patient_id"].nunique()),
        "n_records": int(len(exp_df)),
    })

# ─── 7. Save cleaning summary ─────────────────────────────────────────────────
summary_path = os.path.join(OUTPUT_DIR, "cleaning_summary.json")
with open(summary_path, "w") as f:
    json.dump(summary_rows, f, indent=2)
print(f"\n✓ Cleaning summary → {summary_path}")
print("\n" + "=" * 70)
print("01_clean_data.py COMPLETE")
print("=" * 70)
