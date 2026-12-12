"""
03_classify_leads.py — Publication-grade classification and lead ablation.

Design decisions:
  • Leave-one-fold-out cross-validation using PTB-XL's 10 pre-defined patient
    folds → zero data leakage (same patient never straddles train/test).
  • StandardScaler fit ONLY on the training folds, applied to test fold → no
    leakage from test-set statistics.
  • Logistic regression with class_weight='balanced' → corrects NORM >> MI
    imbalance without synthetic oversampling (SMOTE would require intra-fold
    application which adds complexity with minimal gain for LR).
  • Evaluation: AUC-ROC, AUC-PR (more informative under imbalance), F1, MCC.
  • Statistical comparisons: paired Wilcoxon signed-rank test on fold-level AUC
    estimates comparing each subset to the 12-lead baseline.
  • 95% CI via bootstrap resampling over fold-level AUC estimates.
  • Lead subset configurations evaluated:
      – 12-lead baseline
      – Each single lead (12 experiments)
      – Greedy forward selection (up to 6 leads, adding one per step)
      – Named clinical subsets (Lead II, I+V5, I+II+V5, limb, precordial)
      – All 2-lead combinations (C(12,2) = 66)
      – All 3-lead combinations (C(12,3) = 220)

Run:  python 03_classify_leads.py
"""

import os, json, itertools, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, matthews_corrcoef,
                              precision_score, recall_score)
from config import (
    OUTPUT_DIR, LEAD_NAMES, BINARY_EXPERIMENTS,
    NAMED_SUBSETS, MAX_GREEDY_LEADS,
    ALL_FOLDS, RANDOM_STATE, CLASS_WEIGHT, MAX_ITER, C_LOGISTIC,
)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)

FEATURE_NAMES = [
    "rr_mean", "rr_std",
    "qrs_amplitude", "qrs_duration",
    "t_amplitude", "t_asymmetry",
    "st_elevation", "st_slope",
    "signal_rms", "signal_kurtosis",
]

# ─── Utilities ────────────────────────────────────────────────────────────────

def get_lead_cols(lead_indices: list[int]) -> list[str]:
    """Return feature column names for the given lead indices."""
    return [f"{LEAD_NAMES[i]}_{feat}"
            for i in lead_indices for feat in FEATURE_NAMES]


def evaluate_subset(feat_df: pd.DataFrame,
                    lead_indices: list[int]) -> dict:
    """
    Perform leave-one-fold-out CV for a given lead subset.
    Returns a dict with per-fold metrics and aggregated statistics.
    """
    cols = get_lead_cols(lead_indices)
    fold_aucs, fold_aps, fold_f1s, fold_mccs = [], [], [], []
    fold_precs, fold_recs = [], []

    for test_fold in ALL_FOLDS:
        train_mask = feat_df["strat_fold"] != test_fold
        test_mask  = feat_df["strat_fold"] == test_fold

        X_train = feat_df.loc[train_mask, cols].values
        y_train = feat_df.loc[train_mask, "label"].values
        X_test  = feat_df.loc[test_mask,  cols].values
        y_test  = feat_df.loc[test_mask,  "label"].values

        if len(np.unique(y_test)) < 2:
            continue   # skip fold if only one class in test set

        # Scale ONLY on training data
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        clf = LogisticRegression(
            C=C_LOGISTIC,
            class_weight=CLASS_WEIGHT,
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            solver="lbfgs",
        )
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)

        fold_aucs.append(roc_auc_score(y_test, y_prob))
        fold_aps.append(average_precision_score(y_test, y_prob))
        fold_f1s.append(f1_score(y_test, y_pred, zero_division=0))
        fold_mccs.append(matthews_corrcoef(y_test, y_pred))
        fold_precs.append(precision_score(y_test, y_pred, zero_division=0))
        fold_recs.append(recall_score(y_test, y_pred, zero_division=0))

    def agg(vals):
        if not vals:
            return {"mean": np.nan, "std": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan}
        arr = np.array(vals)
        # 95% CI via percentile bootstrap (resampling the fold estimates)
        boots = [np.mean(np.random.choice(arr, size=len(arr), replace=True))
                 for _ in range(5000)]
        return {
            "mean":    float(np.mean(arr)),
            "std":     float(np.std(arr)),
            "ci95_lo": float(np.percentile(boots, 2.5)),
            "ci95_hi": float(np.percentile(boots, 97.5)),
            "fold_values": [float(v) for v in arr],
        }

    return {
        "auc":       agg(fold_aucs),
        "auc_pr":    agg(fold_aps),
        "f1":        agg(fold_f1s),
        "mcc":       agg(fold_mccs),
        "precision": agg(fold_precs),
        "recall":    agg(fold_recs),
        "n_leads":   len(lead_indices),
        "lead_names": [LEAD_NAMES[i] for i in lead_indices],
    }


def wilcoxon_vs_baseline(baseline_folds: list[float],
                          subset_folds: list[float]) -> dict:
    """Paired Wilcoxon signed-rank test; returns p-value and effect direction."""
    if len(baseline_folds) < 4 or len(subset_folds) < 4:
        return {"p_value": np.nan, "better_than_baseline": None}
    try:
        stat, p = wilcoxon(subset_folds, baseline_folds, alternative="two-sided")
    except Exception:
        return {"p_value": np.nan, "better_than_baseline": None}
    direction = np.mean(subset_folds) >= np.mean(baseline_folds)
    return {"p_value": float(p), "better_than_baseline": bool(direction)}


# ─── Greedy forward lead selection ───────────────────────────────────────────

def greedy_forward_selection(feat_df: pd.DataFrame,
                              max_leads: int = MAX_GREEDY_LEADS) -> list[dict]:
    """
    At each step, add the single lead that maximises mean cross-validated AUC.
    Returns a list of {step, lead_added, leads, auc_mean} dicts.
    """
    remaining = list(range(12))
    selected  = []
    path      = []

    for step in range(1, max_leads + 1):
        best_auc   = -np.inf
        best_lead  = None
        best_result = None

        for lead_i in remaining:
            candidate = selected + [lead_i]
            result    = evaluate_subset(feat_df, candidate)
            auc_mean  = result["auc"]["mean"]
            if auc_mean > best_auc:
                best_auc    = auc_mean
                best_lead   = lead_i
                best_result = result

        selected.append(best_lead)
        remaining.remove(best_lead)
        path.append({
            "step":       step,
            "lead_added": LEAD_NAMES[best_lead],
            "leads":      [LEAD_NAMES[i] for i in selected],
            "lead_indices": list(selected),
            "auc_mean":   best_auc,
            "auc_ci95":   [best_result["auc"]["ci95_lo"],
                           best_result["auc"]["ci95_hi"]],
            "result":     best_result,
        })
        print(f"      Step {step}: added {LEAD_NAMES[best_lead]:>4}  "
              f"AUC={best_auc:.4f}  "
              f"Leads: {[LEAD_NAMES[i] for i in selected]}")

    return path


# ─── Main classification loop ─────────────────────────────────────────────────

def run_experiment(exp_name: str):
    feat_csv = os.path.join(OUTPUT_DIR, f"{exp_name}_features.csv")
    if not os.path.isfile(feat_csv):
        print(f"  [SKIP] {feat_csv} not found — run 02_extract_features.py first.")
        return

    feat_df = pd.read_csv(feat_csv, index_col="ecg_id")
    print(f"\n  Records: {len(feat_df):,}  "
          f"| Labels: {feat_df['label'].value_counts().to_dict()}")

    results = {}   # subset_key → result dict

    # ── 12-lead baseline ──────────────────────────────────────────────────────
    print("\n  [1/5] 12-lead baseline …")
    baseline_result = evaluate_subset(feat_df, list(range(12)))
    results["12-lead"] = baseline_result
    baseline_folds = baseline_result["auc"]["fold_values"]
    print(f"        AUC = {baseline_result['auc']['mean']:.4f} "
          f"[{baseline_result['auc']['ci95_lo']:.4f}, "
          f"{baseline_result['auc']['ci95_hi']:.4f}]")

    # ── Single-lead experiments ────────────────────────────────────────────────
    print("\n  [2/5] Single-lead experiments …")
    single_lead_results = {}
    for i, name in enumerate(LEAD_NAMES):
        res = evaluate_subset(feat_df, [i])
        wlcx = wilcoxon_vs_baseline(baseline_folds, res["auc"]["fold_values"])
        res["wilcoxon_vs_12lead"] = wlcx
        results[f"single_{name}"] = res
        single_lead_results[name] = res
        print(f"    {name:>4}: AUC={res['auc']['mean']:.4f}  "
              f"p={wlcx['p_value']:.4f}")

    # ── Named clinical subsets ─────────────────────────────────────────────────
    print("\n  [3/5] Named clinical subsets …")
    for subset_name, indices in NAMED_SUBSETS.items():
        if subset_name == "12-lead":
            continue
        res  = evaluate_subset(feat_df, indices)
        wlcx = wilcoxon_vs_baseline(baseline_folds, res["auc"]["fold_values"])
        res["wilcoxon_vs_12lead"] = wlcx
        results[f"named_{subset_name}"] = res
        print(f"    {subset_name:<18}: AUC={res['auc']['mean']:.4f}  "
              f"p={wlcx['p_value']:.4f}")

    # ── All 2-lead combinations ────────────────────────────────────────────────
    print("\n  [4/5] All 2-lead combinations (C(12,2)=66) …")
    best_2lead = {"auc_mean": -np.inf}
    pair_rows  = []
    for pair in itertools.combinations(range(12), 2):
        res  = evaluate_subset(feat_df, list(pair))
        wlcx = wilcoxon_vs_baseline(baseline_folds, res["auc"]["fold_values"])
        res["wilcoxon_vs_12lead"] = wlcx
        key  = "+".join(LEAD_NAMES[i] for i in pair)
        results[f"pair_{key}"] = res
        pair_rows.append({"leads": key, "auc_mean": res["auc"]["mean"],
                          "ci_lo": res["auc"]["ci95_lo"],
                          "ci_hi": res["auc"]["ci95_hi"],
                          "p_wilcoxon": wlcx["p_value"]})
        if res["auc"]["mean"] > best_2lead["auc_mean"]:
            best_2lead = {"leads": key, "auc_mean": res["auc"]["mean"], "result": res}

    pair_df = pd.DataFrame(pair_rows).sort_values("auc_mean", ascending=False)
    print(f"    Best 2-lead: {best_2lead['leads']}  "
          f"AUC={best_2lead['auc_mean']:.4f}")
    pair_df.to_csv(os.path.join(OUTPUT_DIR, f"{exp_name}_2lead_ranking.csv"),
                   index=False)

    # ── All 3-lead combinations ────────────────────────────────────────────────
    print("\n  [5/5] All 3-lead combinations (C(12,3)=220) …")
    best_3lead  = {"auc_mean": -np.inf}
    triple_rows = []
    for triple in tqdm(list(itertools.combinations(range(12), 3)),
                       desc="3-lead", leave=False):
        res  = evaluate_subset(feat_df, list(triple))
        wlcx = wilcoxon_vs_baseline(baseline_folds, res["auc"]["fold_values"])
        res["wilcoxon_vs_12lead"] = wlcx
        key  = "+".join(LEAD_NAMES[i] for i in triple)
        results[f"triple_{key}"] = res
        triple_rows.append({"leads": key, "auc_mean": res["auc"]["mean"],
                             "ci_lo": res["auc"]["ci95_lo"],
                             "ci_hi": res["auc"]["ci95_hi"],
                             "p_wilcoxon": wlcx["p_value"]})
        if res["auc"]["mean"] > best_3lead["auc_mean"]:
            best_3lead = {"leads": key, "auc_mean": res["auc"]["mean"], "result": res}

    triple_df = pd.DataFrame(triple_rows).sort_values("auc_mean", ascending=False)
    print(f"    Best 3-lead: {best_3lead['leads']}  "
          f"AUC={best_3lead['auc_mean']:.4f}")
    triple_df.to_csv(os.path.join(OUTPUT_DIR, f"{exp_name}_3lead_ranking.csv"),
                     index=False)

    # ── Greedy forward selection ───────────────────────────────────────────────
    print("\n  [+] Greedy forward lead selection …")
    greedy_path = greedy_forward_selection(feat_df)

    # ── Build summary table ────────────────────────────────────────────────────
    summary_rows = []
    for key, res in results.items():
        wlcx = res.get("wilcoxon_vs_12lead", {})
        summary_rows.append({
            "configuration":      key,
            "n_leads":            res["n_leads"],
            "leads":              ",".join(res["lead_names"]),
            "auc_mean":           round(res["auc"]["mean"], 4),
            "auc_ci95_lo":        round(res["auc"]["ci95_lo"], 4),
            "auc_ci95_hi":        round(res["auc"]["ci95_hi"], 4),
            "auc_pr_mean":        round(res["auc_pr"]["mean"], 4),
            "f1_mean":            round(res["f1"]["mean"], 4),
            "mcc_mean":           round(res["mcc"]["mean"], 4),
            "precision_mean":     round(res["precision"]["mean"], 4),
            "recall_mean":        round(res["recall"]["mean"], 4),
            "wilcoxon_p":         round(wlcx.get("p_value", np.nan), 4),
            "better_than_12lead": wlcx.get("better_than_baseline", None),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("auc_mean", ascending=False)
    summary_path = os.path.join(OUTPUT_DIR, f"{exp_name}_classification_results.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n  ✓ Summary table → {summary_path}")

    # Save full results + greedy path as JSON (for visualisation script)
    json_path = os.path.join(OUTPUT_DIR, f"{exp_name}_full_results.json")
    json_payload = {
        "greedy_path":    greedy_path,
        "baseline_auc":   baseline_result["auc"],
    }
    with open(json_path, "w") as f:
        json.dump(json_payload, f, indent=2, default=str)
    print(f"  ✓ Full results   → {json_path}")

    # ── Print top-10 configurations ───────────────────────────────────────────
    print(f"\n  Top-10 configurations by AUC:")
    print(summary_df.head(10)[["configuration", "n_leads",
                                "auc_mean", "auc_ci95_lo",
                                "auc_ci95_hi", "wilcoxon_p"]].to_string(index=False))


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 3 — Classification & Lead Ablation")
    print("=" * 70)

    for _, exp_name in BINARY_EXPERIMENTS:
        print(f"\n{'─'*70}")
        print(f"Experiment: {exp_name}")
        print(f"{'─'*70}")
        run_experiment(exp_name)

    print("\n" + "=" * 70)
    print("03_classify_leads.py COMPLETE")
    print("=" * 70)
