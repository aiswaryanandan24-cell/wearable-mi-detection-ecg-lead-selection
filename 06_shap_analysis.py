"""
06_shap_analysis.py — SHAP feature attribution for the logistic regression model.

Answers the question: *which features and which leads matter most for
MI and STTC detection?*

SHAP (SHapley Additive exPlanations) decomposes each prediction into
contributions from individual features, enabling:
  • Per-feature global importance (beeswarm + bar plots)
  • Per-lead aggregated importance (summed |SHAP| across 10 features)
  • Feature × lead heatmap (which feature matters most in which lead)
  • Individual-record waterfall plots (explainability examples)

Method:
  • For each experiment, retrain L2 logistic regression on folds 1–9,
    explain fold 10 as the held-out test set (avoids explaining training data).
  • shap.LinearExplainer (exact, analytical Shapley values for linear models).
  • All plots saved to outputs/figures/shap/.

Run:  python 06_shap_analysis.py
Requires: shap, scikit-learn, pandas, numpy, matplotlib
Install:  pip install shap scikit-learn pandas numpy matplotlib
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import shap
except ImportError:
    raise SystemExit("shap not found. Install with: pip install shap")

from config import (
    OUTPUT_DIR, LEAD_NAMES, BINARY_EXPERIMENTS,
    RANDOM_STATE, CLASS_WEIGHT, MAX_ITER, C_LOGISTIC,
)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)

SHAP_OUT_DIR = os.path.join(OUTPUT_DIR, "figures", "shap")
os.makedirs(SHAP_OUT_DIR, exist_ok=True)

FEATURE_NAMES = [
    "rr_mean", "rr_std",
    "qrs_amplitude", "qrs_duration",
    "t_amplitude", "t_asymmetry",
    "st_elevation", "st_slope",
    "signal_rms", "signal_kurtosis",
]

FEATURE_LABELS = {
    "rr_mean":         "RR mean",
    "rr_std":          "RR std",
    "qrs_amplitude":   "QRS amplitude",
    "qrs_duration":    "QRS duration",
    "t_amplitude":     "T amplitude",
    "t_asymmetry":     "T asymmetry",
    "st_elevation":    "ST elevation",
    "st_slope":        "ST slope",
    "signal_rms":      "Signal RMS",
    "signal_kurtosis": "Signal kurtosis",
}

# ─── Lead colours (one per lead, consistent across all plots) ─────────────────
LEAD_COLORS = {
    "I":   "#4C72B0", "II":  "#DD8452", "III": "#55A868",
    "aVR": "#C44E52", "aVL": "#8172B3", "aVF": "#937860",
    "V1":  "#DA8BC3", "V2":  "#8C8C8C", "V3":  "#CCB974",
    "V4":  "#64B5CD", "V5":  "#E377C2", "V6":  "#17BECF",
}


def get_feature_cols() -> list[str]:
    return [f"{lead}_{feat}"
            for lead in LEAD_NAMES for feat in FEATURE_NAMES]


# ─── Retrain model on folds 1–9, explain fold 10 ─────────────────────────────

def get_shap_values(feat_df: pd.DataFrame,
                    feature_cols: list[str],
                    train_folds=(1, 2, 3, 4, 5, 6, 7, 8, 9),
                    test_fold=10):
    """
    Train LR on train_folds, compute SHAP values for test_fold records.
    Returns (shap_values, X_test_df, y_test, explainer).
    """
    train_mask = feat_df["strat_fold"].isin(train_folds)
    test_mask  = feat_df["strat_fold"] == test_fold

    X_train = feat_df.loc[train_mask, feature_cols].values
    y_train = feat_df.loc[train_mask, "label"].values
    X_test  = feat_df.loc[test_mask,  feature_cols].values
    y_test  = feat_df.loc[test_mask,  "label"].values

    # Scale on training data only
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    clf = LogisticRegression(
        C=C_LOGISTIC,
        class_weight=CLASS_WEIGHT,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )
    clf.fit(X_train_sc, y_train)

    # SHAP LinearExplainer (exact Shapley values for linear models)
    explainer   = shap.LinearExplainer(clf, X_train_sc,
                                       feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_test_sc)   # (n_test, n_features)
    # shap_values is a 2-element list for binary; take class-1 (positive)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    X_test_df = pd.DataFrame(X_test_sc, columns=feature_cols)

    return shap_values, X_test_df, y_test, explainer, scaler


# ─── Plot helpers ─────────────────────────────────────────────────────────────

def _save(fig, path):
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}.png")


def plot_global_bar(shap_values: np.ndarray,
                    feature_cols: list[str],
                    exp_name: str,
                    top_n: int = 20):
    """
    Bar chart: mean |SHAP value| for the top-N features across all leads.
    Bars coloured by lead.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    order    = np.argsort(mean_abs)[::-1][:top_n]

    cols_ordered = [feature_cols[i] for i in order]
    vals_ordered = mean_abs[order]
    colors       = [LEAD_COLORS[c.split("_")[0]] for c in cols_ordered]
    labels_clean = [f"{c.split('_')[0]} · {FEATURE_LABELS.get('_'.join(c.split('_')[1:]), c)}"
                    for c in cols_ordered]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(range(top_n), vals_ordered[::-1], color=colors[::-1])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(labels_clean[::-1], fontsize=8)
    ax.set_xlabel("Mean |SHAP value|", fontsize=10)
    ax.set_title(f"{exp_name.replace('_', ' ')} — Top {top_n} Feature Importances (LR)",
                 fontsize=11, fontweight="bold")

    # Legend for leads
    from matplotlib.patches import Patch
    seen_leads = []
    legend_elems = []
    for c in cols_ordered:
        lead = c.split("_")[0]
        if lead not in seen_leads:
            seen_leads.append(lead)
            legend_elems.append(Patch(facecolor=LEAD_COLORS[lead], label=lead))
    ax.legend(handles=legend_elems, title="Lead", fontsize=7,
              title_fontsize=8, ncol=2, loc="lower right")

    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, os.path.join(SHAP_OUT_DIR, f"{exp_name}_shap_global_bar"))


def plot_lead_importance(shap_values: np.ndarray,
                         feature_cols: list[str],
                         exp_name: str):
    """
    Horizontal bar chart: total |SHAP| per lead (sum across 10 features).
    Gives a single importance score per lead — key result for the paper.
    """
    lead_importance = {}
    for i, col in enumerate(feature_cols):
        lead = col.split("_")[0]
        lead_importance[lead] = (lead_importance.get(lead, 0.0)
                                 + np.abs(shap_values[:, i]).mean())

    leads  = list(LEAD_NAMES)
    values = [lead_importance[l] for l in leads]
    colors = [LEAD_COLORS[l] for l in leads]
    order  = np.argsort(values)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([leads[i] for i in order],
            [values[i] for i in order],
            color=[colors[i] for i in order])
    ax.set_xlabel("Total mean |SHAP value| (summed over 10 features)", fontsize=9)
    ax.set_title(f"{exp_name.replace('_', ' ')} — Per-Lead SHAP Importance (LR)",
                 fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, os.path.join(SHAP_OUT_DIR, f"{exp_name}_shap_lead_importance"))

    # Return ranked lead list for the report
    ranked = sorted(lead_importance.items(), key=lambda x: x[1], reverse=True)
    print(f"  Lead ranking by |SHAP|:")
    for rank, (lead, val) in enumerate(ranked, 1):
        print(f"    {rank:>2}. {lead:<4}  {val:.4f}")
    return ranked


def plot_feature_lead_heatmap(shap_values: np.ndarray,
                              feature_cols: list[str],
                              exp_name: str):
    """
    Heatmap: rows = 10 features, columns = 12 leads.
    Cell = mean |SHAP| for that feature in that lead.
    Reveals which features drive predictions in which leads.
    """
    matrix = np.zeros((len(FEATURE_NAMES), len(LEAD_NAMES)))
    for i, col in enumerate(feature_cols):
        parts   = col.split("_", 1)
        lead_i  = LEAD_NAMES.index(parts[0])
        feat_i  = FEATURE_NAMES.index(parts[1])
        matrix[feat_i, lead_i] = np.abs(shap_values[:, i]).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(LEAD_NAMES)))
    ax.set_xticklabels(LEAD_NAMES, fontsize=9)
    ax.set_yticks(range(len(FEATURE_NAMES)))
    ax.set_yticklabels([FEATURE_LABELS[f] for f in FEATURE_NAMES], fontsize=9)
    plt.colorbar(im, ax=ax, label="Mean |SHAP value|", shrink=0.8)
    ax.set_title(f"{exp_name.replace('_', ' ')} — Feature × Lead SHAP Heatmap (LR)",
                 fontsize=11, fontweight="bold")
    # Annotate cells
    for fi in range(len(FEATURE_NAMES)):
        for li in range(len(LEAD_NAMES)):
            val = matrix[fi, li]
            ax.text(li, fi, f"{val:.3f}", ha="center", va="center",
                    fontsize=5.5,
                    color="white" if val > matrix.max() * 0.6 else "black")
    fig.tight_layout()
    _save(fig, os.path.join(SHAP_OUT_DIR, f"{exp_name}_shap_heatmap"))


def plot_beeswarm(shap_values: np.ndarray,
                  X_test_df: pd.DataFrame,
                  feature_cols: list[str],
                  exp_name: str,
                  top_n: int = 20):
    """
    SHAP beeswarm (summary) plot for top-N features.
    Each dot = one test record; colour = feature value (blue=low, red=high).
    """
    mean_abs  = np.abs(shap_values).mean(axis=0)
    top_idx   = np.argsort(mean_abs)[::-1][:top_n]
    sv_top    = shap_values[:, top_idx]
    X_top     = X_test_df.iloc[:, top_idx].values
    feat_lbls = [
        f"{feature_cols[i].split('_')[0]} · "
        f"{FEATURE_LABELS.get('_'.join(feature_cols[i].split('_')[1:]), feature_cols[i])}"
        for i in top_idx
    ]

    fig, ax = plt.subplots(figsize=(9, 7))
    # Reverse so highest importance is at top
    order = list(range(top_n - 1, -1, -1))

    for rank, fi in enumerate(order):
        y_pos  = rank
        sv_col = sv_top[:, fi]
        x_col  = X_top[:, fi]

        # Jitter y positions slightly
        jitter = np.random.uniform(-0.3, 0.3, size=len(sv_col))
        # Colour by normalised feature value
        x_norm = (x_col - x_col.min()) / (np.ptp(x_col) + 1e-8)
        colors  = plt.cm.coolwarm(x_norm)

        ax.scatter(sv_col, y_pos + jitter, c=colors, s=6, alpha=0.6,
                   linewidths=0, rasterized=True)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feat_lbls[i] for i in order], fontsize=8)
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=10)
    ax.set_title(
        f"{exp_name.replace('_', ' ')} — SHAP Beeswarm (Top {top_n} Features, LR)",
        fontsize=11, fontweight="bold")

    # Colourbar for feature magnitude
    sm = plt.cm.ScalarMappable(cmap="coolwarm",
                                norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label("Feature value\n(low → high)", fontsize=8)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])

    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, os.path.join(SHAP_OUT_DIR, f"{exp_name}_shap_beeswarm"))


def plot_st_feature_spotlight(shap_values: np.ndarray,
                               feature_cols: list[str],
                               y_test: np.ndarray,
                               exp_name: str):
    """
    Special plot for ST-related features (st_elevation, st_slope) only.
    Compares NORM vs positive class to highlight the diagnostic signal.
    Particularly relevant for MI and STTC.
    """
    st_features = ["st_elevation", "st_slope"]
    fig, axes   = plt.subplots(len(LEAD_NAMES), len(st_features),
                               figsize=(10, 20), sharex=False)
    fig.suptitle(
        f"{exp_name.replace('_', ' ')} — ST Feature SHAP by Lead & Class",
        fontsize=12, fontweight="bold", y=1.01)

    norm_mask = y_test == 0
    pos_mask  = y_test == 1

    for li, lead in enumerate(LEAD_NAMES):
        for fi, feat in enumerate(st_features):
            col = f"{lead}_{feat}"
            if col not in feature_cols:
                continue
            ci    = feature_cols.index(col)
            sv    = shap_values[:, ci]
            ax    = axes[li][fi]

            ax.hist(sv[norm_mask], bins=30, alpha=0.6,
                    color="#4C72B0", label="NORM", density=True)
            ax.hist(sv[pos_mask],  bins=30, alpha=0.6,
                    color="#DD8452",
                    label=exp_name.split("_vs_")[1], density=True)
            ax.axvline(0, color="black", linewidth=0.7)
            ax.set_title(f"{lead} · {feat.replace('_', ' ')}",
                         fontsize=7, pad=2)
            ax.set_xlabel("SHAP value", fontsize=6)
            ax.tick_params(labelsize=5)
            ax.spines[["top", "right"]].set_visible(False)
            if li == 0 and fi == 0:
                ax.legend(fontsize=6, frameon=False)

    fig.tight_layout()
    _save(fig, os.path.join(SHAP_OUT_DIR, f"{exp_name}_shap_st_spotlight"))


def save_shap_csv(shap_values: np.ndarray,
                  feature_cols: list[str],
                  exp_name: str):
    """Save mean |SHAP| per feature to CSV for reporting."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "feature":   feature_cols,
        "lead":      [c.split("_")[0] for c in feature_cols],
        "feat_name": ["_".join(c.split("_")[1:]) for c in feature_cols],
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)
    out = os.path.join(SHAP_OUT_DIR, f"{exp_name}_shap_values.csv")
    df.to_csv(out, index=False)
    print(f"  ✓ SHAP values CSV → {out}")
    return df


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_shap_experiment(exp_name: str):
    feat_csv = os.path.join(OUTPUT_DIR, f"{exp_name}_features.csv")
    if not os.path.isfile(feat_csv):
        print(f"  [SKIP] {feat_csv} not found — run 02_extract_features.py first.")
        return

    feat_df     = pd.read_csv(feat_csv, index_col="ecg_id")
    feature_cols = get_feature_cols()

    # Clip t_asymmetry to [-10, 10] to suppress numerical outliers
    for lead in LEAD_NAMES:
        col = f"{lead}_t_asymmetry"
        if col in feat_df.columns:
            feat_df[col] = feat_df[col].clip(-10, 10)

    print(f"  Records: {len(feat_df):,}  "
          f"| Labels: {feat_df['label'].value_counts().to_dict()}")
    print(f"  Training on folds 1–9, explaining fold 10 …")

    shap_values, X_test_df, y_test, explainer, scaler = get_shap_values(
        feat_df, feature_cols)

    print(f"  SHAP values shape: {shap_values.shape}")
    print(f"  Test set: {len(y_test):,} records "
          f"(NORM={int((y_test==0).sum())}, "
          f"pos={int((y_test==1).sum())})")

    print(f"\n  Generating plots …")

    # 1. Global feature importance bar chart
    plot_global_bar(shap_values, feature_cols, exp_name, top_n=20)

    # 2. Per-lead importance
    ranked_leads = plot_lead_importance(shap_values, feature_cols, exp_name)

    # 3. Feature × lead heatmap
    plot_feature_lead_heatmap(shap_values, feature_cols, exp_name)

    # 4. Beeswarm plot
    plot_beeswarm(shap_values, X_test_df, feature_cols, exp_name, top_n=20)

    # 5. ST feature spotlight (especially informative for MI/STTC)
    plot_st_feature_spotlight(shap_values, feature_cols, y_test, exp_name)

    # 6. Save SHAP CSV
    shap_df = save_shap_csv(shap_values, feature_cols, exp_name)

    # Print top 10 features
    print(f"\n  Top 10 features by mean |SHAP|:")
    print(shap_df.head(10)[
        ["lead", "feat_name", "mean_abs_shap"]
    ].to_string(index=False))

    return ranked_leads


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 6 — SHAP Feature Attribution (Logistic Regression)")
    print("=" * 70)
    print(f"  Output directory: {SHAP_OUT_DIR}\n")

    all_rankings = {}
    for _, exp_name in BINARY_EXPERIMENTS:
        print(f"\n{'─'*70}")
        print(f"Experiment: {exp_name}")
        print(f"{'─'*70}")
        ranking = run_shap_experiment(exp_name)
        if ranking:
            all_rankings[exp_name] = ranking

    # Cross-experiment lead ranking comparison
    if len(all_rankings) == 2:
        print("\n" + "=" * 70)
        print("CROSS-EXPERIMENT LEAD RANKING COMPARISON")
        print("=" * 70)
        exp_names = list(all_rankings.keys())
        print(f"{'Rank':<6} {exp_names[0]:<20} {exp_names[1]:<20}")
        print("-" * 46)
        r1 = all_rankings[exp_names[0]]
        r2 = all_rankings[exp_names[1]]
        for rank in range(len(LEAD_NAMES)):
            l1 = f"{r1[rank][0]} ({r1[rank][1]:.4f})" if rank < len(r1) else "-"
            l2 = f"{r2[rank][0]} ({r2[rank][1]:.4f})" if rank < len(r2) else "-"
            print(f"{rank+1:<6} {l1:<20} {l2:<20}")

    print("\n" + "=" * 70)
    print("06_shap_analysis.py COMPLETE")
    print(f"All figures → {SHAP_OUT_DIR}")
    print("=" * 70)
