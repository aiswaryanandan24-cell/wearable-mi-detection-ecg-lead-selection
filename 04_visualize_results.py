"""
04_visualize_results.py — Publication-quality figures for the ECG lead study.

Figures produced (saved as high-resolution PDF + PNG):
  Fig 1: AUC vs. lead count curve (greedy forward selection path)
  Fig 2: Single-lead AUC bar chart with 95% CI error bars
  Fig 3: Heatmap of all 2-lead pair AUCs (12×12 symmetric matrix)
  Fig 4: Feature importance (permutation-style — mean |coef| per lead across folds)
  Fig 5: PCA biplot on full 12-lead feature matrix (class separation)
  Fig 6: AUC comparison: named clinical subsets vs 12-lead baseline

All figures use a consistent, journal-friendly palette (grey background off,
clean Axes, Times New Roman-equivalent font via matplotlib defaults).

Run:  python 04_visualize_results.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from config import (OUTPUT_DIR, LEAD_NAMES, BINARY_EXPERIMENTS,
                    NAMED_SUBSETS, ALL_FOLDS, RANDOM_STATE,
                    CLASS_WEIGHT, MAX_ITER, C_LOGISTIC)

warnings.filterwarnings("ignore")

FEATURE_NAMES = [
    "rr_mean", "rr_std",
    "qrs_amplitude", "qrs_duration",
    "t_amplitude", "t_asymmetry",
    "st_elevation", "st_slope",
    "signal_rms", "signal_kurtosis",
]

# ─── Plotting style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Serif",
    "font.size":         11,
    "axes.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "legend.frameon":    False,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "pdf.fonttype":      42,   # embeds fonts in PDF (required by most journals)
})

PALETTE = {
    "12-lead":   "#2C3E50",
    "single":    "#2980B9",
    "greedy":    "#E74C3C",
    "named":     "#27AE60",
    "pos":       "#E74C3C",
    "neg":       "#2980B9",
    "grid":      "#EEEEEE",
}

FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def savefig(fig, name):
    for ext in ("pdf", "png"):
        path = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(path)
    print(f"  ✓ Saved → figures/{name}.pdf / .png")
    plt.close(fig)


# ─── Figure 1: AUC vs lead count (greedy path) ───────────────────────────────

def fig_auc_vs_lead_count(exp_name: str, json_path: str, result_csv: str):
    with open(json_path) as f:
        data = json.load(f)

    greedy = data["greedy_path"]
    baseline_auc = data["baseline_auc"]["mean"]

    res_df = pd.read_csv(result_csv)
    single_aucs = (res_df[res_df["n_leads"] == 1]
                   .set_index("leads")["auc_mean"])

    steps   = [d["step"]    for d in greedy]
    aucs    = [d["auc_mean"] for d in greedy]
    ci_lo   = [d["auc_ci95"][0] for d in greedy]
    ci_hi   = [d["auc_ci95"][1] for d in greedy]
    labels  = ["+".join(d["leads"]) for d in greedy]

    fig, ax = plt.subplots(figsize=(8, 5))

    # Greedy path
    ax.fill_between(steps, ci_lo, ci_hi, alpha=0.15, color=PALETTE["greedy"])
    ax.plot(steps, aucs, "o-", color=PALETTE["greedy"],
            linewidth=2, markersize=6, label="Greedy forward selection", zorder=3)

    # 12-lead reference line
    ax.axhline(baseline_auc, linestyle="--", color=PALETTE["12-lead"],
               linewidth=1.5, label=f"12-lead baseline (AUC={baseline_auc:.3f})")

    # Label best lead at each step
    for s, a, lbl in zip(steps, aucs, [d["lead_added"] for d in greedy]):
        ax.annotate(lbl, (s, a), textcoords="offset points",
                    xytext=(4, 4), fontsize=8, color=PALETTE["greedy"])

    ax.set_xlabel("Number of leads selected")
    ax.set_ylabel("AUC-ROC (mean over 10 folds)")
    ax.set_title(f"AUC vs Lead Count — {exp_name.replace('_', ' ')}", fontweight="bold")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlim(0.5, max(steps) + 0.5)
    ax.set_ylim(max(0.4, min(aucs) - 0.05), min(1.0, baseline_auc + 0.05))
    ax.legend(loc="lower right")
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.5, zorder=0)

    fig.tight_layout()
    savefig(fig, f"{exp_name}_fig1_auc_vs_lead_count")


# ─── Figure 2: Single-lead AUC bar chart ──────────────────────────────────────

def fig_single_lead_bar(exp_name: str, result_csv: str, baseline_auc: float):
    res_df = pd.read_csv(result_csv)
    single = (res_df[res_df["n_leads"] == 1]
              .copy()
              .sort_values("auc_mean", ascending=True))
    # Shorten labels
    single["lead"] = single["leads"].str.replace("single_", "", regex=False)

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = [PALETTE["greedy"] if row["wilcoxon_p"] > 0.05
              else PALETTE["single"]
              for _, row in single.iterrows()]

    bars = ax.barh(single["leads"], single["auc_mean"],
                   xerr=[single["auc_mean"] - single["auc_ci95_lo"],
                         single["auc_ci95_hi"] - single["auc_mean"]],
                   color=colors, height=0.6, error_kw={"elinewidth": 1.2,
                                                        "capsize": 3})

    ax.axvline(baseline_auc, linestyle="--", color=PALETTE["12-lead"],
               linewidth=1.5, label=f"12-lead AUC = {baseline_auc:.3f}")

    # Significance annotations
    for i, (_, row) in enumerate(single.iterrows()):
        symbol = "" if row["wilcoxon_p"] > 0.05 else ("*" if row["wilcoxon_p"] > 0.01 else "**")
        if symbol:
            ax.text(row["auc_mean"] + row["auc_ci95_hi"] - row["auc_mean"] + 0.005,
                    i, symbol, va="center", fontsize=9, color="black")

    ax.set_xlabel("AUC-ROC (mean ± 95% CI over 10 folds)")
    ax.set_title(f"Single-lead AUC — {exp_name.replace('_', ' ')}", fontweight="bold")
    ax.set_xlim(0.45, min(1.0, baseline_auc + 0.08))

    blue_patch  = mpatches.Patch(color=PALETTE["single"],  label="p < 0.05 vs 12-lead")
    red_patch   = mpatches.Patch(color=PALETTE["greedy"],  label="p ≥ 0.05 (non-inferior)")
    ax.legend(handles=[blue_patch, red_patch,
                        plt.Line2D([0], [0], linestyle="--",
                                   color=PALETTE["12-lead"], label=f"12-lead AUC")],
              loc="lower right", fontsize=9)

    ax.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.5, zorder=0)
    fig.tight_layout()
    savefig(fig, f"{exp_name}_fig2_single_lead_bar")


# ─── Figure 3: 2-lead AUC heatmap ────────────────────────────────────────────

def fig_2lead_heatmap(exp_name: str, ranking_csv: str):
    df = pd.read_csv(ranking_csv)

    matrix = pd.DataFrame(np.nan, index=LEAD_NAMES, columns=LEAD_NAMES)
    for _, row in df.iterrows():
        leads = row["leads"].split("+")
        if len(leads) == 2:
            matrix.loc[leads[0], leads[1]] = row["auc_mean"]
            matrix.loc[leads[1], leads[0]] = row["auc_mean"]
    np.fill_diagonal(matrix.values, np.nan)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix.values, cmap="RdYlGn",
                   vmin=matrix.values[~np.isnan(matrix.values)].min() - 0.005,
                   vmax=matrix.values[~np.isnan(matrix.values)].max() + 0.005)

    plt.colorbar(im, ax=ax, label="AUC-ROC", fraction=0.04, pad=0.02)

    ax.set_xticks(range(12)); ax.set_yticks(range(12))
    ax.set_xticklabels(LEAD_NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(LEAD_NAMES, fontsize=9)

    # Annotate cells
    for i in range(12):
        for j in range(12):
            v = matrix.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=6, color="black" if v < 0.80 else "white")

    ax.set_title(f"2-Lead Pair AUC Heatmap — {exp_name.replace('_', ' ')}",
                 fontweight="bold", pad=12)
    fig.tight_layout()
    savefig(fig, f"{exp_name}_fig3_2lead_heatmap")


# ─── Figure 4: Lead feature importance (|coefficient| from logistic regression) ──

def fig_feature_importance(exp_name: str, feat_csv: str):
    feat_df = pd.read_csv(feat_csv, index_col="ecg_id")
    feat_cols = [f"{lead}_{feat}"
                 for lead in LEAD_NAMES for feat in FEATURE_NAMES]
    feat_cols = [c for c in feat_cols if c in feat_df.columns]

    all_coefs = []
    for test_fold in ALL_FOLDS:
        train_mask = feat_df["strat_fold"] != test_fold
        X_train = feat_df.loc[train_mask, feat_cols].values
        y_train = feat_df.loc[train_mask, "label"].values

        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_train)

        clf = LogisticRegression(C=C_LOGISTIC, class_weight=CLASS_WEIGHT,
                                 max_iter=MAX_ITER, random_state=RANDOM_STATE,
                                 solver="lbfgs")
        clf.fit(X_tr, y_train)
        all_coefs.append(np.abs(clf.coef_[0]))

    coef_arr = np.array(all_coefs)   # (10 folds, n_features)
    coef_mean = coef_arr.mean(axis=0)
    coef_std  = coef_arr.std(axis=0)

    # Aggregate by lead
    lead_importance = {}
    n_feat = len(FEATURE_NAMES)
    for li, lead in enumerate(LEAD_NAMES):
        start = li * n_feat
        end   = start + n_feat
        lead_importance[lead] = {
            "mean": float(coef_mean[start:end].sum()),
            "std":  float(coef_std[start:end].sum()),
        }

    leads   = list(lead_importance.keys())
    means   = [lead_importance[l]["mean"] for l in leads]
    stds    = [lead_importance[l]["std"]  for l in leads]
    order   = np.argsort(means)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: per-lead total importance
    ax = axes[0]
    ax.bar([leads[i] for i in order], [means[i] for i in order],
           yerr=[stds[i] for i in order], color=PALETTE["single"],
           alpha=0.85, width=0.6, error_kw={"elinewidth": 1.2, "capsize": 3})
    ax.set_xlabel("Lead")
    ax.set_ylabel("Mean |coefficient| sum (across folds)")
    ax.set_title("Per-Lead Feature Importance", fontweight="bold")
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.5, zorder=0)

    # Right: per-feature type heatmap (leads × features)
    ax2 = axes[1]
    feat_matrix = coef_mean.reshape(12, n_feat)
    im = ax2.imshow(feat_matrix, cmap="Blues", aspect="auto")
    ax2.set_xticks(range(n_feat))
    ax2.set_xticklabels(FEATURE_NAMES, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(12))
    ax2.set_yticklabels(LEAD_NAMES, fontsize=9)
    ax2.set_title("Feature × Lead Importance", fontweight="bold")
    plt.colorbar(im, ax=ax2, label="|coef|", fraction=0.04, pad=0.02)

    fig.suptitle(f"Logistic Regression Feature Importance — {exp_name.replace('_', ' ')}",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    savefig(fig, f"{exp_name}_fig4_feature_importance")


# ─── Figure 5: PCA biplot ────────────────────────────────────────────────────

def fig_pca_biplot(exp_name: str, feat_csv: str):
    feat_df = pd.read_csv(feat_csv, index_col="ecg_id")
    feat_cols = [f"{lead}_{feat}"
                 for lead in LEAD_NAMES for feat in FEATURE_NAMES]
    feat_cols = [c for c in feat_cols if c in feat_df.columns]

    X = feat_df[feat_cols].values
    y = feat_df["label"].values

    scaler = StandardScaler()
    X_s    = scaler.fit_transform(X)

    pca    = PCA(n_components=3, random_state=RANDOM_STATE)
    X_pca  = pca.fit_transform(X_s)

    var_exp = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (xi, yi) in zip(axes, [(0, 1), (0, 2)]):
        for label, color, name in [(0, PALETTE["neg"], "NORM"),
                                   (1, PALETTE["pos"], "Positive class")]:
            mask = y == label
            ax.scatter(X_pca[mask, xi], X_pca[mask, yi],
                       c=color, alpha=0.25, s=8, label=name, rasterized=True)
        ax.set_xlabel(f"PC{xi+1} ({var_exp[xi]:.1f}% var)")
        ax.set_ylabel(f"PC{yi+1} ({var_exp[yi]:.1f}% var)")
        ax.legend(markerscale=3, fontsize=9)

    axes[0].set_title("PCA: PC1 vs PC2", fontweight="bold")
    axes[1].set_title("PCA: PC1 vs PC3", fontweight="bold")

    # Scree plot inset
    ax_inset = axes[1].inset_axes([0.65, 0.65, 0.32, 0.30])
    n_pca_full = min(20, X_s.shape[1])
    pca_full   = PCA(n_components=n_pca_full, random_state=RANDOM_STATE)
    pca_full.fit(X_s)
    ax_inset.bar(range(1, n_pca_full + 1),
                 pca_full.explained_variance_ratio_ * 100,
                 color=PALETTE["12-lead"], alpha=0.8)
    ax_inset.set_xlabel("PC", fontsize=7)
    ax_inset.set_ylabel("% Var", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.set_title("Scree", fontsize=7)

    fig.suptitle(f"PCA — {exp_name.replace('_', ' ')}", fontweight="bold")
    fig.tight_layout()
    savefig(fig, f"{exp_name}_fig5_pca_biplot")


# ─── Figure 6: Named subset comparison ───────────────────────────────────────

def fig_named_subset_comparison(exp_name: str, result_csv: str, baseline_auc: float):
    res_df = pd.read_csv(result_csv)

    named_keys = ["12-lead"] + [f"named_{k}" for k in NAMED_SUBSETS if k != "12-lead"]
    named_keys += ["named_Lead-II", "named_Lead-I+V5", "named_I+II+V5"]
    named_keys  = list(dict.fromkeys(named_keys))  # deduplicate

    sub = res_df[res_df["configuration"].isin(named_keys)].copy()
    sub["label"] = sub["configuration"].str.replace("named_", "", regex=False)
    sub = sub.sort_values("auc_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [PALETTE["12-lead"] if lbl == "12-lead" else
              (PALETTE["named"] if v > baseline_auc - 0.02
               else PALETTE["single"])
              for lbl, v in zip(sub["label"], sub["auc_mean"])]

    ax.barh(sub["label"], sub["auc_mean"],
            xerr=[sub["auc_mean"] - sub["auc_ci95_lo"],
                  sub["auc_ci95_hi"] - sub["auc_mean"]],
            color=colors, height=0.55,
            error_kw={"elinewidth": 1.2, "capsize": 3})

    ax.axvline(baseline_auc, linestyle="--", color=PALETTE["12-lead"],
               linewidth=1.5, alpha=0.7)

    for _, row in sub.iterrows():
        p = row.get("wilcoxon_p", np.nan)
        if not np.isnan(p):
            sym = "" if p > 0.05 else ("*" if p > 0.01 else "**")
            if sym:
                ax.text(row["auc_mean"] + 0.004, sub["label"].tolist().index(
                    row["label"]), sym, va="center", fontsize=9)

    ax.set_xlabel("AUC-ROC (mean ± 95% CI, 10-fold CV)")
    ax.set_title(f"Clinical Subset Comparison — {exp_name.replace('_', ' ')}",
                 fontweight="bold")
    ax.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.5, zorder=0)
    fig.tight_layout()
    savefig(fig, f"{exp_name}_fig6_subset_comparison")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("STEP 4 — Generating Publication Figures")
    print("=" * 70)

    for _, exp_name in BINARY_EXPERIMENTS:
        print(f"\n── {exp_name} ──")

        json_path   = os.path.join(OUTPUT_DIR, f"{exp_name}_full_results.json")
        result_csv  = os.path.join(OUTPUT_DIR, f"{exp_name}_classification_results.csv")
        feat_csv    = os.path.join(OUTPUT_DIR, f"{exp_name}_features.csv")
        ranking_2l  = os.path.join(OUTPUT_DIR, f"{exp_name}_2lead_ranking.csv")

        for path in [json_path, result_csv, feat_csv]:
            if not os.path.isfile(path):
                print(f"  [SKIP] Missing {path} — run previous steps first.")
                break
        else:
            res_df = pd.read_csv(result_csv)
            bl_row = res_df[res_df["configuration"] == "12-lead"]
            baseline_auc = float(bl_row["auc_mean"].values[0]) if len(bl_row) else 0.0

            fig_auc_vs_lead_count(exp_name, json_path, result_csv)
            fig_single_lead_bar(exp_name, result_csv, baseline_auc)
            if os.path.isfile(ranking_2l):
                fig_2lead_heatmap(exp_name, ranking_2l)
            fig_feature_importance(exp_name, feat_csv)
            fig_pca_biplot(exp_name, feat_csv)
            fig_named_subset_comparison(exp_name, result_csv, baseline_auc)

    print("\n" + "=" * 70)
    print("04_visualize_results.py COMPLETE")
    print(f"Figures saved → {FIG_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
