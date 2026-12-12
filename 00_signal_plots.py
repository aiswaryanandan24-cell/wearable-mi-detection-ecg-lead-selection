"""
00_signal_plots.py  —  Step-by-step signal visualization
==========================================================
Generates a full visual audit of the ECG pipeline:
  Fig A  — Dataset overview  (class counts, fold balance, recording duration)
  Fig B  — Raw 12-lead ECG waveform (normal vs MI example)
  Fig C  — Raw vs filtered comparison (before/after Butterworth)
  Fig D  — R-peak detection walkthrough (derivative, squared, integrated, peaks)
  Fig E  — Beat segmentation overlay (all beats stacked + median)
  Fig F  — ST-segment measurement close-up (J-point, baseline, elevation)
  Fig G  — Feature distributions by class (violin plots, 12 key features)
  Fig H  — Feature correlation heatmap (120 features → per-lead block)
  Fig I  — Signal quality summary table (per-lead SNR, R-peak count, clip rate)
  Fig J  — Class-balanced fold table (records per class per fold)

All figures saved as PDF + PNG in outputs/figures/signal_qc/
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.signal import butter, filtfilt, find_peaks
import wfdb

# ── Config import ─────────────────────────────────────────────────────────────
from config import (
    DATASET_ROOT, SAMPLING_RATE, LEAD_NAMES,
    OUTPUT_DIR, BINARY_EXPERIMENTS,
    BP_LOW_HZ as FILTER_LOW, BP_HIGH_HZ as FILTER_HIGH, BP_ORDER as FILTER_ORDER,
    QRS_POST_SAMPLES as J_POINT_SAMPLES,
    ST_OFFSET_SAMPLES, ST_WIN_SAMPLES as ST_END_SAMPLES,
    PR_PRE_SAMPLES, PR_POST_SAMPLES,
    RANDOM_STATE,
)

# Derived constants
BEAT_PRE_SAMPLES  = int(0.25 * SAMPLING_RATE)   # 250 ms before R
BEAT_POST_SAMPLES = int(0.45 * SAMPLING_RATE)   # 450 ms after R
R_REFINE_SAMPLES  = int(0.05 * SAMPLING_RATE)   # ±50 ms refinement window
ST_END_SAMPLES    = ST_OFFSET_SAMPLES + ST_END_SAMPLES  # J+60 to J+140 ms

OUT_QC = os.path.join(OUTPUT_DIR, "figures", "signal_qc")
os.makedirs(OUT_QC, exist_ok=True)

PALETTE = {
    "NORM":  "#4C9BE8",
    "MI":    "#E05C5C",
    "STTC":  "#F5A623",
    "raw":   "#AAAAAA",
    "filt":  "#2C7BB6",
    "rpeak": "#E05C5C",
    "beat":  "#4C9BE8",
    "median":"#1a1a2e",
    "j":     "#E05C5C",
    "base":  "#4C9BE8",
    "st":    "#F5A623",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
})

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_ptbxl_db():
    db_path = os.path.join(DATASET_ROOT, "ptbxl_database.csv")
    df = pd.read_csv(db_path, index_col="ecg_id")
    df.scp_codes = df.scp_codes.apply(eval)
    return df

def load_scp_statements():
    p = os.path.join(DATASET_ROOT, "scp_statements.csv")
    return pd.read_csv(p, index_col=0)

def superclass_map(scp_df):
    return scp_df[scp_df.diagnostic == 1]["diagnostic_class"].to_dict()

def get_superclass(codes, sc_map, threshold=100):
    classes = {sc_map[c] for c, v in codes.items()
               if c in sc_map and v >= threshold}
    return list(classes)[0] if len(classes) == 1 else None

def load_signal(row):
    fname = row.filename_lr if SAMPLING_RATE == 100 else row.filename_hr
    path = os.path.join(DATASET_ROOT, fname)
    rec = wfdb.rdrecord(path)
    return rec.p_signal  # (N_samples, 12)

def bandpass(sig, fs=SAMPLING_RATE, low=FILTER_LOW, high=FILTER_HIGH, order=FILTER_ORDER):
    b, a = butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, sig, axis=0)

def detect_rpeaks(lead_sig, fs=SAMPLING_RATE):
    diff = np.diff(lead_sig)
    sq   = diff ** 2
    win  = int(0.15 * fs)
    integrated = np.convolve(sq, np.ones(win)/win, mode='same')
    threshold = 0.40 * integrated.max()
    peaks, _ = find_peaks(integrated, distance=int(0.25*fs), height=threshold)
    refined = []
    for p in peaks:
        lo = max(0, p - R_REFINE_SAMPLES)
        hi = min(len(lead_sig)-1, p + R_REFINE_SAMPLES)
        refined.append(lo + np.argmax(np.abs(lead_sig[lo:hi+1])))
    return np.array(refined, dtype=int), diff, sq, integrated, threshold

def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT_QC, f"{name}.{ext}"),
                    bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  ✓ {name}")


# ══════════════════════════════════════════════════════════════════════════════
# Load DB + derive labels
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("Step 0  —  Loading PTB-XL database")
print("="*70)

db      = load_ptbxl_db()
scp_df  = load_scp_statements()
sc_map  = superclass_map(scp_df)

db["superclass"] = db.scp_codes.apply(lambda c: get_superclass(c, sc_map))
db_labeled = db.dropna(subset=["superclass"]).copy()

print(f"  Total records  : {len(db):,}")
print(f"  Labeled records: {len(db_labeled):,}")
print(f"  Class counts   :\n{db_labeled.superclass.value_counts().to_string()}")

# Pick example records
norm_rows = db_labeled[db_labeled.superclass == "NORM"]
mi_rows   = db_labeled[db_labeled.superclass == "MI"]
sttc_rows = db_labeled[db_labeled.superclass == "STTC"]

rng = np.random.default_rng(RANDOM_STATE)
norm_ex = norm_rows.iloc[rng.integers(0, min(50, len(norm_rows)))]
mi_ex   = mi_rows.iloc[rng.integers(0, min(50, len(mi_rows)))]


# ══════════════════════════════════════════════════════════════════════════════
# Fig A  —  Dataset overview
# ══════════════════════════════════════════════════════════════════════════════
print("\nFig A  —  Dataset overview")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Fig A  |  PTB-XL Dataset Overview", fontsize=13, fontweight='bold', y=1.02)

# A1: class distribution
class_counts = db_labeled.superclass.value_counts()
colors_list = [PALETTE.get(c, "#888888") for c in class_counts.index]
bars = axes[0].bar(class_counts.index, class_counts.values, color=colors_list, edgecolor='white', linewidth=0.8)
axes[0].set_title("A1  |  Records per Diagnostic Class", fontweight='bold', fontsize=10)
axes[0].set_xlabel("Superclass")
axes[0].set_ylabel("Number of records")
for bar, val in zip(bars, class_counts.values):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+30,
                 f"{val:,}", ha='center', va='bottom', fontsize=8)

# A2: fold balance (stacked bar)
fold_class = db_labeled.groupby(["strat_fold","superclass"]).size().unstack(fill_value=0)
fold_class = fold_class[[c for c in ["NORM","MI","STTC","CD","HYP"] if c in fold_class.columns]]
fold_colors = [PALETTE.get(c, "#888888") for c in fold_class.columns]
bottom = np.zeros(len(fold_class))
for col, col_color in zip(fold_class.columns, fold_colors):
    axes[1].bar(fold_class.index, fold_class[col], bottom=bottom,
                label=col, color=col_color, edgecolor='white', linewidth=0.5)
    bottom += fold_class[col].values
axes[1].set_title("A2  |  Fold Balance (patient-stratified)", fontweight='bold', fontsize=10)
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("Records")
axes[1].legend(fontsize=7, ncol=2)
axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))

# A3: recording duration histogram
if 'recording_date' in db_labeled.columns:
    # Show signal length distribution
    axes[2].text(0.5, 0.5, "All recordings\n10 seconds\n100 Hz sampling\n1000 samples/lead",
                 ha='center', va='center', fontsize=12, transform=axes[2].transAxes,
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f4ff', edgecolor='#1a1a2e'))
    axes[2].set_title("A3  |  Signal Properties", fontweight='bold', fontsize=10)
    axes[2].axis('off')
else:
    summary_text = (
        f"Total patients: {db['patient_id'].nunique():,}\n"
        f"Total records:  {len(db):,}\n"
        f"Labeled records:{len(db_labeled):,}\n"
        f"Sampling rate:  {SAMPLING_RATE} Hz\n"
        f"Duration:       10 s\n"
        f"Leads:          12\n"
        f"Folds:          10"
    )
    axes[2].text(0.05, 0.95, summary_text, va='top', fontsize=9.5,
                 transform=axes[2].transAxes, fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.6', facecolor='#f0f4ff', edgecolor='#1a1a2e'))
    axes[2].set_title("A3  |  Dataset Summary", fontweight='bold', fontsize=10)
    axes[2].axis('off')

plt.tight_layout()
save(fig, "figA_dataset_overview")


# ══════════════════════════════════════════════════════════════════════════════
# Fig B  —  Raw 12-lead ECG (NORM vs MI)
# ══════════════════════════════════════════════════════════════════════════════
print("Fig B  —  Raw 12-lead ECG (NORM vs MI)")

norm_sig = load_signal(norm_ex)
mi_sig   = load_signal(mi_ex)
t = np.arange(norm_sig.shape[0]) / SAMPLING_RATE

fig, axes = plt.subplots(12, 2, figsize=(16, 22), sharex=True)
fig.suptitle("Fig B  |  Raw 12-Lead ECG — Normal vs Myocardial Infarction",
             fontsize=13, fontweight='bold')

for i, lead in enumerate(LEAD_NAMES):
    for j, (sig, label, color) in enumerate([
        (norm_sig, "NORM", PALETTE["NORM"]),
        (mi_sig,   "MI",   PALETTE["MI"])
    ]):
        ax = axes[i, j]
        ax.plot(t, sig[:, i], color=color, linewidth=0.7, alpha=0.9)
        ax.set_ylabel(lead, fontsize=8, rotation=0, labelpad=20, va='center')
        ax.yaxis.set_tick_params(labelsize=6)
        if i == 0:
            ax.set_title(f"{label} Example\n(ecg_id={norm_ex.name if j==0 else mi_ex.name})",
                        fontweight='bold', color=color, fontsize=10)
        if i == 11:
            ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(axis='x', labelsize=6)

plt.tight_layout(rect=[0, 0, 1, 0.98])
save(fig, "figB_raw_12lead_ecg")


# ══════════════════════════════════════════════════════════════════════════════
# Fig C  —  Raw vs filtered (Lead II, both classes)
# ══════════════════════════════════════════════════════════════════════════════
print("Fig C  —  Raw vs filtered")

lead_idx = LEAD_NAMES.index("II")
norm_filt = bandpass(norm_sig)
mi_filt   = bandpass(mi_sig)

fig, axes = plt.subplots(2, 2, figsize=(16, 8))
fig.suptitle("Fig C  |  Preprocessing Step 1: Bandpass Filtering (0.5–40 Hz, 4th-order Butterworth)",
             fontsize=12, fontweight='bold')

pairs = [
    (norm_sig[:,lead_idx], norm_filt[:,lead_idx], "NORM", PALETTE["NORM"]),
    (mi_sig[:,lead_idx],   mi_filt[:,lead_idx],   "MI",   PALETTE["MI"]),
]
for col, (raw, filt, label, color) in enumerate(pairs):
    # Raw
    axes[0,col].plot(t, raw, color=PALETTE["raw"], linewidth=0.8, alpha=0.9, label="Raw")
    axes[0,col].set_title(f"C{col*2+1}  |  {label} — Raw Lead II", fontweight='bold',
                           color=color, fontsize=10)
    axes[0,col].set_ylabel("Amplitude (mV)")
    axes[0,col].legend(fontsize=8)
    # Filtered
    axes[1,col].plot(t, raw, color=PALETTE["raw"], linewidth=0.7, alpha=0.4, label="Raw")
    axes[1,col].plot(t, filt, color=color, linewidth=1.0, label="Filtered")
    axes[1,col].set_title(f"C{col*2+2}  |  {label} — After Butterworth Filter", fontweight='bold',
                           color=color, fontsize=10)
    axes[1,col].set_xlabel("Time (s)")
    axes[1,col].set_ylabel("Amplitude (mV)")
    axes[1,col].legend(fontsize=8)

    # Annotate noise reduction
    raw_std  = raw.std()
    filt_std = filt.std()
    axes[1,col].text(0.02, 0.05,
        f"Raw σ={raw_std:.4f} mV\nFiltered σ={filt_std:.4f} mV",
        transform=axes[1,col].transAxes, fontsize=8,
        bbox=dict(boxstyle='round', facecolor='#fffbe6', edgecolor='#ccaa00'))

plt.tight_layout()
save(fig, "figC_raw_vs_filtered")


# ══════════════════════════════════════════════════════════════════════════════
# Fig D  —  R-peak detection walkthrough (Lead II, MI)
# ══════════════════════════════════════════════════════════════════════════════
print("Fig D  —  R-peak detection")

lead_sig = mi_filt[:, lead_idx]
rpeaks, diff_sig, sq_sig, integrated, threshold = detect_rpeaks(lead_sig)

# Trim to first 4 seconds for clarity
trim = int(4 * SAMPLING_RATE)
t_trim = t[:trim]

fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
fig.suptitle("Fig D  |  Preprocessing Step 2: Pan-Tompkins R-Peak Detection (MI Example, Lead II)",
             fontsize=12, fontweight='bold')

# D1: filtered signal with R-peaks
axes[0].plot(t_trim, lead_sig[:trim], color=PALETTE["filt"], linewidth=1)
rp_trim = rpeaks[rpeaks < trim]
axes[0].plot(t_trim[rp_trim], lead_sig[rp_trim], 'v', color=PALETTE["rpeak"],
             markersize=10, label="R-peak", zorder=5)
axes[0].set_title("D1  |  Filtered Lead II with Detected R-Peaks", fontweight='bold', fontsize=10)
axes[0].set_ylabel("Amplitude (mV)")
axes[0].legend(fontsize=9)
axes[0].text(0.99, 0.95, f"Total R-peaks detected: {len(rpeaks)}",
             transform=axes[0].transAxes, ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='#fff0f0'))

# D2: derivative
axes[1].plot(t_trim, diff_sig[:trim], color="#888888", linewidth=0.8)
axes[1].set_title("D2  |  Step 1: Derivative (highlights QRS slope)", fontweight='bold', fontsize=10)
axes[1].set_ylabel("dV/dt")

# D3: squared derivative
axes[2].plot(t_trim, sq_sig[:trim], color="#F5A623", linewidth=0.8)
axes[2].set_title("D3  |  Step 2: Squared (amplifies large changes)", fontweight='bold', fontsize=10)
axes[2].set_ylabel("(dV/dt)²")

# D4: moving-window integration + threshold
axes[3].plot(t_trim, integrated[:trim], color=PALETTE["filt"], linewidth=1, label="Integrated")
axes[3].axhline(threshold, color=PALETTE["rpeak"], linestyle='--', linewidth=1.2,
                label=f"Threshold (40% of max = {threshold:.4f})")
axes[3].plot(t_trim[rp_trim], integrated[rp_trim], 'v', color=PALETTE["rpeak"],
             markersize=9, zorder=5)
axes[3].set_title("D4  |  Step 3: Moving-Window Integration + Threshold → Peak Detection",
                  fontweight='bold', fontsize=10)
axes[3].set_ylabel("Integrated energy")
axes[3].set_xlabel("Time (s)")
axes[3].legend(fontsize=8)

plt.tight_layout()
save(fig, "figD_rpeak_detection")


# ══════════════════════════════════════════════════════════════════════════════
# Fig E  —  Beat segmentation overlay
# ══════════════════════════════════════════════════════════════════════════════
print("Fig E  —  Beat segmentation overlay")

def extract_beats(sig, rpeaks, pre=BEAT_PRE_SAMPLES, post=BEAT_POST_SAMPLES):
    beats = []
    for r in rpeaks:
        lo, hi = r - pre, r + post
        if lo >= 0 and hi <= len(sig):
            beats.append(sig[lo:hi])
    return np.array(beats)

beat_t = np.arange(-BEAT_PRE_SAMPLES, BEAT_POST_SAMPLES) / SAMPLING_RATE * 1000  # ms

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Fig E  |  Preprocessing Step 3: Beat Segmentation (all beats overlaid + median)",
             fontsize=12, fontweight='bold')

for col, (sig, label, color) in enumerate([
    (norm_filt[:, lead_idx], "NORM", PALETTE["NORM"]),
    (mi_filt[:,   lead_idx], "MI",   PALETTE["MI"]),
]):
    rp = detect_rpeaks(sig)[0]
    beats = extract_beats(sig, rp)
    median_beat = np.median(beats, axis=0)

    ax = axes[col]
    for b in beats:
        ax.plot(beat_t, b, color=color, alpha=0.08, linewidth=0.6)
    ax.plot(beat_t, median_beat, color=PALETTE["median"], linewidth=2.0,
            label=f"Median beat (n={len(beats)})", zorder=5)

    # Mark key points on median beat
    r_idx = BEAT_PRE_SAMPLES
    j_idx = r_idx + J_POINT_SAMPLES
    st_idx = r_idx + ST_OFFSET_SAMPLES

    # PR baseline window
    pr_lo = max(0, r_idx - int(0.05*SAMPLING_RATE))
    pr_hi = max(0, r_idx - int(0.01*SAMPLING_RATE))
    baseline = float(np.median(median_beat[pr_lo:pr_hi])) if pr_hi > pr_lo else 0.0

    ax.axvline(beat_t[r_idx], color='k', linestyle=':', linewidth=1, alpha=0.5)
    ax.axvline(beat_t[j_idx], color=PALETTE["j"], linestyle='--', linewidth=1.2, label="J-point")
    ax.axvline(beat_t[st_idx], color=PALETTE["st"], linestyle='--', linewidth=1.2, label="ST measurement")
    ax.axhline(baseline, color=PALETTE["base"], linestyle=':', linewidth=1, label="PR baseline")

    ax.set_title(f"E{col+1}  |  {label} — Beat Overlay, Lead II\n"
                 f"({len(beats)} beats, σ between beats = {beats.std(axis=0).mean():.4f} mV)",
                 fontweight='bold', color=color, fontsize=10)
    ax.set_xlabel("Time relative to R-peak (ms)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
save(fig, "figE_beat_segmentation")


# ══════════════════════════════════════════════════════════════════════════════
# Fig F  —  ST-segment measurement close-up
# ══════════════════════════════════════════════════════════════════════════════
print("Fig F  —  ST segment measurement")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Fig F  |  Feature Extraction: ST-Elevation and ST-Slope Measurement",
             fontsize=12, fontweight='bold')

for col, (sig, label, color) in enumerate([
    (norm_filt[:, lead_idx], "NORM", PALETTE["NORM"]),
    (mi_filt[:,   lead_idx], "MI",   PALETTE["MI"]),
]):
    rp = detect_rpeaks(sig)[0]
    beats = extract_beats(sig, rp)
    if len(beats) == 0:
        continue
    med = np.median(beats, axis=0)

    ax = axes[col]

    # Zoom window: J-point area
    r_idx   = BEAT_PRE_SAMPLES
    j_idx   = r_idx + J_POINT_SAMPLES
    st_idx  = r_idx + ST_OFFSET_SAMPLES
    st_end  = r_idx + ST_END_SAMPLES
    pr_lo   = max(0, r_idx - int(0.05*SAMPLING_RATE))
    pr_hi   = max(0, r_idx - int(0.01*SAMPLING_RATE))
    baseline = float(np.median(med[pr_lo:pr_hi])) if pr_hi > pr_lo else 0.0

    zoom_lo = max(0, j_idx - 5)
    zoom_hi = min(len(med), st_end + 10)
    t_zoom  = beat_t[zoom_lo:zoom_hi]
    sig_zoom = med[zoom_lo:zoom_hi]

    ax.plot(t_zoom, sig_zoom, color=color, linewidth=2.5, zorder=4)

    # PR baseline line
    ax.axhline(baseline, color=PALETTE["base"], linestyle='--', linewidth=1.5,
               label=f"PR baseline = {baseline:.4f} mV")

    # ST measurement point
    if st_idx < len(med):
        st_val = med[st_idx]
        st_elev = st_val - baseline
        ax.plot(beat_t[st_idx], st_val, 'o', color=PALETTE["st"],
                markersize=10, zorder=6, label=f"ST sample (J+60ms)")
        ax.annotate('', xy=(beat_t[st_idx], st_val),
                    xytext=(beat_t[st_idx], baseline),
                    arrowprops=dict(arrowstyle='<->', color=PALETTE["j"], lw=2))
        ax.text(beat_t[st_idx]+2, (st_val+baseline)/2,
                f"ST elev\n{st_elev:+.4f} mV",
                fontsize=9, color=PALETTE["j"], fontweight='bold')

    # ST slope region
    if st_end < len(med):
        st_seg_t   = beat_t[st_idx:st_end]
        st_seg_sig = med[st_idx:st_end]
        ax.fill_between(st_seg_t, baseline, st_seg_sig,
                        alpha=0.25, color=PALETTE["st"], label="ST slope region (60–140ms)")
        # Fit slope
        t_ax = np.arange(len(st_seg_sig)) / SAMPLING_RATE
        if len(t_ax) >= 2:
            slope, intercept = np.polyfit(t_ax, st_seg_sig, 1)
            ax.plot(st_seg_t, np.polyval([slope, intercept], t_ax),
                    color=PALETTE["median"], linewidth=2, linestyle=':', zorder=5,
                    label=f"Slope = {slope:.3f} mV/s")

    ax.axvline(beat_t[j_idx] if j_idx < len(beat_t) else beat_t[-1],
               color='k', linestyle=':', linewidth=1, alpha=0.6, label="J-point")

    ax.set_title(f"F{col+1}  |  {label} — ST Segment Detail, Lead II",
                 fontweight='bold', color=color, fontsize=10)
    ax.set_xlabel("Time relative to R-peak (ms)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
save(fig, "figF_st_measurement")


# ══════════════════════════════════════════════════════════════════════════════
# Fig G  —  Feature distributions by class
# ══════════════════════════════════════════════════════════════════════════════
print("Fig G  —  Feature distributions")

# Load feature CSV if available
feat_path = os.path.join(OUTPUT_DIR, "NORM_vs_MI_features.csv")
if os.path.exists(feat_path):
    feat_df = pd.read_csv(feat_path)
    # Pick a few representative features across lead II
    key_feats = [c for c in feat_df.columns
                 if c.startswith("II_") and not c.startswith("II_rr")]
    key_feats = [c for c in feat_df.columns if "_II" in c or c.endswith("_II")]
    if not key_feats:
        # Try underscore prefix
        key_feats = [c for c in feat_df.columns
                     if any(c.startswith(f"{l}_") for l in ["II","V5","V6","aVR"])]
    key_feats = key_feats[:12]

    if key_feats and 'label' in feat_df.columns:
        fig, axes = plt.subplots(3, 4, figsize=(16, 11))
        fig.suptitle("Fig G  |  Feature Distributions by Class (Lead II & key leads)",
                     fontsize=12, fontweight='bold')
        axes_flat = axes.flatten()

        class_colors = {0: PALETTE["NORM"], 1: PALETTE["MI"]}
        class_names  = {0: "NORM", 1: "MI"}

        for i, feat in enumerate(key_feats[:12]):
            ax = axes_flat[i]
            for cls in sorted(feat_df['label'].unique()):
                vals = feat_df[feat_df['label']==cls][feat].dropna()
                ax.hist(vals, bins=40, alpha=0.55, color=class_colors.get(cls,"#888"),
                        label=class_names.get(cls, str(cls)), density=True, edgecolor='none')
            ax.set_title(feat.replace("_", " "), fontsize=8, fontweight='bold')
            ax.set_xlabel("Value", fontsize=7)
            ax.set_ylabel("Density", fontsize=7)
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.legend(fontsize=7)

        plt.tight_layout()
        save(fig, "figG_feature_distributions")
    else:
        print("  (skipping Fig G — feature columns not found in expected format)")
else:
    print("  (skipping Fig G — NORM_vs_MI_features.csv not found; run 02 first)")


# ══════════════════════════════════════════════════════════════════════════════
# Fig H  —  Per-lead signal quality table (printed as figure)
# ══════════════════════════════════════════════════════════════════════════════
print("Fig H  —  Signal quality table")

print("  Computing per-lead quality metrics on 50 NORM + 50 MI examples …")
n_sample = 50
norm_sample = norm_rows.head(n_sample)
mi_sample   = mi_rows.head(n_sample)

quality_rows = []
for lead_i, lead_name in enumerate(LEAD_NAMES):
    for cls, sample_df in [("NORM", norm_sample), ("MI", mi_sample)]:
        snrs, rp_counts, clip_rates = [], [], []
        for _, row in sample_df.iterrows():
            try:
                raw  = load_signal(row)[:, lead_i]
                filt = bandpass(raw.reshape(-1,1))[:,0]
                noise = raw - filt
                snr   = 10 * np.log10(filt.var() / (noise.var()+1e-12))
                rp    = len(detect_rpeaks(filt)[0])
                clip  = np.mean(np.abs(raw) > 0.99*np.abs(raw).max())
                snrs.append(snr); rp_counts.append(rp); clip_rates.append(clip)
            except Exception:
                pass
        quality_rows.append({
            "Lead": lead_name, "Class": cls,
            "Mean SNR (dB)": f"{np.mean(snrs):.1f}" if snrs else "N/A",
            "Mean R-peaks": f"{np.mean(rp_counts):.1f}" if rp_counts else "N/A",
            "Clip rate (%)": f"{np.mean(clip_rates)*100:.2f}" if clip_rates else "N/A",
        })

qdf = pd.DataFrame(quality_rows)

fig, ax = plt.subplots(figsize=(14, 8))
fig.suptitle("Fig H  |  Signal Quality Summary — Per Lead, Per Class\n"
             f"(based on {n_sample} NORM + {n_sample} MI examples)",
             fontsize=12, fontweight='bold')
ax.axis('off')

tbl_data = [list(qdf.columns)] + qdf.values.tolist()
tbl = ax.table(cellText=tbl_data[1:], colLabels=tbl_data[0],
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1.1, 1.45)

for j in range(len(qdf.columns)):
    tbl[0, j].set_facecolor('#1a1a2e')
    tbl[0, j].set_text_props(color='white', fontweight='bold')

for i in range(1, len(qdf)+1):
    cls = tbl_data[i][1]
    bg = "#e8f4fd" if cls == "NORM" else "#fdeaea"
    for j in range(len(qdf.columns)):
        tbl[i, j].set_facecolor(bg)

plt.tight_layout()
save(fig, "figH_signal_quality_table")


# ══════════════════════════════════════════════════════════════════════════════
# Fig I  —  Class-balanced fold table
# ══════════════════════════════════════════════════════════════════════════════
print("Fig I  —  Fold balance table")

# For NORM vs MI
mi_db   = db_labeled[db_labeled.superclass.isin(["NORM","MI"])].copy()
fold_tbl = mi_db.groupby(["strat_fold","superclass"]).size().unstack(fill_value=0)
fold_tbl["Total"] = fold_tbl.sum(axis=1)
fold_tbl.loc["Total"] = fold_tbl.sum()
fold_tbl = fold_tbl.reset_index()

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Fig I  |  Patient-Stratified Fold Balance — NORM vs MI\n"
             "(Each fold is a held-out test set in leave-one-fold-out CV)",
             fontsize=12, fontweight='bold')
ax.axis('off')

tbl = ax.table(cellText=fold_tbl.values,
               colLabels=fold_tbl.columns,
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.8)

for j in range(len(fold_tbl.columns)):
    tbl[0, j].set_facecolor('#1a1a2e')
    tbl[0, j].set_text_props(color='white', fontweight='bold')

# Highlight total row
for j in range(len(fold_tbl.columns)):
    tbl[len(fold_tbl), j].set_facecolor('#d0e8d0')
    tbl[len(fold_tbl), j].set_text_props(fontweight='bold')

plt.tight_layout()
save(fig, "figI_fold_balance_table")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print(f"ALL FIGURES SAVED → {OUT_QC}")
print("="*70)
print("\nFigures generated:")
for f in sorted(os.listdir(OUT_QC)):
    print(f"  {f}")
