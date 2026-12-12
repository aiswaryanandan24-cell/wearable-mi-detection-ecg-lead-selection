"""
02_extract_features.py — Publication-grade ECG feature extraction.

Features extracted per lead (physiologically grounded):
  1.  rr_mean          – mean RR interval (ms) → heart rate proxy
  2.  rr_std           – RR interval SD → HRV / arrhythmia marker
  3.  qrs_amplitude    – peak-to-peak QRS voltage (mV) → hypertrophy marker
  4.  qrs_duration     – QRS width (ms) → bundle branch block marker
  5.  t_amplitude      – mean T-wave amplitude (mV) → repolarisation marker
  6.  t_asymmetry      – T-wave rise/fall ratio → morphology marker
  7.  st_elevation     – mean J+60ms deviation from PR baseline (mV) ← KEY for MI
  8.  st_slope         – linear slope over J+60..140 ms segment (mV/ms)
  9.  signal_rms       – overall RMS power
  10. signal_kurtosis  – distribution kurtosis (morphology, replaces ZCR)

Zero-crossing rate is intentionally EXCLUDED and replaced with kurtosis,
which has a clear physiological interpretation (peakedness of the waveform
distribution — high kurtosis correlates with sharp QRS morphology).

Design decisions:
  • Pan-Tompkins-inspired R-peak detection (derivative + squaring + MWI)
    implemented without needing additional libraries.
  • All timing offsets follow the 100 Hz sampling rate defined in config.py.
  • Beats near signal edges (< 0.3 s from either end) are excluded.
  • Per-recording features are the MEDIAN over beats (robust to outlier beats).
  • Recordings where fewer than MIN_BEATS_PER_RECORDING beats survive are
    flagged with NaN features and excluded downstream.

Run:  python 02_extract_features.py
"""

import os, warnings
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import kurtosis as scipy_kurtosis
from tqdm import tqdm
from pathlib import Path
from config import (
    DATASET_ROOT, OUTPUT_DIR,
    SAMPLING_RATE, SIGNAL_LENGTH, N_LEADS, LEAD_NAMES,
    BP_LOW_HZ, BP_HIGH_HZ, BP_ORDER,
    QRS_PRE_SAMPLES, QRS_POST_SAMPLES,
    ST_OFFSET_SAMPLES, ST_WIN_SAMPLES,
    T_START_SAMPLES, T_END_SAMPLES,
    PR_PRE_SAMPLES, PR_POST_SAMPLES,
    MIN_BEATS_PER_RECORDING,
    BINARY_EXPERIMENTS,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─── Signal processing utilities ─────────────────────────────────────────────

def bandpass_filter(signal: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """4th-order Butterworth bandpass filter (0.5–40 Hz)."""
    b, a = butter(BP_ORDER, [BP_LOW_HZ / (fs / 2), BP_HIGH_HZ / (fs / 2)],
                  btype="band")
    return filtfilt(b, a, signal, axis=0)


def detect_r_peaks(lead_signal: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """
    Simplified Pan-Tompkins R-peak detector.
    Steps: differentiate → square → moving-window integration → find_peaks.
    Uses Lead II by preference; caller passes whichever lead is best available.
    """
    # Derivative (emphasises QRS high-frequency content)
    diff = np.diff(lead_signal, prepend=lead_signal[0])
    # Square (all positive, amplifies large slopes)
    squared = diff ** 2
    # Moving-window integration (150 ms window)
    win = max(1, int(0.150 * fs))
    kernel = np.ones(win) / win
    mwi = np.convolve(squared, kernel, mode="same")

    # Adaptive threshold: 40% of maximum
    threshold = 0.40 * mwi.max()
    min_distance = int(0.25 * fs)   # refractory period ≈ 250 ms

    peaks, props = find_peaks(mwi, height=threshold, distance=min_distance)

    # Refine to true R-peak within ±50 ms window
    refined = []
    half = int(0.050 * fs)
    for p in peaks:
        lo = max(0, p - half)
        hi = min(len(lead_signal) - 1, p + half)
        refined.append(lo + np.argmax(np.abs(lead_signal[lo:hi + 1])))

    return np.array(refined, dtype=int)


def compute_pr_baseline(lead_signal: np.ndarray, r_peaks: np.ndarray) -> np.ndarray:
    """Return per-beat PR-segment baseline (mean of samples [R-200ms : R-120ms])."""
    baselines = []
    for r in r_peaks:
        lo = r - PR_PRE_SAMPLES
        hi = r - PR_POST_SAMPLES
        if lo < 0 or hi < 0:
            baselines.append(np.nan)
        else:
            baselines.append(np.mean(lead_signal[lo:hi]))
    return np.array(baselines)


def extract_lead_features(lead_signal: np.ndarray,
                           r_peaks: np.ndarray,
                           fs: int = SAMPLING_RATE) -> dict:
    """
    Extract the 10 features for a single lead from the beat sequence
    defined by r_peaks.

    Returns a dict of median values over all valid beats.
    NaN is returned for any feature that cannot be computed.
    """
    n = len(lead_signal)
    edge_margin = int(0.30 * fs)   # 300 ms from signal edge

    # Keep only interior peaks
    valid_idx = np.where(
        (r_peaks > edge_margin) & (r_peaks < n - edge_margin)
    )[0]
    r_valid = r_peaks[valid_idx]

    if len(r_valid) < MIN_BEATS_PER_RECORDING:
        nan10 = {k: np.nan for k in [
            "rr_mean", "rr_std", "qrs_amplitude", "qrs_duration",
            "t_amplitude", "t_asymmetry",
            "st_elevation", "st_slope",
            "signal_rms", "signal_kurtosis",
        ]}
        nan10["n_beats"] = len(r_valid)
        return nan10

    # ── RR intervals ──────────────────────────────────────────────────────────
    rr_samples = np.diff(r_valid)
    rr_ms      = rr_samples * (1000 / fs)
    rr_mean    = np.median(rr_ms)
    rr_std     = np.std(rr_ms)

    # ── PR baseline per beat ───────────────────────────────────────────────────
    pr_base = compute_pr_baseline(lead_signal, r_valid)

    # ── Beat-level features ────────────────────────────────────────────────────
    qrs_amplitudes, qrs_durations = [], []
    t_amplitudes, t_asymmetries   = [], []
    st_elevations, st_slopes_list  = [], []

    for i, r in enumerate(r_valid):
        baseline = pr_base[i]
        if np.isnan(baseline):
            continue

        # QRS window: [R - 5 : R + 8]
        qrs_lo = r - QRS_PRE_SAMPLES
        qrs_hi = r + QRS_POST_SAMPLES
        if qrs_lo < 0 or qrs_hi >= n:
            continue
        qrs_seg = lead_signal[qrs_lo:qrs_hi + 1]
        qrs_amp  = np.max(qrs_seg) - np.min(qrs_seg)
        qrs_amplitudes.append(qrs_amp)

        # QRS duration (samples above 10% of amplitude)
        thresh_qrs = 0.10 * qrs_amp + np.min(qrs_seg)
        above = np.where(np.abs(qrs_seg - lead_signal[r]) > thresh_qrs / 2)[0]
        qrs_dur_ms = (len(above) / fs) * 1000 if len(above) > 0 else np.nan
        qrs_durations.append(qrs_dur_ms)

        # J-point = R + QRS_POST_SAMPLES
        j_point = r + QRS_POST_SAMPLES

        # ST elevation: amplitude at J+60ms relative to PR baseline
        st_sample = j_point + ST_OFFSET_SAMPLES
        if st_sample >= n:
            continue
        st_elev = lead_signal[st_sample] - baseline
        st_elevations.append(st_elev)

        # ST slope: linear fit over J+60ms .. J+140ms
        st_lo = j_point + ST_OFFSET_SAMPLES
        st_hi = st_lo + ST_WIN_SAMPLES
        if st_hi < n:
            seg   = lead_signal[st_lo:st_hi] - baseline
            t_ax  = np.arange(len(seg)) / fs * 1000   # ms
            slope = np.polyfit(t_ax, seg, 1)[0] if len(seg) > 1 else np.nan
            st_slopes_list.append(slope)

        # T-wave window: [R+150ms : R+350ms]
        t_lo = r + T_START_SAMPLES
        t_hi = r + T_END_SAMPLES
        if t_hi >= n:
            continue
        t_seg = lead_signal[t_lo:t_hi + 1] - baseline
        t_amp = np.max(t_seg) if len(t_seg) > 0 else np.nan
        t_amplitudes.append(t_amp)

        # T-wave asymmetry: rise half vs fall half
        if len(t_seg) >= 4:
            peak_idx = np.argmax(t_seg)
            rise = np.trapz(t_seg[:peak_idx + 1]) if peak_idx > 0 else np.nan
            fall = np.trapz(t_seg[peak_idx:])    if peak_idx < len(t_seg) - 1 else np.nan
            asym = rise / (np.abs(fall) + 1e-9) if (not np.isnan(rise) and not np.isnan(fall)) else np.nan
            t_asymmetries.append(asym)

    def med(lst):
        arr = np.array([x for x in lst if not np.isnan(x)])
        return float(np.median(arr)) if len(arr) > 0 else np.nan

    return {
        "rr_mean":         rr_mean,
        "rr_std":          rr_std,
        "qrs_amplitude":   med(qrs_amplitudes),
        "qrs_duration":    med(qrs_durations),
        "t_amplitude":     med(t_amplitudes),
        "t_asymmetry":     med(t_asymmetries),
        "st_elevation":    med(st_elevations),
        "st_slope":        med(st_slopes_list),
        "signal_rms":      float(np.sqrt(np.mean(lead_signal ** 2))),
        "signal_kurtosis": float(scipy_kurtosis(lead_signal, fisher=True)),
        "n_beats":         len(r_valid),
    }


def load_and_filter(filename_lr: str) -> np.ndarray | None:
    """
    Load a PTB-XL record from DATASET_ROOT and return a filtered
    (SIGNAL_LENGTH × N_LEADS) array, or None on error.
    """
    record_path = os.path.join(DATASET_ROOT, filename_lr)
    try:
        record = wfdb.rdsamp(record_path)
        sig = record[0]   # shape: (samples, leads)
    except Exception as e:
        return None

    if sig.shape != (SIGNAL_LENGTH, N_LEADS):
        # Pad or truncate gracefully
        if sig.shape[0] < SIGNAL_LENGTH:
            pad = np.zeros((SIGNAL_LENGTH - sig.shape[0], N_LEADS))
            sig = np.vstack([sig, pad])
        else:
            sig = sig[:SIGNAL_LENGTH, :]
        if sig.shape[1] != N_LEADS:
            return None

    sig_f = bandpass_filter(sig)

    # Replace remaining NaN/Inf (rare) with zeros
    if not np.isfinite(sig_f).all():
        sig_f = np.nan_to_num(sig_f, nan=0.0, posinf=0.0, neginf=0.0)

    return sig_f


# ─── Main feature extraction loop ─────────────────────────────────────────────

def extract_features_for_experiment(exp_name: str):
    csv_in  = os.path.join(OUTPUT_DIR, f"{exp_name}_clean.csv")
    csv_out = os.path.join(OUTPUT_DIR, f"{exp_name}_features.csv")

    if not os.path.isfile(csv_in):
        print(f"  [SKIP] {csv_in} not found — run 01_clean_data.py first.")
        return

    meta = pd.read_csv(csv_in, index_col="ecg_id")
    print(f"\n  Processing {len(meta):,} records for {exp_name} …")

    FEATURE_NAMES = [
        "rr_mean", "rr_std",
        "qrs_amplitude", "qrs_duration",
        "t_amplitude", "t_asymmetry",
        "st_elevation", "st_slope",
        "signal_rms", "signal_kurtosis",
    ]
    N_FEAT = len(FEATURE_NAMES)

    rows = []
    failed = 0

    for ecg_id, row in tqdm(meta.iterrows(), total=len(meta), desc=exp_name):
        sig = load_and_filter(row["filename_lr"])
        if sig is None:
            failed += 1
            continue

        # Detect R-peaks on Lead II (best for rhythm; index 1)
        r_peaks = detect_r_peaks(sig[:, 1])

        # Build feature row
        feat_row = {"ecg_id": ecg_id,
                    "patient_id": row["patient_id"],
                    "strat_fold": row["strat_fold"],
                    "label": row["label"]}

        all_ok = True
        for lead_i, lead_name in enumerate(LEAD_NAMES):
            feats = extract_lead_features(sig[:, lead_i], r_peaks)
            for feat_name in FEATURE_NAMES:
                feat_row[f"{lead_name}_{feat_name}"] = feats.get(feat_name, np.nan)

            # If too few beats, flag this record
            if feats.get("n_beats", 0) < MIN_BEATS_PER_RECORDING:
                all_ok = False

        feat_row["enough_beats"] = all_ok
        rows.append(feat_row)

    feat_df = pd.DataFrame(rows).set_index("ecg_id")

    # Drop recordings where any lead had insufficient beats
    n_before = len(feat_df)
    feat_df = feat_df[feat_df["enough_beats"]].drop(columns=["enough_beats"])
    n_after  = len(feat_df)
    print(f"    Loaded: {n_before:,}  |  Failed signal load: {failed}  "
          f"|  Insufficient beats: {n_before - n_after - failed}  "
          f"|  Final: {n_after:,}")

    # Drop rows with > 20% missing feature values (extremely rare)
    n_feat_cols = len(LEAD_NAMES) * N_FEAT
    max_nan     = int(0.20 * n_feat_cols)
    nan_counts  = feat_df.iloc[:, 3:].isna().sum(axis=1)
    excess_nan  = nan_counts > max_nan
    print(f"    Records with >20% NaN features: {excess_nan.sum():,} → dropped")
    feat_df = feat_df[~excess_nan]

    # Impute remaining NaN with per-fold median (leakage-free imputation)
    # For each feature, impute within the training fold it belongs to
    feat_cols = [c for c in feat_df.columns if c not in
                 ["patient_id", "strat_fold", "label"]]
    for col in feat_cols:
        if feat_df[col].isna().any():
            fold_medians = feat_df.groupby("strat_fold")[col].transform("median")
            feat_df[col] = feat_df[col].fillna(fold_medians)
            # If still NaN (entire fold is NaN), fill with global median
            feat_df[col] = feat_df[col].fillna(feat_df[col].median())

    feat_df.to_csv(csv_out)
    print(f"    ✓ Features saved → {csv_out}")
    print(f"    Feature matrix shape: {feat_df.shape}")
    print(f"    Label distribution:\n{feat_df['label'].value_counts().to_string()}")


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 2 — ECG Feature Extraction")
    print("=" * 70)

    for _, exp_name in BINARY_EXPERIMENTS:
        extract_features_for_experiment(exp_name)

    print("\n" + "=" * 70)
    print("02_extract_features.py COMPLETE")
    print("=" * 70)
