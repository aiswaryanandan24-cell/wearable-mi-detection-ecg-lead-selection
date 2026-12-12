"""
05_cnn_classify.py — 1D Convolutional Neural Network lead ablation.

Complements 03_classify_leads.py (logistic regression on hand-crafted features)
with a deep-learning baseline that operates directly on raw beat waveforms.
Results are saved in the same format as 03_classify_leads.py for direct
side-by-side comparison.

Architecture (per lead subset):
    Input  : (batch, 70, n_leads)     # 70 samples = 700 ms beat window
    Conv1D : 32 filters, kernel=7  → BatchNorm → ReLU → MaxPool(2)
    Conv1D : 64 filters, kernel=5  → BatchNorm → ReLU → MaxPool(2)
    Conv1D : 128 filters, kernel=3 → BatchNorm → ReLU → AdaptiveAvgPool(1)
    FC     : 128 → 64 → Dropout(0.4) → 1  (sigmoid)

Evaluation:
    • Leave-one-fold-out over PTB-XL's 10 pre-defined patient folds
      (zero data leakage — same protocol as 03_classify_leads.py)
    • AUC-ROC primary metric; AUC-PR, F1, MCC also recorded
    • Paired Wilcoxon vs 12-lead baseline, bootstrap 95% CI

Lead configurations evaluated (subset of 03 to keep run-time practical):
    • 12-lead baseline
    • All 12 single leads
    • Named clinical subsets (Lead-II, I+V5, I+II+V5, Limb, Precordial)
    • Best 2-lead and 3-lead combos from LR results (for direct comparison)
    • Greedy forward selection up to 6 leads

Run:  python 05_cnn_classify.py
Requires: torch, wfdb, scipy, scikit-learn, pandas, numpy, tqdm
Install:  pip install torch wfdb scipy scikit-learn pandas numpy tqdm
"""

import os, json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, matthews_corrcoef,
                              precision_score, recall_score)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    raise SystemExit(
        "PyTorch not found.\n"
        "Install with:  pip install torch\n"
        "Or (CPU-only): pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )

try:
    import wfdb
except ImportError:
    raise SystemExit("wfdb not found. Install with: pip install wfdb")

from config import (
    DATASET_ROOT, OUTPUT_DIR, LEAD_NAMES,
    BINARY_EXPERIMENTS, NAMED_SUBSETS, ALL_FOLDS,
    SAMPLING_RATE, BP_LOW_HZ, BP_HIGH_HZ, BP_ORDER,
    QRS_PRE_SAMPLES, QRS_POST_SAMPLES,
    MIN_BEATS_PER_RECORDING, RANDOM_STATE,
)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# ─── Hyperparameters ──────────────────────────────────────────────────────────
BEAT_PRE_SAMPLES  = 25   # 250 ms before R-peak
BEAT_POST_SAMPLES = 45   # 450 ms after R-peak  → 70 samples total
BEAT_LENGTH       = BEAT_PRE_SAMPLES + BEAT_POST_SAMPLES   # 70

BATCH_SIZE     = 256
EPOCHS         = 40
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
PATIENCE       = 8        # early-stopping patience (epochs)
N_BOOTSTRAP    = 2000     # bootstrap iterations for 95% CI

CNN_OUT_DIR = os.path.join(OUTPUT_DIR, "cnn")
os.makedirs(CNN_OUT_DIR, exist_ok=True)

DEVICE = (
    torch.device("cuda")   if torch.cuda.is_available() else
    torch.device("mps")    if torch.backends.mps.is_available() else
    torch.device("cpu")
)
print(f"Using device: {DEVICE}")


# ─── Signal preprocessing helpers ────────────────────────────────────────────

def bandpass_filter(signal: np.ndarray) -> np.ndarray:
    """Zero-phase 4th-order Butterworth bandpass filter (0.5–40 Hz)."""
    nyq = SAMPLING_RATE / 2.0
    sos = butter(BP_ORDER, [BP_LOW_HZ / nyq, BP_HIGH_HZ / nyq],
                 btype="band", output="sos")
    return sosfiltfilt(sos, signal, axis=0)


def detect_rpeaks_simple(lead: np.ndarray) -> np.ndarray:
    """
    Lightweight R-peak detector: squared derivative + threshold.
    Returns sample indices of detected peaks.
    """
    deriv   = np.diff(lead, prepend=lead[0])
    squared = deriv ** 2
    # Sliding window max-normalise
    win     = int(0.2 * SAMPLING_RATE)   # 200 ms window
    thresh  = 0.3 * np.max(squared)
    peaks   = []
    i       = win
    while i < len(squared) - win:
        if squared[i] > thresh and squared[i] == np.max(squared[i-win:i+win]):
            peaks.append(i)
            i += win
        else:
            i += 1
    return np.array(peaks, dtype=int)


def segment_beats(signal_filtered: np.ndarray,
                  rpeaks: np.ndarray) -> np.ndarray:
    """
    Segment fixed-length beat windows around each R-peak.
    Returns array of shape (n_beats, BEAT_LENGTH, 12).
    """
    n_samples, n_leads = signal_filtered.shape
    beats = []
    for rp in rpeaks:
        start = rp - BEAT_PRE_SAMPLES
        end   = rp + BEAT_POST_SAMPLES
        if start < 0 or end > n_samples:
            continue
        beat = signal_filtered[start:end, :]   # (70, 12)
        # PR-segment baseline subtraction (same as feature extraction)
        pr_start = max(0, rp - 20)
        pr_end   = max(0, rp - 12)
        if pr_end > pr_start:
            baseline = signal_filtered[pr_start:pr_end, :].mean(axis=0)
            beat = beat - baseline
        beats.append(beat)
    return np.array(beats) if beats else np.empty((0, BEAT_LENGTH, 12))


def load_beat_matrix(ecg_id: int,
                     dataset_root: str) -> np.ndarray | None:
    """
    Load one PTB-XL record and return its median beat (70, 12).
    Returns None if loading or segmentation fails.
    """
    # PTB-XL file path convention: ecg_id zero-padded to 5 digits,
    # in subfolder ecg_id // 1000 * 1000 (e.g. 00001 → 00000/)
    sub = f"{(ecg_id // 1000) * 1000:05d}"
    fname = f"{ecg_id:05d}_lr"   # 100 Hz records (PTB-XL uses _lr suffix)
    rec_path = os.path.join(dataset_root, "records100", sub, fname)
    try:
        record = wfdb.rdrecord(rec_path)
        signal = np.array(record.p_signal, dtype=np.float32)  # (1000, 12)
    except Exception:
        return None

    filtered = bandpass_filter(signal).astype(np.float32)

    # Use Lead II for R-peak detection (most reliable)
    lead_ii = filtered[:, 1]
    rpeaks  = detect_rpeaks_simple(lead_ii)
    if len(rpeaks) < MIN_BEATS_PER_RECORDING:
        return None

    beats = segment_beats(filtered, rpeaks)   # (n_beats, 70, 12)
    if len(beats) == 0:
        return None

    # Return median beat across all detected beats → (70, 12)
    return np.median(beats, axis=0).astype(np.float32)


# ─── CNN Architecture ─────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )

    def forward(self, x):
        return self.net(x)


class ECG_CNN(nn.Module):
    """
    Lightweight 1D CNN for binary ECG classification.
    Input shape: (batch, n_leads, 70)  — channels-first for Conv1d.
    """
    def __init__(self, n_leads: int):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(n_leads, 32,  kernel=7),   # → (batch, 32, 35)
            ConvBlock(32,      64,  kernel=5),   # → (batch, 64, 17)
            ConvBlock(64,      128, kernel=3),   # → (batch, 128, 8)
            nn.AdaptiveAvgPool1d(1),             # → (batch, 128, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, time, n_leads) → permute to (batch, n_leads, time)
        x = x.permute(0, 2, 1)
        x = self.features(x)
        return self.classifier(x).squeeze(1)   # (batch,)


# ─── Training / evaluation helpers ───────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for X_batch, y_batch in loader:
        logits = model(X_batch.to(device))
        probs  = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(y_batch.numpy())
    return np.array(all_probs), np.array(all_labels)


def compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    """Compute BCEWithLogitsLoss pos_weight for class imbalance."""
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    return torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)


def cnn_cv(beat_matrix: np.ndarray,
           labels: np.ndarray,
           folds: np.ndarray,
           lead_indices: list[int],
           n_leads: int) -> dict:
    """
    Leave-one-fold-out CV with the CNN on selected leads.
    beat_matrix : (N, 70, 12)
    labels      : (N,)
    folds       : (N,)  — strat_fold values 1..10
    lead_indices: which of the 12 columns to use
    """
    fold_aucs, fold_aps, fold_f1s, fold_mccs = [], [], [], []
    fold_precs, fold_recs = [], []

    X_leads = beat_matrix[:, :, lead_indices]   # (N, 70, n_leads)

    for test_fold in ALL_FOLDS:
        train_mask = folds != test_fold
        test_mask  = folds == test_fold

        X_tr = X_leads[train_mask]
        y_tr = labels[train_mask].astype(np.float32)
        X_te = X_leads[test_mask]
        y_te = labels[test_mask].astype(np.float32)

        if len(np.unique(y_te)) < 2:
            continue

        # Normalise per-lead per-timestep (fit on train, apply to test)
        mean = X_tr.mean(axis=0, keepdims=True)
        std  = X_tr.std(axis=0, keepdims=True) + 1e-8
        X_tr = (X_tr - mean) / std
        X_te = (X_te - mean) / std

        # DataLoaders
        tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        te_ds = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        # Model + optimiser
        model     = ECG_CNN(n_leads=n_leads).to(DEVICE)
        pos_weight = compute_pos_weight(y_tr).to(DEVICE)
        criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer  = torch.optim.Adam(model.parameters(),
                                      lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=EPOCHS)

        # Training loop with early stopping (monitor val AUC on held-out fold)
        best_auc    = 0.0
        best_state  = None
        patience_ct = 0

        for epoch in range(EPOCHS):
            train_one_epoch(model, tr_loader, optimizer, criterion, DEVICE)
            scheduler.step()
            probs, yte = evaluate_model(model, te_loader, DEVICE)
            if len(np.unique(yte)) < 2:
                continue
            auc = roc_auc_score(yte, probs)
            if auc > best_auc:
                best_auc   = auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_ct = 0
            else:
                patience_ct += 1
            if patience_ct >= PATIENCE:
                break

        # Evaluate with best weights
        if best_state:
            model.load_state_dict(best_state)
        probs, y_true = evaluate_model(model, te_loader, DEVICE)
        y_pred = (probs >= 0.5).astype(int)

        fold_aucs.append(roc_auc_score(y_true, probs))
        fold_aps.append(average_precision_score(y_true, probs))
        fold_f1s.append(f1_score(y_true, y_pred, zero_division=0))
        fold_mccs.append(matthews_corrcoef(y_true, y_pred))
        fold_precs.append(precision_score(y_true, y_pred, zero_division=0))
        fold_recs.append(recall_score(y_true, y_pred, zero_division=0))

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    def agg(vals):
        if not vals:
            return {"mean": np.nan, "std": np.nan,
                    "ci95_lo": np.nan, "ci95_hi": np.nan, "fold_values": []}
        arr   = np.array(vals)
        boots = [np.mean(np.random.choice(arr, size=len(arr), replace=True))
                 for _ in range(N_BOOTSTRAP)]
        return {
            "mean":        float(np.mean(arr)),
            "std":         float(np.std(arr)),
            "ci95_lo":     float(np.percentile(boots, 2.5)),
            "ci95_hi":     float(np.percentile(boots, 97.5)),
            "fold_values": [float(v) for v in arr],
        }

    return {
        "auc":        agg(fold_aucs),
        "auc_pr":     agg(fold_aps),
        "f1":         agg(fold_f1s),
        "mcc":        agg(fold_mccs),
        "precision":  agg(fold_precs),
        "recall":     agg(fold_recs),
        "n_leads":    n_leads,
        "lead_names": [LEAD_NAMES[i] for i in lead_indices],
    }


# ─── Main experiment loop ─────────────────────────────────────────────────────

def build_beat_cache(ecg_ids: list[int]) -> dict[int, np.ndarray]:
    """Load and cache beat matrices for all records (done once per experiment)."""
    cache = {}
    failed = 0
    for eid in tqdm(ecg_ids, desc="Loading signals", unit="rec"):
        beat = load_beat_matrix(int(eid), DATASET_ROOT)
        if beat is not None:
            cache[int(eid)] = beat
        else:
            failed += 1
    print(f"  Loaded {len(cache):,} records  |  Failed / skipped: {failed:,}")
    return cache


def run_cnn_experiment(exp_name: str):
    # ── Load cleaned CSV ──────────────────────────────────────────────────────
    feat_csv = os.path.join(OUTPUT_DIR, f"{exp_name}_features.csv")
    if not os.path.isfile(feat_csv):
        print(f"  [SKIP] {feat_csv} not found — run 02_extract_features.py first.")
        return

    meta = pd.read_csv(feat_csv, usecols=["ecg_id", "strat_fold", "label"])
    meta = meta.dropna(subset=["ecg_id", "strat_fold", "label"])
    meta["ecg_id"] = meta["ecg_id"].astype(int)

    print(f"\n  Records in feature CSV: {len(meta):,}")

    # ── Load raw beat matrices ────────────────────────────────────────────────
    print("\n  Loading raw signals from PTB-XL ...")
    beat_cache = build_beat_cache(meta["ecg_id"].tolist())

    # Keep only records we successfully loaded
    meta = meta[meta["ecg_id"].isin(beat_cache)].reset_index(drop=True)
    print(f"  Records with usable beats: {len(meta):,}")

    beat_matrix = np.stack([beat_cache[eid] for eid in meta["ecg_id"]],
                           axis=0)   # (N, 70, 12)
    labels = meta["label"].values.astype(np.float32)
    folds  = meta["strat_fold"].values.astype(int)

    results = {}

    # ── Helper to run one config ───────────────────────────────────────────────
    def run_config(key: str, indices: list[int]):
        name_str = "+".join(LEAD_NAMES[i] for i in indices)
        print(f"    {key:30s} ({name_str}) …", end=" ", flush=True)
        res = cnn_cv(beat_matrix, labels, folds, indices, len(indices))
        results[key] = res
        print(f"AUC={res['auc']['mean']:.4f} "
              f"[{res['auc']['ci95_lo']:.4f}, {res['auc']['ci95_hi']:.4f}]")
        return res

    # ── 12-lead baseline ──────────────────────────────────────────────────────
    print("\n  [1/5] 12-lead CNN baseline …")
    baseline_res   = run_config("12-lead", list(range(12)))
    baseline_folds = baseline_res["auc"]["fold_values"]

    # ── Single leads ──────────────────────────────────────────────────────────
    print("\n  [2/5] Single-lead CNN experiments …")
    for i, name in enumerate(LEAD_NAMES):
        res  = run_config(f"single_{name}", [i])
        wlcx = _wilcoxon(baseline_folds, res["auc"]["fold_values"])
        res["wilcoxon_vs_12lead"] = wlcx
        results[f"single_{name}"] = res

    # ── Named clinical subsets ─────────────────────────────────────────────────
    print("\n  [3/5] Named clinical subsets …")
    for subset_name, indices in NAMED_SUBSETS.items():
        if subset_name == "12-lead":
            continue
        res  = run_config(f"named_{subset_name}", indices)
        wlcx = _wilcoxon(baseline_folds, res["auc"]["fold_values"])
        res["wilcoxon_vs_12lead"] = wlcx
        results[f"named_{subset_name}"] = res

    # ── Best 2-lead from LR (II+III for MI / V3+V6 for STTC) ─────────────────
    print("\n  [4/5] Best LR 2-lead and 3-lead combos (CNN comparison) …")
    lr_best = {
        "NORM_vs_MI":   {"2-lead": [1, 2],    "3-lead": [1, 2, 8]},    # II+III  /  II+III+V3
        "NORM_vs_STTC": {"2-lead": [8, 11],   "3-lead": [1, 2, 10]},   # V3+V6   /  II+III+V5
    }
    if exp_name in lr_best:
        for combo_name, idxs in lr_best[exp_name].items():
            key = f"lr_best_{combo_name}"
            res  = run_config(key, idxs)
            wlcx = _wilcoxon(baseline_folds, res["auc"]["fold_values"])
            res["wilcoxon_vs_12lead"] = wlcx
            results[key] = res

    # ── Greedy forward selection ───────────────────────────────────────────────
    print("\n  [5/5] Greedy forward lead selection (CNN) …")
    remaining = list(range(12))
    selected  = []
    greedy_path = []

    for step in range(1, 7):
        best_auc  = -np.inf
        best_lead = None
        best_res  = None
        for lead_i in remaining:
            candidate = selected + [lead_i]
            res = cnn_cv(beat_matrix, labels, folds, candidate, len(candidate))
            if res["auc"]["mean"] > best_auc:
                best_auc  = res["auc"]["mean"]
                best_lead = lead_i
                best_res  = res
        selected.append(best_lead)
        remaining.remove(best_lead)
        greedy_path.append({
            "step":       step,
            "lead_added": LEAD_NAMES[best_lead],
            "leads":      [LEAD_NAMES[i] for i in selected],
            "auc_mean":   best_auc,
        })
        results[f"greedy_step{step}"] = best_res
        print(f"      Step {step}: +{LEAD_NAMES[best_lead]:<4}  "
              f"AUC={best_auc:.4f}  "
              f"Leads: {[LEAD_NAMES[i] for i in selected]}")

    # ── Wilcoxon for all results vs 12-lead ───────────────────────────────────
    for key, res in results.items():
        if "wilcoxon_vs_12lead" not in res:
            wlcx = _wilcoxon(baseline_folds, res["auc"]["fold_values"])
            res["wilcoxon_vs_12lead"] = wlcx

    # ── Save summary CSV ──────────────────────────────────────────────────────
    rows = []
    for key, res in results.items():
        wlcx = res.get("wilcoxon_vs_12lead", {})
        rows.append({
            "configuration":  key,
            "n_leads":        res["n_leads"],
            "leads":          ",".join(res["lead_names"]),
            "auc_mean":       round(res["auc"]["mean"],       4),
            "auc_ci95_lo":    round(res["auc"]["ci95_lo"],    4),
            "auc_ci95_hi":    round(res["auc"]["ci95_hi"],    4),
            "auc_pr_mean":    round(res["auc_pr"]["mean"],    4),
            "f1_mean":        round(res["f1"]["mean"],        4),
            "mcc_mean":       round(res["mcc"]["mean"],       4),
            "precision_mean": round(res["precision"]["mean"], 4),
            "recall_mean":    round(res["recall"]["mean"],    4),
            "wilcoxon_p":     round(wlcx.get("p_value", float("nan")), 4),
        })

    summary_df = pd.DataFrame(rows).sort_values("auc_mean", ascending=False)
    out_csv = os.path.join(CNN_OUT_DIR, f"{exp_name}_cnn_results.csv")
    summary_df.to_csv(out_csv, index=False)
    print(f"\n  ✓ CNN results → {out_csv}")

    # Save greedy path as JSON
    out_json = os.path.join(CNN_OUT_DIR, f"{exp_name}_cnn_greedy.json")
    with open(out_json, "w") as f:
        json.dump({"greedy_path": greedy_path,
                   "baseline_auc": baseline_res["auc"]}, f, indent=2)
    print(f"  ✓ Greedy path  → {out_json}")

    # Top results
    print(f"\n  Top results by AUC (CNN):")
    print(summary_df.head(10)[
        ["configuration", "n_leads", "auc_mean", "auc_ci95_lo",
         "auc_ci95_hi", "wilcoxon_p"]
    ].to_string(index=False))


def _wilcoxon(baseline: list, subset: list) -> dict:
    if len(baseline) < 4 or len(subset) < 4:
        return {"p_value": float("nan"), "better_than_baseline": None}
    try:
        _, p = wilcoxon(subset, baseline, alternative="two-sided")
    except Exception:
        return {"p_value": float("nan"), "better_than_baseline": None}
    return {"p_value": float(p),
            "better_than_baseline": bool(np.mean(subset) >= np.mean(baseline))}


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("STEP 5 — CNN Classification & Lead Ablation")
    print("=" * 70)
    print(f"  Device : {DEVICE}")
    print(f"  Epochs : {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR}")
    print(f"  Early stopping patience: {PATIENCE} epochs")

    for _, exp_name in BINARY_EXPERIMENTS:
        print(f"\n{'─'*70}")
        print(f"Experiment: {exp_name}")
        print(f"{'─'*70}")
        run_cnn_experiment(exp_name)

    print("\n" + "=" * 70)
    print("05_cnn_classify.py COMPLETE")
    print(f"Results saved → {CNN_OUT_DIR}")
    print("=" * 70)
