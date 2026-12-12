"""
config.py — Central configuration for the ECG Lead Ablation Study.
All paths and hyperparameters live here so nothing is hard-coded downstream.
"""
import os

# ─── Dataset ──────────────────────────────────────────────────────────────────
# Path to the PTB-XL root (the folder that contains ptbxl_database.csv).
# Set the PTBXL_ROOT environment variable, or place the dataset in ./data/ptb-xl
DATASET_ROOT = os.environ.get(
    "PTBXL_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ptb-xl"),
)

# Outputs directory (created automatically if absent)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

# ─── Signal ───────────────────────────────────────────────────────────────────
SAMPLING_RATE   = 100          # Hz  (records100 folder)
SIGNAL_LENGTH   = 1000         # samples per recording (10 s × 100 Hz)
N_LEADS         = 12
LEAD_NAMES      = ["I", "II", "III", "aVR", "aVL", "aVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]

# Butterworth bandpass filter
BP_LOW_HZ  = 0.5
BP_HIGH_HZ = 40.0
BP_ORDER   = 4

# ─── R-peak / beat timing (all in samples at 100 Hz) ─────────────────────────
QRS_PRE_SAMPLES   = 5   # samples before R-peak for QRS onset estimate
QRS_POST_SAMPLES  = 8   # samples after R-peak for J-point estimate
ST_OFFSET_SAMPLES = 6   # J-point + 60 ms → ST measurement point
ST_WIN_SAMPLES    = 8   # J+60 ms .. J+140 ms for slope fit
T_START_SAMPLES   = 15  # R + 150 ms
T_END_SAMPLES     = 35  # R + 350 ms
PR_PRE_SAMPLES    = 20  # R − 200 ms  ┐ PR-segment baseline window
PR_POST_SAMPLES   = 12  # R − 120 ms  ┘

MIN_BEATS_PER_RECORDING = 4   # discard recording if fewer usable beats

# ─── Labels ───────────────────────────────────────────────────────────────────
# PTB-XL diagnostic superclass mapping from scp_statements.csv
SUPERCLASS_MAP = {
    "NORM": 0, "MI": 1, "STTC": 2, "CD": 3, "HYP": 4
}

# Binary experiments: (positive_class, label_string)
BINARY_EXPERIMENTS = [
    ("MI", "NORM_vs_MI"),     # study scope: NORM vs MI
]

# Minimum aggregate label confidence (%) to accept a superclass assignment
LABEL_CONFIDENCE_THRESHOLD = 100   # use only records where cardiologists agree

# ─── Cross-validation ─────────────────────────────────────────────────────────
# PTB-XL provides strat_fold 1-10.
# Recommended split: train=1-8, val=9, test=10.
# For CV we do leave-one-fold-out over all 10 folds (gives 10 AUC estimates
# per configuration → enables paired Wilcoxon tests).
TRAIN_FOLDS = list(range(1, 9))    # folds used in inner training
VAL_FOLD    = 9
TEST_FOLD   = 10
ALL_FOLDS   = list(range(1, 11))

# ─── Classification ───────────────────────────────────────────────────────────
RANDOM_STATE   = 42
CLASS_WEIGHT   = "balanced"        # handles NORM >> MI imbalance
MAX_ITER       = 2000
C_LOGISTIC     = 1.0

# ─── Lead selection ───────────────────────────────────────────────────────────
# Named subsets always evaluated
NAMED_SUBSETS = {
    "12-lead":        list(range(12)),
    "Lead-II":        [1],
    "Lead-I+V5":      [0, 4],
    "I+II+V5":        [0, 1, 4],
    "Limb (I-aVF)":   [0, 1, 2, 3, 4, 5],
    "Precordial":     [6, 7, 8, 9, 10, 11],
}

# Greedy forward selection: max leads to add
MAX_GREEDY_LEADS = 6
