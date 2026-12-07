import ast
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
import scipy
from pathlib import Path


DATA_PATH = Path("/Users/yeohoon/Projects/EKGReaderModel/data")
FS = 100
RHYTHM_LEAD = 1 # LeadII is used for R peak and rhythm detection
FEATURE_CACHE = Path("ptbxl_features.parquet")
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Loading Metadata
def load_metadata():
    metadata = pd.read_csv(DATA_PATH / "ptbxl_database.csv", index_col="ecg_id")
    metadata["scp_codes"] = metadata["scp_codes"].apply(ast.literal_eval)

    statements = pd.read_csv(DATA_PATH / "scp_statements.csv", index_col=0)
    statements = statements[statements["diagnostic"] == 1]

    def to_superclasses(codes):
        found = {statements.loc[c, "diagnostic_class"] for c in codes if c in statements.index}
        return list(found)

    metadata["superclasses"] = metadata["scp_codes"].apply(to_superclasses)
    for c in SUPERCLASSES:
        metadata[c] = metadata["superclasses"].apply(lambda s: int(c in s))

    # Drop records with no diagnostic label
    return metadata[metadata["superclasses"].str.len() > 0]

# Preprocessing Signal
def preprocess_signal(sig, fs):
    # Butterworth Filter Setup
    butter_filter = scipy.signal.butter(
        4,
        [0.5,40],
        "band",
        fs = FS,
        output = "sos"
    )
    
    out = np.zeros_like(sig, dtype=float)
    for i in range(sig.shape[1]):
        out[:, i] = scipy.signal.sosfiltfilt(butter_filter, sig[:, i], axis = 0)
    return out

# Extracting statistical features
def _stats(x, prefix):
    return {
        f"{prefix}_mean": np.mean(x),
        f"{prefix}_std": np.std(x),
        f"{prefix}_skew": scipy.stats.skew(x),
        f"{prefix}_kurt": scipy.stats.kurtosis(x),
        f"{prefix}_ptp": np.ptp(x),
    }

# Wave signal feature extraction
def extract_features(sig, fs):
    feats = {}

    # Statistics
    for i, name in enumerate(LEAD_NAMES):
        feats.update(_stats(sig[:, i], name))

    # R peaks from Lead II
    try:
        _, info = nk.ecg_peaks(sig[:, RHYTHM_LEAD], sampling_rate=fs)
        r_peaks = np.asarray(info["ECG_R_Peaks"])
    except Exception:
        r_peaks = np.array([])

    feats["n_beats"] = len(r_peaks)

    if len(r_peaks) >= 3:
        rr = np.diff(r_peaks) / fs * 1000
        feats["hr_mean"] = 60000.0 / rr.mean()
        feats["rr_mean"] = rr.mean()
        feats["rr_std"] = rr.std()
        feats["rr_rmssd"] = np.sqrt(np.mean(np.diff(rr) ** 2))
        feats["rr_pnn50"] = np.mean(np.abs(np.diff(rr)) > 50)
        feats["rr_cv"] = rr.std() / rr.mean()

        # R amplitude per lead at the detected peaks
        for i, name in enumerate(LEAD_NAMES):
            amps = sig[r_peaks, i]
            feats[f"{name}_r_amp_mean"] = amps.mean()
            feats[f"{name}_r_amp_std"] = amps.std()
    else:
        for k in ["hr_mean", "rr_mean", "rr_std", "rr_rmssd", "rr_pnn50", "rr_cv"]:
            feats[k] = np.nan
        for name in LEAD_NAMES:
            feats[f"{name}_r_amp_mean"] = np.nan
            feats[f"{name}_r_amp_std"] = np.nan

    return feats