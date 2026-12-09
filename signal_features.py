import numpy as np
import neurokit2 as nk

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

TIMING_KEYS = [
    "pr_interval", "p_duration", "qrs_duration", "qt_interval", "qtc_bazett",
    "st_segment", "t_duration", "pr_segment",
]
AMP_KEYS = ["p_amp", "q_amp", "s_amp", "t_amp", "st_level"]


def feature_names():
    names = [f"{k}_med" for k in TIMING_KEYS]
    names += ["qrs_duration_std", "qt_interval_std", "pr_interval_std"]
    names += [f"{lead}_{k}" for lead in LEAD_NAMES for k in AMP_KEYS]
    names += ["delin_frac_complete"]
    return names


def _nan_features():
    return {k: np.nan for k in feature_names()}


def _med(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else np.nan


def _std(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.std(x)) if len(x) > 1 else np.nan


def _points(waves, key, n_beats):
    """Fiducial point sample indices as a float array of length n_beats (NaN = not found)."""
    arr = np.array(waves.get(key, [np.nan] * n_beats), dtype=float)
    if len(arr) != n_beats:  # be safe if neurokit returns a different length
        out = np.full(n_beats, np.nan)
        out[: min(n_beats, len(arr))] = arr[: min(n_beats, len(arr))]
        return out
    return arr


def _interval_ms(start, end, fs, lo=0.0, hi=1500.0):
    """Per-beat duration in ms; NaN where a point is missing, out of order,
    or outside a physiologically plausible range (lo, hi) in ms."""
    d = (end - start) / fs * 1000.0
    d[(d <= lo) | (d > hi)] = np.nan
    return d


def _amp(sig_lead, idx, baseline):
    """Amplitude (relative to baseline) at sample positions idx; NaN where idx missing."""
    out = np.full(len(idx), np.nan)
    ok = ~np.isnan(idx) & ~np.isnan(baseline)
    ii = idx[ok].astype(int)
    ii = np.clip(ii, 0, len(sig_lead) - 1)
    out[ok] = sig_lead[ii] - baseline[ok]
    return out


def delineation_features(sig, fs, r_peaks, rhythm_lead=1):
    """
    sig: preprocessed array (n_samples, 12); r_peaks: sample indices from the rhythm lead.
    Returns a dict with the same keys every time (NaN where something could not be measured).
    """
    feats = _nan_features()
    r_peaks = np.asarray(r_peaks, dtype=int)
    n = len(r_peaks)
    if n < 3:
        return feats

    try:
        _, waves = nk.ecg_delineate(
            sig[:, rhythm_lead], r_peaks, sampling_rate=fs, method="dwt", show=False
        )
    except Exception:
        return feats

    p_on = _points(waves, "ECG_P_Onsets", n)
    p_pk = _points(waves, "ECG_P_Peaks", n)
    p_off = _points(waves, "ECG_P_Offsets", n)
    q_pk = _points(waves, "ECG_Q_Peaks", n)
    r_on = _points(waves, "ECG_R_Onsets", n)
    r_off = _points(waves, "ECG_R_Offsets", n)
    s_pk = _points(waves, "ECG_S_Peaks", n)
    t_on = _points(waves, "ECG_T_Onsets", n)
    t_pk = _points(waves, "ECG_T_Peaks", n)
    t_off = _points(waves, "ECG_T_Offsets", n)

    # ---- intervals (ms), one value per beat, summarised by the median ----
    pr = _interval_ms(p_on, r_on, fs, 60, 400)          # P onset -> QRS onset
    p_dur = _interval_ms(p_on, p_off, fs, 30, 200)
    qrs = _interval_ms(r_on, r_off, fs, 40, 250)
    qt = _interval_ms(r_on, t_off, fs, 200, 700)        # QRS onset -> T offset
    st_seg = _interval_ms(r_off, t_on, fs, 0, 400)
    t_dur = _interval_ms(t_on, t_off, fs, 60, 400)
    pr_seg = _interval_ms(p_off, r_on, fs, 0, 300)

    rr_sec = np.median(np.diff(r_peaks)) / fs
    qtc = qt / np.sqrt(rr_sec)                 # Bazett correction

    feats["pr_interval_med"] = _med(pr)
    feats["p_duration_med"] = _med(p_dur)
    feats["qrs_duration_med"] = _med(qrs)
    feats["qt_interval_med"] = _med(qt)
    feats["qtc_bazett_med"] = _med(qtc)
    feats["st_segment_med"] = _med(st_seg)
    feats["t_duration_med"] = _med(t_dur)
    feats["pr_segment_med"] = _med(pr_seg)
    feats["qrs_duration_std"] = _std(qrs)
    feats["qt_interval_std"] = _std(qt)
    feats["pr_interval_std"] = _std(pr)

    # fraction of beats where the main points were all found
    complete = ~np.isnan(np.column_stack([p_on, r_on, r_off, t_off]))
    feats["delin_frac_complete"] = float(complete.all(axis=1).mean())

    # ---- amplitudes in every lead at the lead-II fiducial points ----
    st_idx = r_off + round(0.06 * fs)          # ST level measured 60 ms after the J point
    for i, lead in enumerate(LEAD_NAMES):
        x = sig[:, i]
        # isoelectric baseline: signal at QRS onset (end of the PR segment)
        baseline = _amp(x, r_on, np.zeros(n))
        feats[f"{lead}_p_amp"] = _med(_amp(x, p_pk, baseline))
        feats[f"{lead}_q_amp"] = _med(_amp(x, q_pk, baseline))
        feats[f"{lead}_s_amp"] = _med(_amp(x, s_pk, baseline))
        feats[f"{lead}_t_amp"] = _med(_amp(x, t_pk, baseline))
        feats[f"{lead}_st_level"] = _med(_amp(x, st_idx, baseline))

    return feats
