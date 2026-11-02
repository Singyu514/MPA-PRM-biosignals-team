"""
Heart Rate Estimation & Signal Quality Assessment from Smartphone PPG
MPA-PRM Biosignals Project
Evaluated under Net Benefit Metric: NB = (TP/N) - 2 * (FP/N)
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.model_selection import GroupKFold

FS = 40.0               # Sampling frequency (Hz)
DURATION_S = 9.5        # Duration in seconds
N_SAMPLES = 380         # Expected samples per recording
MIN_HR_BPM = 42.0       # Minimum physiological HR (BPM)
MAX_HR_BPM = 210.0      # Maximum physiological HR (BPM)
TOLERANCE_BPM = 5.0     # Metric tolerance for TP (+/- 5 bpm)


def bandpass_filter(signal: np.ndarray, lowcut: float = 0.7, highcut: float = 3.5, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (0.7 Hz - 3.5 Hz equivalent to 42 - 210 bpm)."""
    nyq = 0.5 * FS
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)


def estimate_hr_and_sqi(raw_signal: np.ndarray):
    """
    Dual-method estimator:
    1. Zero-padded FFT peak detection.
    2. Time-domain normalized autocorrelation peak detection.
    3. Signal Quality Index (SQI) based on spectral peak dominance and inter-method agreement.
    """
    if len(raw_signal) < 100 or np.all(np.isnan(raw_signal)):
        return np.nan, 0.0

    # Clean missing values if any
    signal = pd.Series(raw_signal).interpolate().bfill().ffill().values
    
    # Check for flatline or sensor saturation (variance near 0)
    std_val = np.std(signal)
    if std_val < 1e-4:
        return np.nan, 0.0

    # Filter
    try:
        filtered = bandpass_filter(signal)
    except Exception:
        return np.nan, 0.0

    n = len(filtered)
    # Zero-padding for fine frequency resolution (0.1 Hz / 6 bpm steps)
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    fft_vals = np.abs(np.fft.rfft(filtered - np.mean(filtered), n=n_fft))

    # Mask physiological HR band
    valid_band = (freqs >= (MIN_HR_BPM / 60.0)) & (freqs <= (MAX_HR_BPM / 60.0))
    band_freqs = freqs[valid_band]
    band_fft = fft_vals[valid_band]

    if len(band_fft) == 0 or np.sum(band_fft) == 0:
        return np.nan, 0.0

    peak_idx = np.argmax(band_fft)
    best_freq = band_freqs[peak_idx]
    hr_fft = best_freq * 60.0

    # Spectral Peak Prominence Ratio (SQI Component 1)
    peak_power = band_fft[peak_idx] ** 2
    total_band_power = np.sum(band_fft ** 2) + 1e-8
    snr_ratio = peak_power / total_band_power

    # Autocorrelation (Method 2)
    norm_sig = (filtered - np.mean(filtered)) / (np.std(filtered) + 1e-8)
    corr = np.correlate(norm_sig, norm_sig, mode='full')[n - 1:]
    corr = corr / (corr[0] + 1e-8)

    min_lag = int(FS * 60.0 / MAX_HR_BPM)
    max_lag = int(FS * 60.0 / MIN_HR_BPM)

    if max_lag < len(corr):
        search_corr = corr[min_lag:max_lag + 1]
        best_lag = min_lag + np.argmax(search_corr)
        hr_autocorr = (60.0 * FS) / best_lag
        corr_peak_val = np.max(search_corr)
    else:
        hr_autocorr = hr_fft
        corr_peak_val = 0.0

    # Agreement between FFT and Autocorrelation (SQI Component 2)
    hr_diff = abs(hr_fft - hr_autocorr)
    agreement_score = np.exp(- (hr_diff ** 2) / (2.0 * (4.0 ** 2)))

    # Combined Confidence / SQI in [0, 1]
    confidence = float(np.clip(0.5 * snr_ratio * 4.0 + 0.3 * np.clip(corr_peak_val, 0, 1) + 0.2 * agreement_score, 0.0, 1.0))
    
    # Weighted consensus HR
    estimated_hr = float(0.7 * hr_fft + 0.3 * hr_autocorr)
    return estimated_hr, confidence


def compute_net_benefit(y_true, y_pred, y_conf, threshold):
    """
    Computes Net Benefit:
    NB = (TP / N) - 2 * (FP / N)
    Reject (empty) -> score 0
    Correct (|err| <= 5) -> +1
    Wrong (|err| > 5) -> -2
    """
    n = len(y_true)
    tp = 0
    fp = 0
    fn = 0
    accepted = 0

    for true_hr, pred_hr, conf in zip(y_true, y_pred, y_conf):
        if np.isnan(pred_hr) or conf < threshold:
            # Rejection requested (Score 0)
            if not np.isnan(true_hr):
                fn += 1
            continue
        
        accepted += 1
        if abs(pred_hr - true_hr) <= TOLERANCE_BPM:
            tp += 1
        else:
            fp += 1

    net_benefit = (tp - 2 * fp) / n if n > 0 else 0.0
    return net_benefit, tp, fp, accepted


def main():
    data_dir = "data"
    signals_dir = os.path.join(data_dir, "signals")
    annot_path = os.path.join(data_dir, "annotations.csv")
    info_path = os.path.join(data_dir, "info.csv")

    print("[1/4] Loading dataset records...")
    annot_df = pd.read_csv(annot_path)
    info_df = pd.read_csv(info_path)
    df = pd.merge(annot_df, info_df, on="record_id", how="inner")
    print(f"Loaded {len(df)} records across {df['subject_id'].nunique()} unique subjects.")

    print("[2/4] Processing PPG signals & computing estimates + SQI...")
    y_true = []
    y_pred = []
    y_conf = []
    baseline_pred = []
    subject_ids = []

    for _, row in df.iterrows():
        rec_id = row["record_id"]
        true_hr = row["hr"]
        sig_file = os.path.join(signals_dir, f"{rec_id}.csv")
        
        if not os.path.exists(sig_file):
            continue

        raw = pd.read_csv(sig_file)["ppg"].values
        hr_est, conf = estimate_hr_and_sqi(raw)

        # Baseline: raw FFT without SQI filter
        y_true.append(true_hr)
        y_pred.append(hr_est)
        y_conf.append(conf)
        baseline_pred.append(hr_est)
        subject_ids.append(row["subject_id"])

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_conf = np.array(y_conf)
    baseline_pred = np.array(baseline_pred)
    subject_ids = np.array(subject_ids)

    # 1. Baseline Evaluation (No rejection: always predict)
    base_tp = np.sum(np.abs(baseline_pred - y_true) <= TOLERANCE_BPM)
    base_fp = len(y_true) - base_tp
    base_nb = (base_tp - 2 * base_fp) / len(y_true)
    print("\n--- BASELINE RESULTS (No rejection, always predict) ---")
    print(f"Total: {len(y_true)} | TP: {base_tp} | FP: {base_fp}")
    print(f"Baseline Net Benefit: {base_nb * 100:.2f}%\n")

    # 2. Subject-wise GroupKFold Cross-Validation
    print("[3/4] Performing 5-fold GroupKFold CV on Subject IDs...")
    gkf = GroupKFold(n_splits=5)
    threshold_candidates = np.linspace(0.1, 0.9, 81)
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(y_true, groups=subject_ids), 1):
        # Find best threshold on training folds
        best_t = 0.5
        best_train_nb = -999.0
        for t in threshold_candidates:
            nb, _, _, _ = compute_net_benefit(y_true[train_idx], y_pred[train_idx], y_conf[train_idx], t)
            if nb > best_train_nb:
                best_train_nb = nb
                best_t = t

        # Evaluate on validation fold
        val_nb, val_tp, val_fp, val_acc = compute_net_benefit(y_true[val_idx], y_pred[val_idx], y_conf[val_idx], best_t)
        fold_scores.append({
            "fold": fold,
            "threshold": best_t,
            "val_nb": val_nb,
            "val_tp": val_tp,
            "val_fp": val_fp,
            "accepted": val_acc,
            "total": len(val_idx)
        })
        print(f"Fold {fold} - Optimal Threshold: {best_t:.3f} | Val Net Benefit: {val_nb * 100:.2f}% (TP={val_tp}, FP={val_fp}, Rej={len(val_idx) - val_acc})")

    mean_nb = np.mean([f["val_nb"] for f in fold_scores])
    std_nb = np.std([f["val_nb"] for f in fold_scores])
    print(f"\nCross-Validation Mean Net Benefit: {mean_nb * 100:.2f}% (+/- {std_nb * 100:.2f}%)")

    # 3. Overall Calibration for deployment
    best_global_t = 0.5
    best_global_nb = -999.0
    for t in threshold_candidates:
        nb, _, _, _ = compute_net_benefit(y_true, y_pred, y_conf, t)
        if nb > best_global_nb:
            best_global_nb = nb
            best_global_t = t

    _, final_tp, final_fp, final_acc = compute_net_benefit(y_true, y_pred, y_conf, best_global_t)
    print("\n--- FINAL OPTIMIZED MODEL CONFIGURATION ---")
    print(f"Optimal Confidence Threshold: {best_global_t:.3f}")
    print(f"Full Dataset Net Benefit: {best_global_nb * 100:.2f}% (TP={final_tp}, FP={final_fp}, Coverage={final_acc/len(y_true)*100:.1f}%)")

    # Save model hyperparameters for predict.py
    os.makedirs("model", exist_ok=True)
    config = {
        "confidence_threshold": float(best_global_t),
        "fs": FS,
        "cv_mean_net_benefit": float(mean_nb),
        "cv_std_net_benefit": float(std_nb),
        "baseline_net_benefit": float(base_nb)
    }
    with open("model/config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("Configuration exported to model/config.json.")


if __name__ == "__main__":
    main()
