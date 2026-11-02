"""
Inference script for Smartphone PPG Heart Rate Estimation
MPA-PRM Biosignals Project
Interface: python predict.py --data <folder> --out predictions.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

FS = 40.0
MIN_HR_BPM = 42.0
MAX_HR_BPM = 210.0
CONF_THRESHOLD = 0.600  # Calibrated on training set via subject-wise GroupKFold


def bandpass_filter(signal: np.ndarray, lowcut: float = 0.7, highcut: float = 3.5, order: int = 3) -> np.ndarray:
    nyq = 0.5 * FS
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)


def estimate(raw_signal: np.ndarray, *args, **kwargs):
    if len(raw_signal) < 100 or np.all(np.isnan(raw_signal)):
        return ""

    signal = pd.Series(raw_signal).interpolate().bfill().ffill().values
    if np.std(signal) < 1e-4:
        return ""

    try:
        filtered = bandpass_filter(signal)
    except Exception:
        return ""

    n = len(filtered)
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    fft_vals = np.abs(np.fft.rfft(filtered - np.mean(filtered), n=n_fft))

    valid_band = (freqs >= (MIN_HR_BPM / 60.0)) & (freqs <= (MAX_HR_BPM / 60.0))
    band_freqs = freqs[valid_band]
    band_fft = fft_vals[valid_band]

    if len(band_fft) == 0 or np.sum(band_fft) == 0:
        return ""

    peak_idx = np.argmax(band_fft)
    best_freq = band_freqs[peak_idx]
    hr_fft = best_freq * 60.0

    # Prominence ratio
    peak_power = band_fft[peak_idx] ** 2
    total_band_power = np.sum(band_fft ** 2) + 1e-8
    snr_ratio = peak_power / total_band_power

    # Autocorrelation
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

    hr_diff = abs(hr_fft - hr_autocorr)
    agreement_score = np.exp(- (hr_diff ** 2) / (2.0 * (4.0 ** 2)))

    confidence = float(np.clip(0.5 * snr_ratio * 4.0 + 0.3 * np.clip(corr_peak_val, 0, 1) + 0.2 * agreement_score, 0.0, 1.0))

    if confidence < CONF_THRESHOLD:
        # Request new measurement (empty value)
        return ""

    consensus_hr = 0.7 * hr_fft + 0.3 * hr_autocorr
    return f"{consensus_hr:.1f}"

estimate_hr_single_record = estimate

def main():
    parser = argparse.ArgumentParser(description="Predict Heart Rate from PPG signals.")
    parser.add_argument("--data", required=True, help="Path to input data folder containing info.csv and signals/")
    parser.add_argument("--out", required=True, help="Path to output predictions CSV file")
    args = parser.parse_args()

    info_path = os.path.join(args.data, "info.csv")
    signals_dir = os.path.join(args.data, "signals")

    if not os.path.exists(info_path):
        raise FileNotFoundError(f"Missing info.csv in {args.data}")

    info_df = pd.read_csv(info_path)
    records = []

    for _, row in info_df.iterrows():
        rec_id = str(row["record_id"])
        sig_file = os.path.join(signals_dir, f"{rec_id}.csv")
        
        if not os.path.exists(sig_file):
            records.append({"record_id": rec_id, "hr": ""})
            continue

        raw = pd.read_csv(sig_file)["ppg"].values
        pred_hr_str = estimate_hr_single_record(raw)
        records.append({"record_id": rec_id, "hr": pred_hr_str})

    out_df = pd.DataFrame(records)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Predictions saved to {args.out} ({len(out_df)} rows processed)")


if __name__ == "__main__":
    main()
