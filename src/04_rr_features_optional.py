"""
04_rr_features_optional.py  —  OPTIONAL ADD-ON (not part of the core results) (Group 1 + RR-irregularity features)

What it does
------------
1. Reads lead II from each denoised 10-s ECG (500 Hz) in data/ECGDataDenoised/.
2. Detects R-peaks with NeuroKit2 (a published, well-tested detector).
3. Turns the variable number of RR intervals into a FIXED set of features
   (same idea as Zheng et al.: summarize per-beat values with statistics).
   Feature choice follows Kennedy et al. 2016 (ref. 3 in Zheng et al.),
   who separated AFIB from SR with CV, RMSSD and MAD of RR intervals.
4. Sanity check: compares our detected beat count with the ECG machine's
   QRSCount column from Diagnostics.xlsx.
5. Saves results/rr_features.csv (one row per patient, keyed by FileName)
   and results/rr_peak_check.png (lead II + detected peaks, one per rhythm group).

Run (from the project folder):
    pip install neurokit2
    python src/04_rr_features_optional.py --data_dir data
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd

FS = 500  # sampling rate (Hz)

# 11 labelled rhythms -> 4 groups (Zheng et al. 2020). Used only to pick plot examples here.
RHYTHM_TO_GROUP = {
    "SB": "SB",
    "AFIB": "AFIB", "AF": "AFIB",
    "ST": "GSVT", "SVT": "GSVT", "AT": "GSVT", "AVNRT": "GSVT", "AVRT": "GSVT", "SAAWR": "GSVT",
    "SR": "SR", "SA": "SR",
}

FEATURE_NAMES = ["rr_n_peaks", "rr_mean_ms", "rr_sd_ms", "rr_rmssd_ms", "rr_cv", "rr_mad_ms"]


def load_lead_ii(csv_path):
    """Return lead II (µV) of one denoised ECG CSV as a 1-D numpy array."""
    # The Figshare CSVs have no header row: 5000 rows x 12 leads in the order
    # I, II, III, aVR, aVL, aVF, V1-V6, so lead II is column index 1.
    df = pd.read_csv(csv_path, header=None)
    return df.iloc[:, 1].to_numpy(dtype=float)


def detect_r_peaks(signal, fs=FS):
    """R-peak sample indices from NeuroKit2; empty array if detection fails."""
    signal = np.nan_to_num(signal)
    if np.std(signal) == 0:          # flat / empty lead
        return np.array([], dtype=int)
    try:
        _, info = nk.ecg_peaks(signal, sampling_rate=fs)
        return np.asarray(info["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)


def rr_features(peaks, fs=FS):
    """Fixed-length RR features. Values that cannot be computed stay NaN (XGBoost handles NaN)."""
    feats = dict.fromkeys(FEATURE_NAMES, np.nan)
    feats["rr_n_peaks"] = len(peaks)
    if len(peaks) < 3:               # need at least 2 RR intervals to measure spread
        return feats
    rr = np.diff(peaks) / fs * 1000.0                    # RR intervals in ms
    feats["rr_mean_ms"] = rr.mean()
    feats["rr_sd_ms"] = rr.std(ddof=1)                   # overall variability
    feats["rr_rmssd_ms"] = np.sqrt(np.mean(np.diff(rr) ** 2))  # beat-to-beat variability
    feats["rr_cv"] = feats["rr_sd_ms"] / feats["rr_mean_ms"]   # variability relative to rate
    feats["rr_mad_ms"] = np.median(np.abs(rr - np.median(rr)))  # robust to a missed/extra beat
    return feats


def plot_examples(diag, ecg_dir, out_path):
    """Lead II with detected R-peaks for one random patient per rhythm group (visual check)."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    t = np.arange(10 * FS) / FS
    for ax, group in zip(axes, ["SR", "SB", "AFIB", "GSVT"]):
        row = diag[diag["Group"] == group].sample(1, random_state=0).iloc[0]
        sig = load_lead_ii(ecg_dir / f"{row['FileName']}.csv")
        peaks = detect_r_peaks(sig)
        ax.plot(t[: len(sig)], sig, lw=0.8, color="black")
        ax.plot(peaks / FS, sig[peaks], "o", color="red", ms=5, label="Detected R-peak")
        ax.set_title(f"{group} ({row['Rhythm']}) – {row['FileName']} – "
                     f"detected {len(peaks)} beats, machine QRSCount {row['QRSCount']}", fontsize=11)
        ax.set_ylabel("Lead II (µV)", fontsize=11)
    axes[-1].set_xlabel("Time (s)", fontsize=11)
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    print(f"Saved peak-check figure -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data", help="folder with Diagnostics.xlsx and ECGDataDenoised/")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N patients (for testing)")
    args = parser.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    ecg_dir = data_dir / "ECGDataDenoised"
    out_dir.mkdir(parents=True, exist_ok=True)

    diag = pd.read_excel(data_dir / "Diagnostics.xlsx")
    diag["Group"] = diag["Rhythm"].map(RHYTHM_TO_GROUP)
    if args.limit:
        diag = diag.head(args.limit)

    # Step 1: visual check first — look at this figure before trusting the features
    plot_examples(diag, ecg_dir, out_dir / "rr_peak_check.png")

    # Step 2: features for every patient
    rows, missing = [], 0
    for i, name in enumerate(diag["FileName"], start=1):
        path = ecg_dir / f"{name}.csv"
        if not path.exists():
            missing += 1
            rows.append({"FileName": name, **dict.fromkeys(FEATURE_NAMES, np.nan)})
            continue
        peaks = detect_r_peaks(load_lead_ii(path))
        rows.append({"FileName": name, **rr_features(peaks)})
        if i % 500 == 0:
            print(f"  processed {i}/{len(diag)}")

    feats = pd.DataFrame(rows)
    feats.to_csv(out_dir / "rr_features.csv", index=False)
    print(f"Saved {len(feats)} rows -> {out_dir / 'rr_features.csv'} ({missing} ECG files missing)")

    # Step 3: sanity check against the ECG machine's own beat count
    check = feats.merge(diag[["FileName", "Group", "QRSCount"]], on="FileName")
    diff = (check["rr_n_peaks"] - check["QRSCount"]).abs()
    print("\nAgreement with machine QRSCount (share of patients within ±1 beat):")
    print((diff <= 1).groupby(check["Group"]).mean().round(3).to_string())
    print(f"Overall: {(diff <= 1).mean():.3f}")


if __name__ == "__main__":
    main()
