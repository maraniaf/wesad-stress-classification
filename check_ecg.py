"""
Visual of the R-peak detector

    python check_ecg.py            # default: subject 16
    python check_ecg.py 11         # another subject

Saves ecg_check_S<id>.png and also opens it. For one baseline and one stress
window it plots 10 s of filtered ECG with detected peaks, and prints the heart
rate the pipeline computed for the full 60 s window
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from wesad_pipeline import load_subject, make_windows, heart_rate_bpm, FS

sid = int(sys.argv[1]) if len(sys.argv) > 1 else 16
sig = load_subject("WESAD", sid)
wins = make_windows(sig["label"], (1, 2))
base = next(w for w in wins if w[2] == 1)
stress = next(w for w in wins if w[2] == 2)


def peaks_of(ecg):
    # mirrors heart_rate_bpm() in wesad_pipeline.py
    b, a = butter(2, [5 / (FS / 2), 15 / (FS / 2)], btype="band")
    x = filtfilt(b, a, ecg - np.mean(ecg)) ** 2
    thr = 0.3 * np.percentile(x, 99)
    p, _ = find_peaks(x, height=thr, distance=int(0.3 * FS))
    return x, p


fig, axes = plt.subplots(2, 1, figsize=(12, 6))
for ax, (s, e, lab), name in zip(axes, (base, stress), ("baseline", "stress")):
    ecg = sig["ecg"][s:e]
    x, p = peaks_of(ecg)
    hr = heart_rate_bpm(ecg)
    n = 10 * FS                                    # first 10 s of the window
    t = np.arange(n) / FS
    ax.plot(t, ecg[:n] - np.mean(ecg), lw=0.8, label="raw ECG (centered)")
    pk = p[p < n]
    ax.plot(pk / FS, (ecg[:n] - np.mean(ecg))[pk], "rv", label="detected peaks")
    ax.set_title(f"S{sid} {name}: pipeline HR for full 60 s window = {hr:.1f} bpm "
                 f"({np.sum(p < n)} peaks in the 10 s shown)")
    ax.set_xlabel("seconds")
    ax.legend(loc="upper right")
plt.tight_layout()
out = f"ecg_check_S{sid}.png"
plt.savefig(out, dpi=120)
print("saved", out)
plt.show()
