"""
Pipeline for the WESAD project

  load_subject()   -> raw chest signals + labels from S#/S#.pkl
  make_windows()   -> labeled 60 s windows
  features()       -> 7 features per window
  build_dataset()  -> X, y, subject_id arrays for all subjects
  loso_splits()    -> leave-one-subject-out index splits
  standardize()    -> z-score using TRAIN statistics only

Notes (README):
  - Chest signals and labels are both sampled at 700 Hz
  - Labels: 0 undefined, 1 baseline, 2 stress, 3 amusement, 4 meditation, 5-7 ignore
  - Chest has ECG, heart rate is derived from ECG R-peaks
"""
import os
import pickle
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FS = 700                      # chest + label sampling rate (Hz)
WIN_SEC = 60
SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
LABEL_BASELINE, LABEL_STRESS, LABEL_AMUSEMENT = 1, 2, 3
FEATURE_NAMES = ["eda_mean", "eda_std", "temp_mean", "temp_std",
                 "acc_mean", "acc_std", "hr_mean"]


def load_subject(root, sid):
    path = os.path.join(root, f"S{sid}", f"S{sid}.pkl")
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    chest = d["signal"]["chest"]
    return {
        "ecg": np.asarray(chest["ECG"]).ravel(),
        "eda": np.asarray(chest["EDA"]).ravel(),
        "temp": np.asarray(chest["Temp"]).ravel(),
        "acc": np.asarray(chest["ACC"]),          # (N, 3)
        "label": np.asarray(d["label"]).ravel(),
    }


def make_windows(label, classes, win_sec=WIN_SEC, step_sec=None, fs=FS):
    """Return list of (start, end, class_label) for windows whose samples ALL
    carry the same label, and that label is in `classes`.
    step_sec=None -> non-overlapping. Overlap is safe under LOSO because
    train/test never share a subject."""
    win = int(win_sec * fs)
    step = win if step_sec is None else int(step_sec * fs)
    out = []
    for s in range(0, len(label) - win + 1, step):
        seg = label[s:s + win]
        if seg[0] in classes and np.all(seg == seg[0]):
            out.append((s, s + win, int(seg[0])))
    return out


def heart_rate_bpm(ecg, fs=FS):
    """Mean HR (bpm) from raw chest ECG via simple R-peak detection.
    Returns NaN if too few beats are found. This is a baseline detector;
    sanity-check it against plots for a couple of subjects."""
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    x = filtfilt(b, a, ecg - np.mean(ecg))
    x = x ** 2
    thr = 0.3 * np.percentile(x, 99)
    peaks, _ = find_peaks(x, height=thr, distance=int(0.3 * fs))  # <= 200 bpm
    if len(peaks) < 3:
        return np.nan
    rr = np.diff(peaks) / fs
    rr = rr[(rr > 0.3) & (rr < 1.5)]                              # 40-200 bpm
    if len(rr) < 2:
        return np.nan
    return 60.0 / np.mean(rr)


def features(sig, s, e):
    eda, temp = sig["eda"][s:e], sig["temp"][s:e]
    acc_mag = np.linalg.norm(sig["acc"][s:e], axis=1)
    hr = heart_rate_bpm(sig["ecg"][s:e])
    # 7 features as in the proposal: mean+std of EDA, temp, movement, plus mean HR
    return np.array([eda.mean(), eda.std(), temp.mean(), temp.std(),
                     acc_mag.mean(), acc_mag.std(), hr])


def build_dataset(root, classes=(LABEL_BASELINE, LABEL_STRESS), step_sec=None,
                  subjects=SUBJECTS):
    X, y, g = [], [], []
    for sid in subjects:
        sig = load_subject(root, sid)
        for s, e, lab in make_windows(sig["label"], classes, step_sec=step_sec):
            f = features(sig, s, e)
            if np.any(np.isnan(f)):
                continue
            X.append(f); y.append(lab); g.append(sid)
    X, y, g = np.array(X), np.array(y), np.array(g)
    if set(classes) == {LABEL_BASELINE, LABEL_STRESS}:
        y = (y == LABEL_STRESS).astype(int)       # 1 = stress, 0 = baseline
    return X, y, g


def loso_splits(groups):
    for sid in np.unique(groups):
        test = np.where(groups == sid)[0]
        train = np.where(groups != sid)[0]
        yield sid, train, test


def standardize(X_train, X_test):
    mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
    sd[sd == 0] = 1.0
    return (X_train - mu) / sd, (X_test - mu) / sd


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "WESAD"
    X, y, g = build_dataset(root)
    print("X", X.shape, "| stress fraction", y.mean().round(3))
    for sid in np.unique(g):
        m = g == sid
        print(f"S{sid}: {m.sum()} windows, {y[m].sum()} stress")
    print("majority-class floor accuracy:", max(y.mean(), 1 - y.mean()).round(3))
