"""Per-subject baseline means, stress-minus-baseline shifts, and all-data logistic coefficients"""
import numpy as np
from wesad_pipeline import build_dataset, standardize, FEATURE_NAMES
from models_week2 import NewtonLogReg

X, y, g = build_dataset("WESAD")
np.set_printoptions(precision=2, suppress=True, linewidth=160)
print(FEATURE_NAMES)
print("subject | baseline means | (stress mean - baseline mean)")
for sid in np.unique(g):
    m = g == sid
    b = X[m & (y == 0)].mean(0)
    s = X[m & (y == 1)].mean(0)
    print(f"S{sid:<3}", b, s - b)

Xs, _ = standardize(X, X)
print("\nCoefficients (fit on all data, for interpretation only):")
print(NewtonLogReg().fit(Xs, y).w_[1:])
