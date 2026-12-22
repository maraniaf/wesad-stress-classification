"""Mean HR of baseline vs stress windows and the overall range"""
from wesad_pipeline import build_dataset, FEATURE_NAMES

X, y, g = build_dataset("WESAD")
hr = FEATURE_NAMES.index("hr_mean")
print("HR baseline:", X[y == 0, hr].mean(), " HR stress:", X[y == 1, hr].mean())
print("HR range:", X[:, hr].min(), X[:, hr].max())
