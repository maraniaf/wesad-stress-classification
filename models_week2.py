"""
Week 2: Newton-Raphson logistic regression, majority-class baseline, LOSO evaluation
"""
import sys
import numpy as np
from wesad_pipeline import build_dataset, loso_splits, standardize, FEATURE_NAMES


def sigmoid(z):
    # numerically stable
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class NewtonLogReg:
    """
    Objective (minimized): -loglik(w) + (lam/2) * ||w_no_intercept||^2
    Gradient:  g = X^T (p - y) + lam * w      (intercept entry of the penalty = 0)
    Hessian:   H = X^T S X + lam * I          (S = diag(p(1-p)), intercept entry = 0)
    Update:    w <- w - H^{-1} g
    lam = 0 is plain MLE; lam > 0 is ridge. A tiny jitter keeps H invertible
    when classes are nearly separable.
    """

    def __init__(self, lam=0.0, max_iter=100, tol=1e-8, jitter=1e-8):
        self.lam, self.max_iter, self.tol, self.jitter = lam, max_iter, tol, jitter

    def fit(self, X, y):
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])           # intercept column first
        P = np.eye(d + 1) * self.lam
        P[0, 0] = 0.0                                  # never penalize the intercept
        w = np.zeros(d + 1)
        self.loss_history_ = []
        for it in range(self.max_iter):
            p = sigmoid(Xb @ w)
            g = Xb.T @ (p - y) + P @ w
            s = np.clip(p * (1 - p), 1e-10, None)
            H = Xb.T @ (Xb * s[:, None]) + P + self.jitter * np.eye(d + 1)
            step = np.linalg.solve(H, g)
            w = w - step
            pc = np.clip(sigmoid(Xb @ w), 1e-12, 1 - 1e-12)
            nll = -np.sum(y * np.log(pc) + (1 - y) * np.log(1 - pc)) \
                  + 0.5 * self.lam * np.sum(w[1:] ** 2)
            self.loss_history_.append(nll)
            if np.max(np.abs(step)) < self.tol:
                break
        self.w_ = w
        self.n_iter_ = it + 1
        return self

    def predict_proba(self, X):
        return sigmoid(np.hstack([np.ones((len(X), 1)), X]) @ self.w_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class MajorityClass:
    def fit(self, X, y):
        self.c_ = int(np.round(np.mean(y)))
        return self

    def predict(self, X):
        return np.full(len(X), self.c_)


def metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(acc=acc, f1=f1, tp=tp, tn=tn, fp=fp, fn=fn)


def run_loso(X, y, groups, make_model):
    """Returns per-subject metrics list and pooled confusion counts"""
    rows = []
    for sid, tr, te in loso_splits(groups):
        Xtr, Xte = standardize(X[tr], X[te])
        m = make_model().fit(Xtr, y[tr])
        r = metrics(y[te], m.predict(Xte))
        r["subject"] = sid
        rows.append(r)
    return rows


def summarize(name, rows):
    acc = np.array([r["acc"] for r in rows]); f1 = np.array([r["f1"] for r in rows])
    tp, tn = sum(r["tp"] for r in rows), sum(r["tn"] for r in rows)
    fp, fn = sum(r["fp"] for r in rows), sum(r["fn"] for r in rows)
    print(f"{name:22s} acc {acc.mean():.3f} ± {acc.std():.3f}   "
          f"F1 {f1.mean():.3f} ± {f1.std():.3f}   "
          f"pooled confusion [[TN {tn}, FP {fp}], [FN {fn}, TP {tp}]]")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "WESAD"
    step = float(sys.argv[2]) if len(sys.argv) > 2 else None
    X, y, g = build_dataset(root, step_sec=step)
    print(f"{X.shape[0]} windows, {len(np.unique(g))} subjects, "
          f"stress fraction {y.mean():.3f}\n")
    summarize("majority-class", run_loso(X, y, g, MajorityClass))
    summarize("logreg (Newton, MLE)", run_loso(X, y, g, lambda: NewtonLogReg(lam=0.0)))
    print("\nPer-subject logreg accuracy:")
    for r in run_loso(X, y, g, lambda: NewtonLogReg(lam=0.0)):
        print(f"  S{r['subject']}: acc {r['acc']:.2f}  F1 {r['f1']:.2f}")
