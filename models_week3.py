"""
Week 3: perceptron, pocket algorithm, ridge logistic regression with the penalty
chosen by inner leave-one-subject-out CV on the 14 training subjects,
and the full LOSO comparison of all models

Writes: results_week3_<tag>.csv
"""
import sys
import csv
import numpy as np
from wesad_pipeline import build_dataset, loso_splits, FEATURE_NAMES
from models_week2 import NewtonLogReg, MajorityClass, metrics


# models
class Perceptron:
    """Rosenblatt perceptron."""

    def __init__(self, epochs=100, seed=0):
        self.epochs, self.seed = epochs, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        t = 2 * y - 1
        w = np.zeros(d + 1)
        for _ in range(self.epochs):
            mistakes = 0
            for i in rng.permutation(n):
                if t[i] * (Xb[i] @ w) <= 0:
                    w = w + t[i] * Xb[i]
                    mistakes += 1
            if mistakes == 0:
                break
        self.w_ = w
        return self

    def predict(self, X):
        return (np.hstack([np.ones((len(X), 1)), X]) @ self.w_ > 0).astype(int)


class Pocket:
    """Pocket algorithm with ratchet (Gallant, 1990): run perceptron updates on
    randomly chosen misclassified points, but keep ("pocket") the weight vector
    with the highest TRAINING accuracy seen so far and return that one."""

    def __init__(self, max_iter=2000, seed=0):
        self.max_iter, self.seed = max_iter, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        t = 2 * y - 1
        w = np.zeros(d + 1)
        best_w, best_acc = w.copy(), -1.0
        for it in range(self.max_iter + 1):
            pred = np.where(Xb @ w > 0, 1, -1)
            acc = np.mean(pred == t)
            if acc > best_acc:
                best_acc, best_w = acc, w.copy()
            wrong = np.flatnonzero(pred != t)
            if len(wrong) == 0 or it == self.max_iter:
                break
            i = rng.choice(wrong)
            w = w + t[i] * Xb[i]
        self.w_, self.train_acc_ = best_w, best_acc
        return self

    def predict(self, X):
        return (np.hstack([np.ones((len(X), 1)), X]) @ self.w_ > 0).astype(int)


class Std:
    """Standardize with TRAINING statistics only, then fit/predict the wrapped
    model. Interface for everything here: fit(X_raw, y, groups), predict(X_raw)."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y, groups=None):
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.model.fit((X - self.mu_) / self.sd_, y)
        return self

    def predict(self, X):
        return self.model.predict((X - self.mu_) / self.sd_)


class RidgeCVLogReg:
    """Ridge logistic regression whose penalty lam is chosen by
    leave-one-subject-out CV over the training subjects, scored
    by mean held-out log-loss. Standardization is redone inside every inner fold
    """

    def __init__(self, lams=tuple(np.logspace(-2, 3, 6))):
        self.lams = lams

    def fit(self, X, y, groups):
        scores = np.zeros(len(self.lams))
        subs = np.unique(groups)
        for sid in subs:
            te = groups == sid
            mu, sd = X[~te].mean(0), X[~te].std(0)
            sd[sd == 0] = 1.0
            Xtr, Xte = (X[~te] - mu) / sd, (X[te] - mu) / sd
            for j, lam in enumerate(self.lams):
                p = NewtonLogReg(lam=lam).fit(Xtr, y[~te]).predict_proba(Xte)
                p = np.clip(p, 1e-12, 1 - 1e-12)
                scores[j] += -np.mean(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
        self.cv_scores_ = scores / len(subs)
        self.lam_ = self.lams[int(np.argmin(self.cv_scores_))]
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.model_ = NewtonLogReg(lam=self.lam_).fit((X - self.mu_) / self.sd_, y)
        return self

    def predict(self, X):
        return self.model_.predict((X - self.mu_) / self.sd_)


# evaluation
def run_loso3(X, y, g, factory):
    rows = []
    for sid, tr, te in loso_splits(g):
        m = factory().fit(X[tr], y[tr], g[tr])
        r = metrics(y[te], m.predict(X[te]))
        r["subject"] = sid
        if hasattr(m, "lam_"):
            r["lam"] = m.lam_
        rows.append(r)
    return rows


def pooled(rows):
    return {k: sum(r[k] for r in rows) for k in ("tp", "tn", "fp", "fn")}


def main(root, step):
    X, y, g = build_dataset(root, step_sec=step)
    tag = "overlap30" if step else "nonoverlap"
    print(f"{X.shape[0]} windows, {len(np.unique(g))} subjects, stress fraction {y.mean():.3f}\n")

    models = {
        "majority-class": lambda: Std(MajorityClass()),
        "perceptron": lambda: Std(Perceptron()),
        "pocket": lambda: Std(Pocket()),
        "logreg (MLE)": lambda: Std(NewtonLogReg(lam=0.0)),
        "logreg + ridge (CV)": lambda: RidgeCVLogReg(),
    }
    results = {name: run_loso3(X, y, g, f) for name, f in models.items()}

    print(f"{'model':22s} {'acc':>13s} {'F1':>13s}   pooled confusion")
    for name, rows in results.items():
        a = np.array([r["acc"] for r in rows]); f = np.array([r["f1"] for r in rows])
        c = pooled(rows)
        print(f"{name:22s} {a.mean():.3f} ± {a.std():.3f}  {f.mean():.3f} ± {f.std():.3f}   "
              f"[[TN {c['tn']}, FP {c['fp']}], [FN {c['fn']}, TP {c['tp']}]]")

    subs = [r["subject"] for r in results["majority-class"]]
    print("\nPer-subject accuracy:")
    print(f"{'subj':6s}" + "".join(f"{n[:14]:>16s}" for n in models) + "   ridge lam")
    for i, sid in enumerate(subs):
        line = f"S{sid:<5d}" + "".join(f"{results[n][i]['acc']:16.2f}" for n in models)
        print(line + f"   {results['logreg + ridge (CV)'][i]['lam']:g}")

    lams = [r["lam"] for r in results["logreg + ridge (CV)"]]
    vals, cnts = np.unique(lams, return_counts=True)
    print(f"\nChosen ridge lam across the {len(lams)} folds:",
          ", ".join(f"{v:g} x{c}" for v, c in zip(vals, cnts)))
    print("(if most folds sit at the smallest or largest grid value, widen the grid)")

    print("\nPaired per-subject comparison on accuracy (A vs B: mean diff, #A better / #B better):")
    pairs = [("logreg (MLE)", "perceptron"), ("pocket", "perceptron"),
             ("logreg (MLE)", "pocket"), ("logreg + ridge (CV)", "logreg (MLE)")]
    for a_name, b_name in pairs:
        d = np.array([ra["acc"] - rb["acc"] for ra, rb in zip(results[a_name], results[b_name])])
        print(f"  {a_name} vs {b_name}: {d.mean():+.3f}, {int((d > 0).sum())} / {int((d < 0).sum())}")

    out = f"results_week3_{tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "subject", "acc", "f1", "tp", "tn", "fp", "fn", "lam"])
        for name, rows in results.items():
            for r in rows:
                w.writerow([name, r["subject"], f"{r['acc']:.4f}", f"{r['f1']:.4f}",
                            r["tp"], r["tn"], r["fp"], r["fn"], r.get("lam", "")])
    print("\nsaved", out)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "WESAD"
    step = float(sys.argv[2]) if len(sys.argv) > 2 else None
    main(root, step)
