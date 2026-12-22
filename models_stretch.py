"""
Stretch goals for the WESAD project:

  1. DiagGMM          Gaussian mixture (diagonal covariances) fit by EM, k-means++ init, restarts
  2. RBFRidgeLogReg   RBF features exp(-0.5 * Mahalanobis^2) from the EM components, fed to the
                      same Newton-Raphson ridge logistic regression. The number of components K
                      and the ridge penalty are chosen jointly by INNER leave-one-subject-out CV
                      on the training subjects only (the mixture is refit in every inner fold).
  3. LassoLogReg      L1-penalized logistic regression by FISTA (proximal gradient) with adaptive
                      restart; the intercept is not penalized. LassoCVLogReg picks the penalty by
                      the same inner leave-one-subject-out CV.

Writes: results_stretch.csv
"""
import sys
import csv
import warnings
import numpy as np
from scipy.special import logsumexp
from scipy.stats import wilcoxon
from wesad_pipeline import build_dataset, loso_splits, FEATURE_NAMES
from models_week2 import NewtonLogReg, sigmoid, metrics
from models_week3 import Std, RidgeCVLogReg


def _ms(A):
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def _logloss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# EM mixture
class DiagGMM:
    """Gaussian mixture with diagonal covariances, fit by EM (maximum likelihood).
    E-step: responsibilities r_nk = pi_k N(x_n | mu_k, diag var_k) / sum_j (...)
    M-step: pi_k = N_k / n, mu_k = sum_n r_nk x_n / N_k, var_k = sum_n r_nk x_n^2 / N_k - mu_k^2
    `reg` is a variance floor"""

    def __init__(self, k, n_init=5, max_iter=300, tol=1e-6, reg=1e-3, seed=0):
        self.k, self.n_init, self.max_iter = k, n_init, max_iter
        self.tol, self.reg, self.seed = tol, reg, seed

    @staticmethod
    def _log_joint(X, pi, mu, var):
        d = X.shape[1]
        maha = (((X[:, None, :] - mu[None]) ** 2) / var[None]).sum(axis=2)
        return np.log(pi)[None] - 0.5 * (d * np.log(2 * np.pi) + np.log(var).sum(axis=1)[None] + maha)

    def _kmeanspp(self, X, rng):
        n = len(X)
        c = [X[rng.integers(n)]]
        for _ in range(1, self.k):
            d2 = np.min([((X - ci) ** 2).sum(1) for ci in c], axis=0)
            s = d2.sum()
            c.append(X[rng.choice(n, p=d2 / s)] if s > 0 else X[rng.integers(n)])
        return np.array(c, dtype=float)

    def _run(self, X, rng):
        n, d = X.shape
        mu = self._kmeanspp(X, rng)
        base_var = X.var(0) + self.reg
        var = np.tile(base_var, (self.k, 1))
        pi = np.full(self.k, 1.0 / self.k)
        hist = []
        for it in range(self.max_iter):
            lj = self._log_joint(X, pi, mu, var)
            lse = logsumexp(lj, axis=1)
            ll = lse.sum()
            if hist and ll - hist[-1] < self.tol * n:
                hist.append(ll)
                break
            hist.append(ll)
            resp = np.exp(lj - lse[:, None])
            nk = resp.sum(0)
            dead = np.flatnonzero(nk < 1.0)
            if len(dead):                           # dead = collapsed component, re-seed
                for j in dead:
                    mu[j], var[j] = X[rng.integers(n)], base_var
                pi = np.full(self.k, 1.0 / self.k)
                continue
            pi = nk / n
            mu = (resp.T @ X) / nk[:, None]
            var = np.maximum((resp.T @ (X ** 2)) / nk[:, None] - mu ** 2, 0.0) + self.reg
        return hist[-1], pi, mu, var, hist

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            out = self._run(X, rng)
            if best is None or out[0] > best[0]:
                best = out
        self.loglik_, self.pi_, self.mu_, self.var_, self.history_ = best
        return self

    def rbf(self, X):
        """RBF features: unnormalized Gaussian bump around each EM component mean,
        using that component's own diagonal covariance for the width."""
        maha = (((X[:, None, :] - self.mu_[None]) ** 2) / self.var_[None]).sum(axis=2)
        return np.exp(-0.5 * maha)

    def responsibilities(self, X):
        lj = self._log_joint(X, self.pi_, self.mu_, self.var_)
        return np.exp(lj - logsumexp(lj, axis=1)[:, None])


class RBFRidgeLogReg:
    """Ridge logistic regression on [x, phi(x)] (keep_linear=True) or phi(x) only.
    (K, lam) chosen by inner leave-one-subject-out CV (mean held-out log-loss)."""

    def __init__(self, ks=(2, 4, 8), lams=(0.1, 1.0, 10.0, 100.0), keep_linear=True, n_init=3):
        self.ks, self.lams, self.keep_linear, self.n_init = ks, lams, keep_linear, n_init

    def _design(self, Xs, gmm):
        Phi = gmm.rbf(Xs)
        return np.hstack([Xs, Phi]) if self.keep_linear else Phi

    def _fit_gmm_design(self, Xtr, k):
        mu, sd = _ms(Xtr)
        Xs = (Xtr - mu) / sd
        gmm = DiagGMM(k, n_init=self.n_init, seed=0).fit(Xs)
        Z = self._design(Xs, gmm)
        zmu, zsd = _ms(Z)
        return (mu, sd, gmm, zmu, zsd), (Z - zmu) / zsd

    def _transform(self, state, X):
        mu, sd, gmm, zmu, zsd = state
        return (self._design((X - mu) / sd, gmm) - zmu) / zsd

    def fit(self, X, y, groups):
        subs = np.unique(groups)
        scores = np.zeros((len(self.ks), len(self.lams)))
        for sid in subs:
            te = groups == sid
            for a, k in enumerate(self.ks):
                state, Ztr = self._fit_gmm_design(X[~te], k)
                Zte = self._transform(state, X[te])
                for b, lam in enumerate(self.lams):
                    p = NewtonLogReg(lam=lam).fit(Ztr, y[~te]).predict_proba(Zte)
                    scores[a, b] += _logloss(p, y[te])
        self.cv_scores_ = scores / len(subs)
        a, b = np.unravel_index(np.argmin(self.cv_scores_), scores.shape)
        self.k_, self.lam_ = self.ks[a], self.lams[b]
        self.state_, Z = self._fit_gmm_design(X, self.k_)
        self.model_ = NewtonLogReg(lam=self.lam_).fit(Z, y)
        return self

    def predict(self, X):
        return self.model_.predict(self._transform(self.state_, X))


# lasso
class LassoLogReg:
    """minimize  -loglik(w) + lam * ||w_features||_1   
    FISTA: gradient step with step 1/L, L = 0.25 * ||X||_2^2,
    then soft-thresholding; momentum is restarted whenever it points uphill."""

    def __init__(self, lam=1.0, max_iter=1000, tol=1e-6):
        self.lam, self.max_iter, self.tol = lam, max_iter, tol

    def fit(self, X, y):
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        L = 0.25 * np.linalg.norm(Xb, 2) ** 2
        w = np.zeros(d + 1)
        z, t = w.copy(), 1.0
        for it in range(self.max_iter):
            g = Xb.T @ (sigmoid(Xb @ z) - y)
            w_new = z - g / L
            w_new[1:] = np.sign(w_new[1:]) * np.maximum(np.abs(w_new[1:]) - self.lam / L, 0.0)
            if np.dot(z - w_new, w_new - w) > 0:         # adaptive restart
                t_new, z_next = 1.0, w_new.copy()
            else:
                t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
                z_next = w_new + (t - 1) / t_new * (w_new - w)
            done = np.max(np.abs(w_new - w)) < self.tol
            w, z, t = w_new, z_next, t_new
            if done:
                break
        self.w_, self.n_iter_ = w, it + 1
        return self

    def objective(self, X, y):
        Xb = np.hstack([np.ones((len(X), 1)), X])
        p = np.clip(sigmoid(Xb @ self.w_), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + self.lam * np.abs(self.w_[1:]).sum()

    def predict_proba(self, X):
        return sigmoid(np.hstack([np.ones((len(X), 1)), X]) @ self.w_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class LassoCVLogReg:
    """Lasso logistic regression; lam = frac * lam_max, where lam_max is the smallest penalty
    that zeroes every coefficient on training subjects"""

    def __init__(self, fracs=(0.002, 0.005, 0.01, 0.03, 0.1, 0.3)):
        self.fracs = fracs

    def fit(self, X, y, groups):
        mu, sd = _ms(X)
        Xs = (X - mu) / sd
        lam_max = np.max(np.abs(Xs.T @ (y - y.mean())))
        self.lams_ = lam_max * np.array(self.fracs)
        subs = np.unique(groups)
        scores = np.zeros(len(self.lams_))
        for sid in subs:
            te = groups == sid
            m2, s2 = _ms(X[~te])
            Xtr, Xte = (X[~te] - m2) / s2, (X[te] - m2) / s2
            for j, lam in enumerate(self.lams_):
                p = LassoLogReg(lam).fit(Xtr, y[~te]).predict_proba(Xte)
                scores[j] += _logloss(p, y[te])
        self.cv_scores_ = scores / len(subs)
        self.lam_ = self.lams_[int(np.argmin(self.cv_scores_))]
        self.mu_, self.sd_ = mu, sd
        self.model_ = LassoLogReg(self.lam_).fit(Xs, y)
        self.coef_ = self.model_.w_[1:]
        self.nonzero_ = self.coef_ != 0
        return self

    def predict(self, X):
        return self.model_.predict((X - self.mu_) / self.sd_)


# evaluation
def run_loso_x(X, y, g, factory):
    rows = []
    for sid, tr, te in loso_splits(g):
        m = factory().fit(X[tr], y[tr], g[tr])
        r = metrics(y[te], m.predict(X[te]))
        r["subject"] = sid
        for attr in ("k_", "lam_", "nonzero_", "coef_"):
            if hasattr(m, attr):
                r[attr] = getattr(m, attr)
        rows.append(r)
    return rows


def accs(rows):
    return np.array([r["acc"] for r in rows])


def bal_acc(r):
    tpr = r["tp"] / (r["tp"] + r["fn"]) if r["tp"] + r["fn"] else 0.0
    tnr = r["tn"] / (r["tn"] + r["fp"]) if r["tn"] + r["fp"] else 0.0
    return (tpr + tnr) / 2


def cluster_diagnostic(X, y, g, k=4):
    """DESCRIPTIVE"""
    mu, sd = _ms(X)
    Xs = (X - mu) / sd
    gmm = DiagGMM(k, n_init=5, seed=0).fit(Xs)
    hard = gmm.responsibilities(Xs).argmax(1)
    print(f"\nEM components on ALL data (K={k}): condition purity vs person purity")
    print(f"{'comp':>4s} {'weight':>7s} {'n':>5s} {'%stress':>8s} {'top subject':>12s} {'share of comp':>14s}")
    for j in range(k):
        m = hard == j
        if m.sum() == 0:
            continue
        subs, cnt = np.unique(g[m], return_counts=True)
        print(f"{j:4d} {gmm.pi_[j]:7.2f} {m.sum():5d} {100 * y[m].mean():7.0f}% "
              f"{'S' + str(subs[cnt.argmax()]):>12s} {cnt.max() / m.sum():14.2f}")
    print("A component dominated by one person (share near 1) found a person, not a condition.")


def main(root):
    X, y, g = build_dataset(root)
    print(f"{X.shape[0]} windows, {len(np.unique(g))} subjects, stress fraction {y.mean():.3f}\n")

    models = {
        "logreg (MLE)": lambda: Std(NewtonLogReg(lam=0.0)),
        "ridge (CV)": lambda: RidgeCVLogReg(),
        "ridge + RBF(x,phi)": lambda: RBFRidgeLogReg(keep_linear=True),
        "ridge + RBF only": lambda: RBFRidgeLogReg(keep_linear=False),
        "lasso (CV)": lambda: LassoCVLogReg(),
    }
    results = {}
    for name, f in models.items():
        print(f"running {name} ...", flush=True)
        results[name] = run_loso_x(X, y, g, f)

    print(f"\n{'model':22s} {'acc':>13s} {'F1':>13s} {'bal.acc':>8s}   pooled confusion")
    for name, rows in results.items():
        a = accs(rows)
        f = np.array([r["f1"] for r in rows])
        ba = np.array([bal_acc(r) for r in rows])
        c = {k: sum(r[k] for r in rows) for k in ("tp", "tn", "fp", "fn")}
        print(f"{name:22s} {a.mean():.3f} ± {a.std():.3f}  {f.mean():.3f} ± {f.std():.3f} {ba.mean():8.3f}   "
              f"[[TN {c['tn']}, FP {c['fp']}], [FN {c['fn']}, TP {c['tp']}]]")

    subs = [r["subject"] for r in results["logreg (MLE)"]]
    print("\nPer-subject accuracy:")
    print(f"{'subj':6s}" + "".join(f"{n[:16]:>18s}" for n in models))
    for i, s in enumerate(subs):
        print(f"S{s:<5d}" + "".join(f"{results[n][i]['acc']:18.2f}" for n in models))

    for name in ("ridge + RBF(x,phi)", "ridge + RBF only"):
        ks = [r["k_"] for r in results[name]]
        lams = [r["lam_"] for r in results[name]]
        print(f"\n{name}: chosen K {dict(zip(*np.unique(ks, return_counts=True)))}, "
              f"chosen lam {dict(zip(*np.unique(lams, return_counts=True)))}")

    nz = np.array([r["nonzero_"] for r in results["lasso (CV)"]])
    cf = np.array([r["coef_"] for r in results["lasso (CV)"]])
    print("\nLasso feature selection across folds (standardized features):")
    print(f"{'feature':12s} {'folds nonzero':>14s} {'mean coef':>10s}")
    for j, nm in enumerate(FEATURE_NAMES):
        print(f"{nm:12s} {int(nz[:, j].sum()):>10d}/{len(nz):<3d} {cf[:, j].mean():10.2f}")
    print("Mean number of nonzero coefficients per fold: %.1f of %d" % (nz.sum(1).mean(), nz.shape[1]))

    print("\nPaired Wilcoxon on per-subject accuracy (A vs B: mean diff, A>B / A<B, p):")
    pairs = [("ridge + RBF(x,phi)", "ridge (CV)"), ("ridge + RBF only", "ridge (CV)"),
             ("ridge + RBF(x,phi)", "logreg (MLE)"), ("lasso (CV)", "logreg (MLE)"),
             ("lasso (CV)", "ridge (CV)")]
    for a, b in pairs:
        d = accs(results[a]) - accs(results[b])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                p = wilcoxon(accs(results[a]), accs(results[b])).pvalue
            except ValueError:
                p = float("nan")
        print(f"  {a} vs {b}: {d.mean():+.3f}, {int((d > 0).sum())}/{int((d < 0).sum())}, p = {p:.3f}")
    print("Five more comparisons on top of the earlier five: the corrected threshold is stricter still.")

    cluster_diagnostic(X, y, g)

    with open("results_stretch.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "subject", "acc", "f1", "bal_acc", "tp", "tn", "fp", "fn", "K", "lam"])
        for name, rows in results.items():
            for r in rows:
                w.writerow([name, r["subject"], f"{r['acc']:.4f}", f"{r['f1']:.4f}", f"{bal_acc(r):.4f}",
                            r["tp"], r["tn"], r["fp"], r["fn"], r.get("k_", ""), r.get("lam_", "")])
    print("\nsaved results_stretch.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "WESAD")
