"""
Week 4 analysis for the WESAD project. Four parts, all under leave-one-subject-out (LOSO):

  1. Feature ablation        which signals matter (logistic regression, MLE)
  2. Reactivity vs accuracy  do heart-rate rise / resting level explain who fails?
  3. Significance tests      Wilcoxon signed-rank on per-subject accuracy (perceptron
                             and pocket averaged over 10 random seeds)
  4. Normalization extension per-subject normalization. NOT strict LOSO (it uses data
                             from the test person), so it is reported separately.

Usage:
    python analysis_week4.py WESAD

Writes: ablation_week4.csv, subjects_week4.csv, tests_week4.csv, norm_week4.csv,
        fig_reactivity.png
"""
import sys
import csv
import warnings
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from wesad_pipeline import build_dataset, FEATURE_NAMES
from models_week2 import NewtonLogReg, MajorityClass
from models_week3 import Perceptron, Pocket, Std, RidgeCVLogReg, run_loso3

HR = FEATURE_NAMES.index("hr_mean")
EDA = FEATURE_NAMES.index("eda_mean")


def bal_acc(r):
    tpr = r["tp"] / (r["tp"] + r["fn"]) if r["tp"] + r["fn"] else 0.0
    tnr = r["tn"] / (r["tn"] + r["fp"]) if r["tn"] + r["fp"] else 0.0
    return (tpr + tnr) / 2


def accs(rows):
    return np.array([r["acc"] for r in rows])


def f1s(rows):
    return np.array([r["f1"] for r in rows])


def bals(rows):
    return np.array([bal_acc(r) for r in rows])


def logreg_factory():
    return lambda: Std(NewtonLogReg(lam=0.0))


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print("saved", path)


# ablation
def part_ablation(X, y, g):
    print("=" * 78)
    print("1. FEATURE ABLATION (logistic regression, MLE, LOSO)")
    print("=" * 78)
    full = run_loso3(X, y, g, logreg_factory())
    fa = accs(full)
    groups = {"EDA (mean,std)": [0, 1], "Temp (mean,std)": [2, 3],
              "Movement (mean,std)": [4, 5], "Heart rate": [HR]}
    d = X.shape[1]
    cfgs = [("ALL FEATURES", list(range(d)))]
    cfgs += [(f"drop {nm}", [j for j in range(d) if j != i]) for i, nm in enumerate(FEATURE_NAMES)]
    cfgs += [(f"drop group: {nm}", [j for j in range(d) if j not in idx]) for nm, idx in groups.items()]
    cfgs += [(f"only group: {nm}", idx) for nm, idx in groups.items()]
    print(f"{'configuration':34s} {'acc':>6s} {'d_acc':>7s} {'F1':>6s} {'bal.acc':>8s}  worse/better subjects")
    out = []
    for name, idx in cfgs:
        rows = run_loso3(X[:, idx], y, g, logreg_factory())
        a = accs(rows)
        diff = a - fa
        print(f"{name:34s} {a.mean():6.3f} {a.mean() - fa.mean():+7.3f} {f1s(rows).mean():6.3f} "
              f"{bals(rows).mean():8.3f}  {int((diff < 0).sum())}/{int((diff > 0).sum())}")
        out.append([name, f"{a.mean():.4f}", f"{a.mean() - fa.mean():+.4f}",
                    f"{f1s(rows).mean():.4f}", f"{bals(rows).mean():.4f}"])
    print("\nCaveat: features are correlated, so dropping one can be masked by another;")
    print("differences of ~0.01 are well inside the subject-to-subject spread (~0.18).\n")
    write_csv("ablation_week4.csv", ["configuration", "acc", "d_acc", "f1", "bal_acc"], out)
    return full


# reactivity vs accuracy
def part_reactivity(X, y, g, full_rows):
    print("=" * 78)
    print("2. WHO FAILS? per-subject physiology vs LOSO balanced accuracy (logreg MLE)")
    print("=" * 78)
    subs = np.unique(g)
    base_hr = np.array([X[(g == s) & (y == 0), HR].mean() for s in subs])
    rise_hr = np.array([X[(g == s) & (y == 1), HR].mean() for s in subs]) - base_hr
    base_eda = np.array([X[(g == s) & (y == 0), EDA].mean() for s in subs])
    rise_eda = np.array([X[(g == s) & (y == 1), EDA].mean() for s in subs]) - base_eda
    # deviation of this person's resting level from the OTHER subjects' mean resting level
    dev_hr = np.array([abs(base_hr[i] - np.delete(base_hr, i).mean()) for i in range(len(subs))])
    dev_eda = np.array([abs(base_eda[i] - np.delete(base_eda, i).mean()) for i in range(len(subs))])
    ba = bals(full_rows)
    acc = accs(full_rows)

    print(f"{'subj':5s} {'baseHR':>7s} {'HRrise':>7s} {'baseEDA':>8s} {'EDArise':>8s} {'acc':>6s} {'bal.acc':>8s}")
    for i, s in enumerate(subs):
        print(f"S{s:<4d} {base_hr[i]:7.1f} {rise_hr[i]:7.1f} {base_eda[i]:8.2f} {rise_eda[i]:8.2f} "
              f"{acc[i]:6.2f} {ba[i]:8.2f}")

    print("\nSpearman correlation with balanced accuracy (n = %d subjects; descriptive only):" % len(subs))
    for name, v in [("HR rise under stress", rise_hr), ("|resting HR - others' mean|", dev_hr),
                    ("EDA rise under stress", rise_eda), ("|resting EDA - others' mean|", dev_eda)]:
        rho, p = spearmanr(v, ba)
        print(f"  {name:30s} rho = {rho:+.2f}  p = {p:.3f}")
    print("With so few subjects, treat p-values as rough guides, not proof.\n")

    write_csv("subjects_week4.csv",
              ["subject", "base_hr", "hr_rise", "base_eda", "eda_rise", "acc", "bal_acc"],
              [[f"S{s}", f"{base_hr[i]:.2f}", f"{rise_hr[i]:.2f}", f"{base_eda[i]:.3f}",
                f"{rise_eda[i]:.3f}", f"{acc[i]:.4f}", f"{ba[i]:.4f}"] for i, s in enumerate(subs)])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for a_, xv, xl in [(ax[0], rise_hr, "HR rise under stress (bpm)"),
                           (ax[1], base_hr, "Resting (baseline) HR (bpm)")]:
            a_.scatter(xv, ba, s=40)
            for i, s in enumerate(subs):
                a_.annotate(f"S{s}", (xv[i], ba[i]), textcoords="offset points", xytext=(4, 4), fontsize=8)
            a_.axhline(0.5, ls="--", lw=0.8, color="gray")
            a_.set_xlabel(xl)
            a_.set_ylabel("LOSO balanced accuracy")
            a_.set_ylim(0.2, 1.05)
        ax[0].set_title("Weak reactors are missed")
        ax[1].set_title("High resting HR is over-called as stress")
        plt.tight_layout()
        plt.savefig("fig_reactivity.png", dpi=130)
        print("saved fig_reactivity.png (dashed line = chance, balanced accuracy 0.5)\n")
    except ImportError:
        print("matplotlib not installed; skipped the figure\n")


# significance tests
def part_tests(X, y, g, seeds=range(10)):
    print("=" * 78)
    print("3. MODEL COMPARISON with Wilcoxon signed-rank tests on per-subject accuracy")
    print("=" * 78)
    det = {
        "majority-class": run_loso3(X, y, g, lambda: Std(MajorityClass())),
        "logreg (MLE)": run_loso3(X, y, g, logreg_factory()),
        "logreg + ridge (CV)": run_loso3(X, y, g, lambda: RidgeCVLogReg()),
    }
    per_subj = {k: accs(v) for k, v in det.items()}
    for name, cls in [("perceptron", Perceptron), ("pocket", Pocket)]:
        mats = np.array([accs(run_loso3(X, y, g, lambda s=s: Std(cls(seed=s)))) for s in seeds])
        per_subj[name] = mats.mean(axis=0)
        overall = mats.mean(axis=1)
        print(f"{name:10s} mean accuracy over {len(list(seeds))} seeds: "
              f"{overall.mean():.3f} (seed-to-seed sd {overall.std():.3f}, "
              f"range {overall.min():.3f} to {overall.max():.3f})")
    print()
    pairs = [("logreg (MLE)", "majority-class"), ("logreg (MLE)", "perceptron"),
             ("pocket", "perceptron"), ("logreg (MLE)", "pocket"),
             ("logreg + ridge (CV)", "logreg (MLE)")]
    print(f"{'A vs B':45s} {'mean diff':>10s} {'A>B / A<B':>10s} {'p':>8s}")
    rows = []
    for a, b in pairs:
        d = per_subj[a] - per_subj[b]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                p = wilcoxon(per_subj[a], per_subj[b]).pvalue
            except ValueError:
                p = float("nan")
        print(f"{a + ' vs ' + b:45s} {d.mean():+10.3f} {int((d > 0).sum()):>5d}/{int((d < 0).sum()):<4d} {p:8.3f}")
        rows.append([a, b, f"{d.mean():+.4f}", int((d > 0).sum()), int((d < 0).sum()), f"{p:.4f}"])
    print(f"\nFive comparisons: a Bonferroni-adjusted threshold is 0.05/5 = 0.01.")
    print("Perceptron/pocket per-subject accuracies are averaged over seeds before testing.\n")
    write_csv("tests_week4.csv", ["A", "B", "mean_diff_acc", "A_better", "B_better", "wilcoxon_p"], rows)


# per-subject normalization
def norm_subject_z(X, g):
    """z-score each subject by their own mean/std over ALL their windows (no labels used,
    but test-subject data is used, so this is transductive)."""
    Xn = X.copy()
    for s in np.unique(g):
        m = g == s
        sd = X[m].std(0)
        sd[sd == 0] = 1.0
        Xn[m] = (X[m] - X[m].mean(0)) / sd
    return Xn


def norm_baseline_cal(X, y, g, n_cal=5):
    """Subtract each subject's mean over their FIRST n_cal baseline windows (a short
    labelled calibration period for the new wearer)."""
    Xn = X.copy()
    for s in np.unique(g):
        idx = np.flatnonzero(g == s)
        cal = idx[y[idx] == 0][:n_cal]
        Xn[idx] = X[idx] - X[cal].mean(0)
    return Xn


def part_norm(X, y, g):
    print("=" * 78)
    print("4. EXTENSION: per-subject normalization (NOT strict LOSO; label clearly in report)")
    print("=" * 78)
    variants = {
        "strict (train-subject stats only)": X,
        "A: per-subject z-score (unlabeled test data)": norm_subject_z(X, g),
        "B: baseline-calibrated (5 labeled baseline windows)": norm_baseline_cal(X, y, g, 5),
    }
    summary = {}
    csv_rows = []
    print(f"{'variant / model':62s} {'acc':>6s} {'F1':>6s} {'bal.acc':>8s}")
    for vname, Xv in variants.items():
        for mname, fac in [("logreg", logreg_factory()), ("logreg+ridge", lambda: RidgeCVLogReg())]:
            rows = run_loso3(Xv, y, g, fac)
            summary[(vname, mname)] = rows
            print(f"{vname[:44] + ' | ' + mname:62s} {accs(rows).mean():6.3f} {f1s(rows).mean():6.3f} "
                  f"{bals(rows).mean():8.3f}")
            for r in rows:
                csv_rows.append([vname, mname, f"S{r['subject']}", f"{r['acc']:.4f}",
                                 f"{r['f1']:.4f}", f"{bal_acc(r):.4f}"])
    subs = np.unique(g)
    print("\nPer-subject accuracy, logreg (MLE):")
    keys = list(variants)
    print(f"{'subj':5s}" + "".join(f"{k[:1] if k[0] in 'AB' else 'strict':>9s}" for k in keys))
    for i, s in enumerate(subs):
        print(f"S{s:<4d}" + "".join(f"{summary[(k, 'logreg')][i]['acc']:9.2f}" for k in keys))
    print("\nA uses unlabeled data from the person being tested; B additionally needs labelled")
    print("baseline windows from that person. Both break the proposal's strict rule, so report")
    print("them as 'how much is lost by never seeing the test person', not as the headline.\n")
    write_csv("norm_week4.csv", ["variant", "model", "subject", "acc", "f1", "bal_acc"], csv_rows)


def main(root):
    X, y, g = build_dataset(root)
    print(f"{X.shape[0]} windows, {len(np.unique(g))} subjects, stress fraction {y.mean():.3f}\n")
    full = part_ablation(X, y, g)
    part_reactivity(X, y, g, full)
    part_tests(X, y, g)
    part_norm(X, y, g)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "WESAD")
