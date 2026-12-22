# Classifying Stress from Wearable Physiological Signals

Stress vs. baseline classification on the public WESAD dataset using classical machine learning models implemented **from scratch in NumPy**, evaluated with strict **leave-one-subject-out (LOSO)** cross-validation and all tuning nested inside the training subjects.

Final project for Northeastern CS6140 (Machine Learning), Fall 2026. Full write-up: [`report/main.pdf`](report/main.pdf).

## Key findings

- **Logistic regression reaches 0.841 mean per-subject accuracy** on people it has never seen, vs. 0.650 for a majority-class baseline (Wilcoxon signed-rank p = 0.004, below the Bonferroni threshold of 0.005 for ten tests).
- **Model choice barely matters.** Perceptron, pocket, ridge, lasso, and EM/RBF features all land between 0.79 and 0.85, with no significant gain over plain logistic regression.
- **Individual differences set the ceiling.** Each subject's heart-rate rise under stress tracks how well they are classified (Spearman ρ = +0.84). The four subjects every model struggles with (S2, S9, S10, S15) have the smallest rises (1.6 to 6.9 bpm).
- **Per-person normalization lifts accuracy to about 0.98.** This uses data from the test person, so it breaks strict LOSO and is an upper bound, not a headline result.

![Balanced accuracy vs. heart-rate rise](figures/report_fig_reactivity.png)

## Results

Mean per-subject accuracy over 15 LOSO folds (434 non-overlapping 60 s windows, 35% stress).

| Model | Accuracy | F1 | Balanced acc. |
|---|---|---|---|
| Majority class | 0.650 | 0.000 | 0.500 |
| Perceptron (seed 0) | 0.788 | 0.684 | 0.780 |
| Pocket (seed 0) | 0.804 | 0.696 | 0.791 |
| Logistic regression (Newton–Raphson MLE) | 0.841 | **0.744** | **0.828** |
| Logistic regression + ridge (nested CV) | 0.841 | 0.707 | 0.814 |
| Ridge + EM/RBF features + original features | **0.846** | 0.736 | 0.823 |
| Ridge + EM/RBF features only | 0.678 | 0.569 | 0.669 |
| Lasso (FISTA, nested CV) | 0.830 | 0.655 | 0.793 |

Averaged over 10 seeds, the perceptron and pocket reach 0.800 and 0.797, so the single-seed gap between them is seed variation.

The same subjects are hard for every model:

![Per-subject accuracy heatmap](figures/report_fig_heatmap.png)

**Which signals matter.** Skin-conductance variability (`eda_std`) and heart rate carry most of the signal: dropping `eda_std` costs the most accuracy (−0.056), and lasso keeps both features in 15 of 15 folds. Temperature adds nothing. Movement features also score well, which may reflect the lab protocol (speaking and moving during the stress task) rather than stress itself.

## Method

1. **Signal pipeline** (`wesad_pipeline.py`): chest-worn RespiBAN signals at 700 Hz (ECG, EDA, temperature, 3-axis accelerometer) → heart rate from a simple R-peak detector (5–15 Hz band-pass, squaring, thresholded peaks) → non-overlapping 60 s windows that are purely baseline or purely stress → 7 features (mean and SD of EDA, temperature, and movement magnitude, plus mean heart rate).
2. **Models**, all implemented from scratch:
   - Logistic regression fit by Newton–Raphson (optional ridge penalty)
   - Perceptron and pocket algorithm
   - Lasso logistic regression by FISTA with adaptive restart
   - Diagonal-covariance Gaussian mixture fit by EM (k-means++ init, restarts), used to build RBF features
3. **Evaluation:** leave-one-subject-out. Penalties and the number of mixture components are chosen by an inner LOSO loop over the 14 training subjects, scored by held-out log-loss. Standardization and mixtures are refit inside every fold, so nothing from the test subject leaks into training.
4. **Analysis:** feature ablation, per-subject reactivity vs. accuracy, paired Wilcoxon tests, an EM cluster diagnostic, and a per-subject normalization extension.

The heart-rate detector was checked visually against raw ECG for S3, S11, and S16 (`results/ecg_checks/`).

## Repository structure

```
.
├── wesad_pipeline.py        # loading, windowing, R-peak heart rate, features, LOSO splits
├── models_week2.py          # Newton–Raphson logistic regression, majority class
├── models_week3.py          # perceptron, pocket, ridge with nested LOSO penalty
├── models_stretch.py        # EM Gaussian mixture + RBF features, lasso (FISTA)
├── analysis_week4.py        # ablation, reactivity, Wilcoxon tests, normalization
├── diagnose.py              # per-subject feature means and all-data coefficients
├── check_ecg.py             # plots ECG with detected R-peaks for one subject
├── check_hr.py              # mean heart rate, baseline vs. stress
├── report_figures/
│   └── make_report_figures.py   # redraws figures/ from recorded results
├── figures/                 # report figures
├── results/                 # console output, CSVs, ECG check plots
├── report/main.pdf          # full write-up
└── requirements.txt
```

## Reproducing the results

**1. Get the data.** WESAD is not included (about 2.5 GB, licensed for non-commercial scientific use). Download it from the [University of Siegen dataset page](https://www.eti.uni-siegen.de/ubicomp/home/datasets/icmi18/) or the [UCI Machine Learning Repository](https://doi.org/10.24432/C57K5T) and unzip it so that `WESAD/S2/S2.pkl` … `WESAD/S17/S17.pkl` sit in the repo root.

**2. Install dependencies** (Python 3).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Run from the repo root.**

| Command | What it does |
|---|---|
| `python wesad_pipeline.py WESAD` | builds the windows and features; prints windows per subject |
| `python check_hr.py` | mean heart rate, baseline vs. stress |
| `python check_ecg.py 16` (also 3, 11) | ECG with detected R-peaks, saves `ecg_check_S<id>.png` |
| `python models_week2.py WESAD [30]` | majority class and logistic regression; `30` = 50% overlapping windows |
| `python models_week3.py WESAD [30]` | perceptron, pocket, ridge; writes `results_week3_*.csv` |
| `python models_stretch.py WESAD` | EM/RBF models, lasso, EM diagnostic; writes `results_stretch.csv` |
| `python analysis_week4.py WESAD` | ablation, reactivity, Wilcoxon tests, normalization; writes CSVs and `fig_reactivity.png` |
| `python diagnose.py` | per-subject means and all-data coefficients |
| `python report_figures/make_report_figures.py` | redraws the figures in `figures/` (no data needed) |

The perceptron and pocket take a `seed`. Tables use seed 0 and the significance tests average seeds 0–9. The EM mixture uses seed 0.

## Limitations

- 15 healthy volunteers in a laboratory stress protocol. The models separate lab-induced stress from baseline and are **not** a clinical stress or emotion detector.
- About 28 windows per subject, so per-subject metrics are noisy.
- With ten model comparisons on 15 subjects, only logistic regression vs. the majority baseline survives correction.
- Binary task only. The three-class extension with amusement was not done, and the overlapping-window robustness run covers logistic regression only.

## Citation for the dataset

Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). Introducing WESAD, a multimodal dataset for wearable stress and affect detection. *Proceedings of the 20th ACM International Conference on Multimodal Interaction*, 400–408.

The full reference list is in `report/main.pdf`.

## Acknowledgments

Kaggle notebooks (*Building Logistic Regression* by redhorse22, *Perceptron Learning Algorithm* by swapnilchaki) and Claude (Anthropic) helped with the choice of models and evaluation strategy. See the AI-use statement in `report/main.pdf`.

## Author

**Marania Fredlaing** – MS Computer Science (HCI), Northeastern University
