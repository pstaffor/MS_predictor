# MS_predictor

Gradient-boosted (GBM) classifier for multiple sclerosis (MS) from serum
antibody reactivity on a 168-peptide array (60 IgG/IgM features). This
repository accompanies the manuscript and lets a reader:

1. **Score the blinded cohort** with the released model (`model.onnx`) and
   obtain the published blinded-cohort predictions, and
2. **Retrain the model** on the training cohort and repeat the
   leave-one-out cross-validation (LOOCV).

---

## Repository contents

| File | Purpose |
|---|---|
| `train.txt` | Training cohort: 425 subjects (201 MS, 224 EBV-seropositive controls), 60 features |
| `test.txt` | Blinded validation cohort: 59 subjects (26 MS, 33 controls), labels included after unblinding |
| `train_ms_gbm.py` | LOOCV training with scikit-learn `GradientBoostingClassifier`; exports `model.onnx` |
| `gbm_params.json` | Locked hyperparameters (see "Model and hyperparameters") |
| `predict_ms.py` | ONNX inference with `onnxruntime`; scores `test.txt` and reports metrics |
| `model.onnx` | Released model (Python GBM, seed 42, trained on all 425 subjects) |
| `features_used.txt` | Ordered feature list expected by `model.onnx` |
| `threshold.txt` | Locked classification threshold (0.5) |
| `requirements.txt` | Pinned package versions |
| `LICENSE` | MIT |

---

## Input data format

Both data files are **tab-delimited** with `asinh`-transformed median
fluorescence intensities (cofactor 1, i.e. `asinh(MFI)`; maximum
`asinh(65535) = 11.78`).

* `ID` — subject identifier. There is one row per subject in both files.
* `class` — `disease` or `healthy`. Training maps `disease` to 1 and every
  other value to 0.
* Feature columns — named `PROTEIN.PROBE.ISOTYPE` (e.g. `EBNA1.4002.IgG`).
  `train_ms_gbm.py` treats every column other than `ID` and `class` as a
  feature. `predict_ms.py` selects columns by the names in
  `features_used.txt`, so column order in `test.txt` does not matter, but
  names must match exactly.

If `test.txt` has a `class` column whose non-empty values are all `healthy`
or `disease`, `predict_ms.py` writes validation metrics. Otherwise it runs
in blinded mode and writes predictions only.

---

## Environment setup (macOS / Linux)

Use an isolated virtual environment so the system Python is untouched. Do
not run `pip` with `sudo`.

```bash
# Create and activate a virtual environment in ./.venv
python3 -m venv .venv
source .venv/bin/activate

# Confirm python and pip now point inside .venv
which python
python --version

# Install the pinned packages
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Results were generated with Python 3.11 on macOS and reproduced with
Python 3.13 on Linux using the versions in `requirements.txt`. Other
package versions may change results slightly.

---

## 1. Score the blinded cohort with the released model

```bash
python predict_ms.py
```

`predict_ms.py` reads `model.onnx`, `features_used.txt` and
`threshold.txt`, and scores `test.txt` from the directory containing the
script.

**Expected result** (`model.onnx` as released, threshold 0.5, n = 59):

| Metric | Value |
|---|---|
| AUC | 0.881 |
| Sensitivity | 0.769 (20/26) |
| Specificity | 0.909 (30/33) |
| PPV / NPV | 0.870 / 0.833 |
| Confusion (TN / FP / FN / TP) | 30 / 3 / 6 / 20 |

---

## 2. Retrain and repeat cross-validation

```bash
python train_ms_gbm.py \
  --train_data train.txt \
  --output_dir outputs_gbm \
  --cv_type LOOCV \
  --threshold 0.5 \
  --gbm_param_path gbm_params.json \
  --seed 42 \
  --n_jobs -1 \
  --parallel_backend processes
```

The LOOCV takes about 2 minutes on 2 cores. Fold *i* is seeded with
`seed + i`, so results do not depend on the number of cores or the order in
which folds finish.

**Outputs** (in `--output_dir`):

* `model.onnx` — model fitted on all 425 subjects. Outputs `[label, proba]`;
  column 1 of `proba` is P(MS).
* `features_used.txt` — ordered feature names.
* `threshold.txt` — classification threshold.
* `loocv_patient_results.tsv` — out-of-fold P(MS) for each subject.
* `metrics.txt` — LOOCV summary metrics.

**Expected LOOCV result** (seed 42, threshold 0.5, n = 425):

| Metric | Value |
|---|---|
| AUC | 0.965 |
| Sensitivity | 0.920 (185/201) |
| Specificity | 0.915 (205/224) |
| Confusion (TN / FP / FN / TP) | 205 / 19 / 16 / 185 |

Retraining with seed 42 regenerates the released `model.onnx`. To score the
cohort with your retrained model, copy `outputs_gbm/model.onnx`,
`features_used.txt` and `threshold.txt` next to `predict_ms.py`.

---

## Model and hyperparameters

The manuscript's locked model is an R `gbm` fitted with `caret`. This
repository releases a scikit-learn re-implementation. Its hyperparameters
were translated from the locked R model:

| R `gbm` | scikit-learn | Value |
|---|---|---|
| `shrinkage` 0.1 | `learning_rate` | 0.08 (adjusted, see below) |
| `n.trees` | `n_estimators` | 200 |
| `interaction.depth` 5 (5 splits per tree) | `max_leaf_nodes` (no `max_depth` cap) | 6 |
| `n.minobsinnode` | `min_samples_leaf` | 10 |
| `bag.fraction` 0.5 | `subsample` | 0.5 |
| (no column sampling) | `max_features` | `null` (all features) |

The learning rate was adjusted from 0.1 to 0.08 to bring the Python LOOCV
closest to the R LOOCV. The blinded cohort was not used to choose any
parameter. The threshold (0.5) and seed (27) were fixed in advance.

**Run-to-run variation.** On a blinded cohort of 59 subjects, one subject
changes sensitivity by about 4 points and specificity by about 3. Refitting
the final model with seeds 0–99 gives a blinded AUC of mean 0.890
(SD 0.009, 2.5–97.5th percentile 0.872–0.904). Sensitivity ranged from 20
to 23 of 26 and specificity from 27 to 30 of 33. The published R result
(AUC 0.892, 22/26, 30/33) lies near the center of this range.

---

## Citation

If you use this code or data, please cite the accompanying manuscript
(citation to be added on publication).
