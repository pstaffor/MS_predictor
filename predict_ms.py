"""
predict_ms.py
ONNX inference for the MS peptide-array classifier — no XGBoost at runtime.

Companion to train_ms.py. Loads model.onnx (produced by onnxmltools in training)
via onnxruntime, scores test.txt, and — if a valid 'class' column is present —
writes validation metrics. Handles the MS feature panels (50/60/336) transparently
because the feature list is read from features_used.txt.

  - Loads model.onnx via onnxruntime instead of model.pkl via joblib
  - XGBoost is no longer a runtime dependency
  - Input is cast to float32 (required by the ONNX graph)
  - Output parsing is robust to 1-D and 2-D ONNX probability arrays
  - Technical replicates (duplicate IDs), if ever present, are averaged to
    patient level; the MS cohort is typically one row per subject.

Requirements:
  pip install onnxruntime numpy pandas scikit-learn
"""

import os
import sys
import time


def get_executable_dir():
    """Return directory containing the executable (or script when running as .py)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def get_resource_path(relative_path):
    """Resolve bundled-resource path (PyInstaller _MEIPASS or CWD fallback)."""
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


# ── Wait for test.txt drop ────────────────────────────────────────────────────
executable_dir = get_executable_dir()
test_file_path = os.path.join(executable_dir, "test.txt")

print(f"Looking for test.txt in: {executable_dir}")
while not os.path.isfile(test_file_path):
    print("Waiting for test.txt …")
    time.sleep(5)
print("test.txt found. Proceeding with prediction …")

# ── Imports (after wait so startup is fast) ───────────────────────────────────
import numpy as np
import pandas as pd
import onnxruntime as rt
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)


# ── ONNX inference helper ─────────────────────────────────────────────────────

def onnx_predict_proba(session: rt.InferenceSession, X: np.ndarray) -> np.ndarray:
    """
    Run ONNX inference and return a 1-D probability array P(disease).

    XGBoost native ONNX (binary:logistic) emits one output:
      shape (n,)   — raw sigmoid probabilities
    Some builds emit two outputs (label, proba) or (n, 2) arrays.
    This function normalises all three cases.
    """
    input_name = session.get_inputs()[0].name
    outputs    = session.run(None, {input_name: X.astype(np.float32)})

    if len(outputs) == 1:
        arr = np.asarray(outputs[0])
        if arr.ndim == 2:
            # shape (n, 2) → take class-1 column
            return arr[:, 1].astype(float)
        return arr.astype(float)           # shape (n,)

    # Two outputs: [labels, probabilities]
    proba = np.asarray(outputs[1])
    if proba.ndim == 2:
        return proba[:, 1].astype(float)
    return proba.astype(float)


# ── Main prediction logic ─────────────────────────────────────────────────────

def predict_with_optional_validation(test_data_path: str,
                                     output_file: str = "predictions.txt"):
    """
    Score test data using the bundled ONNX model.

    * If 'class' column is present and contains only 'disease'/'healthy',
      validation metrics are calculated.
    * Technical replicates (duplicate IDs) are averaged to patient level.
    """
    try:
        # --- Load model artifacts -------------------------------------------
        print("Loading ONNX model …")
        session = rt.InferenceSession(get_resource_path("model.onnx"))

        print("Loading features …")
        with open(get_resource_path("features_used.txt")) as fh:
            features = [line.strip() for line in fh if line.strip()]

        print("Loading threshold …")
        with open(get_resource_path("threshold.txt")) as fh:
            threshold = float(fh.read().strip())

        print(f"Threshold : {threshold}")
        print(f"Features  : {features}")

        # --- Load test data -------------------------------------------------
        print(f"\nLoading test data: {test_data_path}")
        test_data = pd.read_csv(test_data_path, sep="\t")
        print(f"Shape   : {test_data.shape}")
        print(f"Columns : {list(test_data.columns)}")

        # --- Detect validated vs blinded mode --------------------------------
        has_true_classes = False
        if "class" in test_data.columns:
            print("\n'class' column detected — checking validity …")
            unique_classes = test_data["class"].dropna().unique()
            print(f"  Classes found: {unique_classes}")
            valid = all(c in ("healthy", "disease") for c in unique_classes)
            if not valid:
                print(
                    f"WARNING: class column contains values outside "
                    f"{{disease, healthy}}: {unique_classes}\n"
                    "  → Treating as blinded data; validation metrics skipped."
                )
            else:
                print("  Valid class labels — validation metrics will be computed.")
                has_true_classes = True
        else:
            print("\nNo 'class' column — blinded prediction mode.")

        # --- Verify feature availability ------------------------------------
        missing = [f for f in features if f not in test_data.columns]
        if missing:
            raise ValueError(f"Missing features in test data: {missing}")

        # --- Technical-replicate detection ----------------------------------
        has_replicates = "ID" in test_data.columns and test_data["ID"].duplicated().any()
        if has_replicates:
            n_unique = test_data["ID"].nunique()
            print(
                f"\nTechnical replicates detected:"
                f"  {n_unique} unique IDs / {len(test_data)} total rows"
                f"  ({len(test_data) / n_unique:.2f} avg replicates)"
            )

        # --- Inference ------------------------------------------------------
        X_test  = test_data[features].values.astype(np.float32)
        print(f"\nFeature matrix shape: {X_test.shape}")
        print("Running ONNX inference …")

        y_probs       = onnx_predict_proba(session, X_test)   # 1-D, P(disease)
        y_pred_binary = (y_probs >= threshold).astype(int)
        label_map     = {0: "healthy", 1: "disease"}
        y_pred_labels = [label_map[p] for p in y_pred_binary]

        # --- Sample-level output --------------------------------------------
        results = pd.DataFrame(
            {
                "ID":                  test_data["ID"].values,
                "Predicted_Class":     y_pred_labels,
                "Probability_Disease": y_probs,
                "Threshold":           threshold,
            }
        )
        if "class" in test_data.columns:
            results["True_Class"] = test_data["class"].values

        output_path = os.path.join(executable_dir, output_file)
        results.to_csv(output_path, sep="\t", index=False)
        print(f"\nSample-level predictions saved: {output_path}")
        print(
            f"  {y_pred_binary.sum()} disease  /  "
            f"{len(y_pred_binary) - y_pred_binary.sum()} healthy"
        )

        # --- Patient-level consolidation (replicates present) ---------------
        if has_replicates:
            print("\n" + "=" * 70)
            print("Consolidating to patient level (averaging replicates)")
            print("=" * 70)

            pt = test_data[["ID"]].copy()
            pt["Probability_Disease"] = y_probs
            if "class" in test_data.columns:
                pt["True_Class"] = test_data["class"].values

            agg         = pt.groupby("ID")["Probability_Disease"].mean().reset_index()
            agg.columns = ["ID", "Probability_Disease"]

            if "class" in test_data.columns:
                agg = agg.merge(
                    pt.groupby("ID")["True_Class"].first().reset_index(), on="ID"
                )

            agg["Predicted_Class"] = (agg["Probability_Disease"] >= threshold).map(
                label_map
            )
            agg["Threshold"] = threshold

            col_order = ["ID", "Predicted_Class", "Probability_Disease", "Threshold"]
            if "True_Class" in agg.columns:
                col_order.append("True_Class")

            patient_out = os.path.join(executable_dir, "predictions_patient_level.txt")
            agg[col_order].to_csv(patient_out, sep="\t", index=False)
            print(f"Patient-level predictions saved: {patient_out}")

            n_dis = (agg["Predicted_Class"] == "disease").sum()
            print(f"  {n_dis} disease  /  {len(agg) - n_dis} healthy")

            # Validation metrics at patient level
            if has_true_classes:
                _write_metrics(
                    y_true=(agg["True_Class"] == "disease").astype(int).values,
                    y_prob=agg["Probability_Disease"].values,
                    threshold=threshold,
                    n_label=f"{len(agg)} patients",
                    header="PATIENT-LEVEL VALIDATION METRICS",
                    out_dir=executable_dir,
                )

        elif has_true_classes:
            # Sample-level metrics (no replicates)
            _write_metrics(
                y_true=(test_data["class"] == "disease").astype(int).values,
                y_prob=y_probs,
                threshold=threshold,
                n_label=f"{len(test_data)} samples",
                header="SAMPLE-LEVEL VALIDATION METRICS",
                out_dir=executable_dir,
            )

        print("\n" + "=" * 70)
        print("Prediction complete!")
        print("=" * 70)

    except Exception as exc:
        print(f"\nError during prediction: {exc}")
        import traceback
        traceback.print_exc()
        raise


# ── Metrics helper ────────────────────────────────────────────────────────────

def _write_metrics(y_true, y_prob, threshold, n_label, header, out_dir):
    """Calculate, print, and save classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_prob)
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    lines = [
        header,
        "=" * 50,
        f"N           : {n_label}",
        f"Threshold   : {threshold}",
        "",
        f"Accuracy    : {acc:.4f}",
        f"AUC         : {auc:.4f}",
        f"Sensitivity : {rec:.4f}",
        f"Specificity : {spec:.4f}",
        f"PPV         : {prec:.4f}",
        f"NPV         : {npv:.4f}",
        f"F1 Score    : {f1:.4f}",
        "",
        "Confusion Matrix:",
        "                  Predicted Negative  Predicted Positive",
        f"Actual Negative        {tn:6d}              {fp:6d}",
        f"Actual Positive        {fn:6d}              {tp:6d}",
    ]

    body = "\n".join(lines)
    print("\n" + "=" * 70)
    print(body)

    metrics_path = os.path.join(out_dir, "validation_metrics.txt")
    with open(metrics_path, "w") as fh:
        fh.write(body + "\n")
    print(f"\nValidation metrics saved: {metrics_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    predict_with_optional_validation(test_file_path)
