import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def trapezoid_integral(values, coordinates):
    """Integrate samples with the NumPy 1.26/2.x trapezoid API."""
    implementation = getattr(np, "trapezoid", None)
    if implementation is None:
        implementation = np.trapz
    return float(implementation(values, coordinates))


def compute_binary_metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "auc": roc_auc_score(labels, probabilities) if len(set(labels.tolist())) > 1 else float("nan"),
        "accuracy": accuracy_score(labels, predictions),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def classify_error(label, prediction):
    if label == 1 and prediction == 1:
        return "TP"
    if label == 0 and prediction == 0:
        return "TN"
    if label == 0 and prediction == 1:
        return "FP"
    return "FN"
