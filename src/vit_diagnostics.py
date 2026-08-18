"""Independent concept validation and frozen-ViT head diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class DiagnosticFrames:
    train: pd.DataFrame
    validation: pd.DataFrame
    holdout: pd.DataFrame


@dataclass
class ConceptModels:
    linear: Pipeline
    car: Pipeline
    linear_cv_auc: float
    car_cv_auc: float
    cav: np.ndarray


@dataclass
class FittedHead:
    name: str
    estimator: object
    train_probabilities: np.ndarray
    metadata: dict[str, object]


def make_diagnostic_frames(
    root: str | Path,
    train_size: int,
    val_size: int,
    holdout_size: int,
    seed: int,
    holdout_seed: int,
) -> DiagnosticFrames:
    """Reproduce the task split and sample a disjoint untouched holdout."""
    frame = pd.read_csv(Path(root) / "train_labels.csv")
    task_size = int(train_size) + int(val_size)
    if task_size + int(holdout_size) > len(frame):
        raise ValueError("Requested train, validation, and holdout exceed the labels table")

    task_frame, unused = train_test_split(
        frame,
        train_size=task_size,
        stratify=frame["label"],
        random_state=seed,
    )
    train, validation = train_test_split(
        task_frame,
        train_size=train_size,
        test_size=val_size,
        stratify=task_frame["label"],
        random_state=seed,
    )
    holdout, _ = train_test_split(
        unused,
        train_size=holdout_size,
        stratify=unused["label"],
        random_state=holdout_seed,
    )
    result = DiagnosticFrames(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        holdout=holdout.reset_index(drop=True),
    )
    assert_disjoint_ids(result.train, result.validation, result.holdout)
    return result


def assert_disjoint_ids(*frames: pd.DataFrame) -> None:
    id_sets = [set(frame["id"].astype(str)) for frame in frames]
    for first in range(len(id_sets)):
        if len(id_sets[first]) != len(frames[first]):
            raise ValueError(f"Duplicate IDs inside split {first}")
        for second in range(first + 1, len(id_sets)):
            overlap = id_sets[first].intersection(id_sets[second])
            if overlap:
                raise ValueError(
                    f"Splits {first} and {second} overlap by {len(overlap)} image IDs"
                )


def vit_head_input(
    model: torch.nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact post-encoder CLS vector consumed by a torchvision ViT head."""
    tokens = model._process_input(images)
    class_token = model.class_token.expand(images.shape[0], -1, -1)
    tokens = torch.cat([class_token, tokens], dim=1)
    encoded = model.encoder(tokens)
    embeddings = encoded[:, 0]
    return embeddings, model.heads(embeddings)


def reconstructed_head_logits(
    model: torch.nn.Module, embeddings: torch.Tensor
) -> torch.Tensor:
    head = model.heads.head
    return torch.nn.functional.linear(embeddings, head.weight, head.bias)


def compute_concept_thresholds(
    scored_train: pd.DataFrame, concepts: Sequence[str]
) -> pd.DataFrame:
    rows = []
    for concept in concepts:
        scores = scored_train[concept].to_numpy(dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite proxy scores for {concept}")
        q20, q40, q60, q80 = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
        if not q20 < q80:
            raise ValueError(f"The outer thresholds collapse for {concept}")
        rows.append(
            {
                "concept": concept,
                "q20": float(q20),
                "q40": float(q40),
                "q60": float(q60),
                "q80": float(q80),
            }
        )
    return pd.DataFrame(rows)


def concept_band_labels(
    scores: Iterable[float], thresholds: pd.Series | dict, band: str
) -> np.ndarray:
    """Assign low/high labels for predeclared extreme or moderate score bands."""
    values = np.asarray(scores, dtype=np.float64)
    q20 = float(thresholds["q20"])
    q40 = float(thresholds["q40"])
    q60 = float(thresholds["q60"])
    q80 = float(thresholds["q80"])
    labels = np.full(len(values), -1, dtype=np.int64)
    if band == "extreme":
        low = values <= q20
        high = values >= q80
    elif band == "moderate":
        low = (values > q20) & (values <= q40)
        high = (values >= q60) & (values < q80)
    else:
        raise ValueError("band must be 'extreme' or 'moderate'")
    if np.any(low & high):
        raise ValueError(f"Concept bands overlap for {band}")
    labels[low] = 0
    labels[high] = 1
    return labels


def build_balanced_concept_bank(
    scored_train: pd.DataFrame,
    concept: str,
    thresholds: pd.Series | dict,
    max_per_cell: int,
    seed: int,
) -> pd.DataFrame:
    """Balance concept side across task labels without changing train thresholds."""
    bank = scored_train[["id", "label", concept]].copy()
    bank = bank.rename(columns={concept: "proxy_score"})
    bank["concept_label"] = concept_band_labels(
        bank["proxy_score"], thresholds, band="extreme"
    )
    bank = bank[bank["concept_label"] >= 0]
    sizes = bank.groupby(["concept_label", "label"]).size()
    required = pd.MultiIndex.from_product([[0, 1], [0, 1]])
    if not required.isin(sizes.index).all():
        raise ValueError(f"Missing a concept/task-label cell for {concept}")
    per_cell = min(int(max_per_cell), int(sizes.loc[required].min()))
    if per_cell < 2:
        raise ValueError(f"Too few balanced examples for {concept}")

    parts = []
    for offset, ((concept_label, task_label), group) in enumerate(
        bank.groupby(["concept_label", "label"], sort=True)
    ):
        selected = group.sample(n=per_cell, random_state=seed + offset)
        parts.append(selected)
    result = pd.concat(parts, ignore_index=True)
    result["concept"] = concept
    return result[["id", "label", "concept", "concept_label", "proxy_score"]]


def fit_independent_concept_models(
    activations: np.ndarray,
    labels: np.ndarray,
    seed: int,
    cv_folds: int = 3,
    n_jobs: int = 1,
) -> ConceptModels:
    x = np.asarray(activations, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    linear_search = GridSearchCV(
        Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "probe",
                    LinearSVC(
                        class_weight="balanced",
                        dual="auto",
                        max_iter=20000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        {"probe__C": [0.001, 0.01, 0.1, 1.0]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    car_search = GridSearchCV(
        Pipeline(
            [
                ("scale", StandardScaler()),
                ("probe", SVC(kernel="rbf", class_weight="balanced")),
            ]
        ),
        {
            "probe__C": [0.1, 1.0, 10.0],
            "probe__gamma": ["scale", 0.001],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    linear_search.fit(x, y)
    car_search.fit(x, y)

    linear = linear_search.best_estimator_
    scaler: StandardScaler = linear.named_steps["scale"]
    classifier: LinearSVC = linear.named_steps["probe"]
    cav = classifier.coef_[0] / np.maximum(scaler.scale_, 1e-12)
    cav /= max(float(np.linalg.norm(cav)), 1e-12)
    return ConceptModels(
        linear=linear,
        car=car_search.best_estimator_,
        linear_cv_auc=float(linear_search.best_score_),
        car_cv_auc=float(car_search.best_score_),
        cav=cav.astype(np.float32),
    )


def expected_calibration_error(
    labels: Iterable[int], probabilities: Iterable[float], n_bins: int = 15
) -> float:
    y = np.asarray(labels, dtype=np.int64)
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    boundaries = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_ids = np.digitize(probabilities, boundaries[1:-1], right=True)
    ece = 0.0
    for bin_id in range(int(n_bins)):
        mask = bin_ids == bin_id
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(y[mask].mean()) - float(probabilities[mask].mean())
            )
    return float(ece)


def optimal_balanced_threshold(
    labels: Iterable[int], scores: Iterable[float]
) -> float:
    y = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    fpr, tpr, thresholds = roc_curve(y, values)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    candidates = np.flatnonzero(finite)
    best = candidates[int(np.argmax((tpr - fpr)[finite]))]
    return float(thresholds[best])


def binary_metrics(
    labels: Iterable[int],
    probabilities: Iterable[float],
    threshold: float,
    ece_bins: int = 15,
) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y, probabilities)),
        "ap": float(average_precision_score(y, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "ece": expected_calibration_error(y, probabilities, n_bins=ece_bins),
    }


def concept_metrics(
    labels: Iterable[int], decision_scores: Iterable[float]
) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(decision_scores, dtype=np.float64)
    return {
        "auc": float(roc_auc_score(y, scores)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, (scores >= 0.0).astype(np.int64))
        ),
    }


def _stratified_bootstrap_indices(
    labels: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    parts = []
    for value in np.unique(labels):
        indexes = np.flatnonzero(labels == value)
        parts.append(rng.choice(indexes, size=len(indexes), replace=True))
    return np.concatenate(parts)


def bootstrap_ci(
    first: Iterable[float],
    second: Iterable[float],
    metric: Callable[[np.ndarray, np.ndarray], float],
    repetitions: int,
    seed: int,
    strata: Iterable[int] | None = None,
) -> tuple[float, float]:
    first_array = np.asarray(first)
    second_array = np.asarray(second)
    if len(first_array) != len(second_array):
        raise ValueError("Bootstrap inputs must have the same length")
    strata_array = None if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    values = np.empty(int(repetitions), dtype=np.float64)
    for repeat in range(int(repetitions)):
        if strata_array is None:
            indexes = rng.integers(0, len(first_array), size=len(first_array))
        else:
            indexes = _stratified_bootstrap_indices(strata_array, rng)
        values[repeat] = metric(first_array[indexes], second_array[indexes])
    return tuple(np.percentile(values, [2.5, 97.5]).astype(float))


def paired_bootstrap_difference(
    labels: Iterable[int],
    reference: Iterable[float],
    candidate: Iterable[float],
    metric: Callable[[np.ndarray, np.ndarray], float],
    repetitions: int,
    seed: int,
) -> tuple[float, float, float]:
    y = np.asarray(labels, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    rng = np.random.default_rng(seed)
    differences = np.empty(int(repetitions), dtype=np.float64)
    for repeat in range(int(repetitions)):
        indexes = _stratified_bootstrap_indices(y, rng)
        differences[repeat] = metric(y[indexes], candidate[indexes]) - metric(
            y[indexes], reference[indexes]
        )
    estimate = metric(y, candidate) - metric(y, reference)
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(estimate), float(low), float(high)


def spearman_value(proxy_scores: Iterable[float], decisions: Iterable[float]) -> float:
    result = spearmanr(proxy_scores, decisions)
    return float(result.statistic)


def fit_logistic_head(
    activations: np.ndarray,
    labels: np.ndarray,
    seed: int,
    cv_folds: int = 5,
    n_jobs: int = 1,
) -> FittedHead:
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = GridSearchCV(
        Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "head",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        {"head__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(activations, labels)
    estimator = search.best_estimator_
    train_probabilities = cross_val_predict(
        estimator,
        activations,
        labels,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    return FittedHead(
        name="logistic_regression",
        estimator=estimator,
        train_probabilities=train_probabilities,
        metadata={
            "cv_auc": float(search.best_score_),
            "best_params": search.best_params_,
            "threshold_probabilities": "out_of_fold",
        },
    )


def fit_knn_head(
    activations: np.ndarray,
    labels: np.ndarray,
    seed: int,
    tuning_size: int = 4000,
    cv_folds: int = 3,
    n_jobs: int = 1,
) -> FittedHead:
    x = np.asarray(activations, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if tuning_size < len(y):
        tuning_indexes, _ = train_test_split(
            np.arange(len(y)),
            train_size=tuning_size,
            stratify=y,
            random_state=seed,
        )
        x_tune, y_tune = x[tuning_indexes], y[tuning_indexes]
    else:
        x_tune, y_tune = x, y
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    minimum_fold_train = len(y_tune) - int(np.ceil(len(y_tune) / cv_folds))
    neighbor_grid = [value for value in (5, 11, 21, 51) if value <= minimum_fold_train]
    if not neighbor_grid:
        neighbor_grid = [max(1, minimum_fold_train)]
    search = GridSearchCV(
        Pipeline(
            [
                ("normalize", Normalizer(norm="l2")),
                (
                    "head",
                    KNeighborsClassifier(
                        metric="cosine", algorithm="brute", weights="distance"
                    ),
                ),
            ]
        ),
        {"head__n_neighbors": neighbor_grid},
        scoring="roc_auc",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(x_tune, y_tune)
    estimator = clone(search.best_estimator_).fit(x, y)
    out_of_fold_probabilities = cross_val_predict(
        estimator,
        x,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    return FittedHead(
        name="knn",
        estimator=estimator,
        train_probabilities=out_of_fold_probabilities,
        metadata={
            "cv_auc": float(search.best_score_),
            "best_params": search.best_params_,
            "tuning_size": int(len(y_tune)),
            "threshold_probabilities": "out_of_fold",
        },
    )


class SmallEmbeddingMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(1)


def _mlp_probabilities(
    model: nn.Module,
    activations: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(activations), batch_size):
            batch = torch.from_numpy(activations[start : start + batch_size]).to(device)
            outputs.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(outputs)


def _train_mlp(
    activations: np.ndarray,
    labels: np.ndarray,
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    seed: int,
    device: torch.device,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    patience: int = 8,
) -> tuple[SmallEmbeddingMLP, int]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SmallEmbeddingMLP(input_dim, hidden_dim, dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    negatives = max(int((labels == 0).sum()), 1)
    positives = max(int((labels == 1).sum()), 1)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / positives], device=device)
    )
    dataset = TensorDataset(
        torch.from_numpy(activations), torch.from_numpy(labels.astype(np.float32))
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    best_loss = float("inf")
    best_epoch = int(epochs)
    best_state = None
    stale = 0
    for epoch in range(1, int(epochs) + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        if validation is None:
            continue
        val_x, val_y = validation
        val_probabilities = _mlp_probabilities(model, val_x, device)
        eps = 1e-7
        val_loss = -np.mean(
            val_y * np.log(np.clip(val_probabilities, eps, 1 - eps))
            + (1 - val_y) * np.log(np.clip(1 - val_probabilities, eps, 1 - eps))
        )
        if val_loss < best_loss - 1e-5:
            best_loss = float(val_loss)
            best_epoch = epoch
            stale = 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def fit_mlp_ensemble(
    activations: np.ndarray,
    labels: np.ndarray,
    prediction_sets: dict[str, np.ndarray],
    seeds: Sequence[int],
    device: torch.device,
    hidden_dim: int = 128,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    batch_size: int = 256,
    max_epochs: int = 60,
    patience: int = 8,
    dev_fraction: float = 0.15,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, object]]:
    x = np.asarray(activations, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    train_predictions = []
    output_predictions = {name: [] for name in prediction_sets}
    selected_epochs = []
    threshold_labels = []
    threshold_probabilities = []

    for seed in seeds:
        fit_indexes, dev_indexes = train_test_split(
            np.arange(len(y)),
            test_size=dev_fraction,
            stratify=y,
            random_state=int(seed),
        )
        inner_scaler = StandardScaler().fit(x[fit_indexes])
        x_fit = inner_scaler.transform(x[fit_indexes]).astype(np.float32)
        x_dev = inner_scaler.transform(x[dev_indexes]).astype(np.float32)
        inner_model, best_epoch = _train_mlp(
            x_fit,
            y[fit_indexes],
            input_dim=x.shape[1],
            hidden_dim=hidden_dim,
            dropout=dropout,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=max_epochs,
            seed=int(seed),
            device=device,
            validation=(x_dev, y[dev_indexes]),
            patience=patience,
        )
        selected_epochs.append(int(best_epoch))
        threshold_labels.append(y[dev_indexes])
        threshold_probabilities.append(
            _mlp_probabilities(inner_model, x_dev, device)
        )
        del inner_model

        scaler = StandardScaler().fit(x)
        x_scaled = scaler.transform(x).astype(np.float32)
        model, _ = _train_mlp(
            x_scaled,
            y,
            input_dim=x.shape[1],
            hidden_dim=hidden_dim,
            dropout=dropout,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=best_epoch,
            seed=int(seed) + 1000,
            device=device,
            validation=None,
            patience=patience,
        )
        train_predictions.append(_mlp_probabilities(model, x_scaled, device))
        for name, values in prediction_sets.items():
            transformed = scaler.transform(values).astype(np.float32)
            output_predictions[name].append(
                _mlp_probabilities(model, transformed, device)
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    train_mean = np.mean(np.stack(train_predictions), axis=0)
    output_mean = {
        name: np.mean(np.stack(values), axis=0)
        for name, values in output_predictions.items()
    }
    return train_mean, output_mean, {
        "seeds": [int(seed) for seed in seeds],
        "selected_epochs": selected_epochs,
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "operating_threshold": optimal_balanced_threshold(
            np.concatenate(threshold_labels), np.concatenate(threshold_probabilities)
        ),
        "threshold_probabilities": "inner_development",
    }
