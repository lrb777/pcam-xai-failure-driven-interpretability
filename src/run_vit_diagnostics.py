"""Run independent concept validation and frozen-backbone head diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str((Path.cwd() / ".cache" / "torch").resolve()))

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import HistopathologyDataset, make_transforms
from models import build_vit_b16
from vit_diagnostics import (
    binary_metrics,
    bootstrap_ci,
    build_balanced_concept_bank,
    compute_concept_thresholds,
    concept_band_labels,
    concept_metrics,
    expected_calibration_error,
    fit_independent_concept_models,
    fit_knn_head,
    fit_logistic_head,
    fit_mlp_ensemble,
    make_diagnostic_frames,
    optimal_balanced_threshold,
    paired_bootstrap_difference,
    reconstructed_head_logits,
    spearman_value,
    vit_head_input,
)
from vit_interpretability import PROXY_CONCEPTS, visual_proxy_scores


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_vit_b16(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def score_proxy_frame(
    frame: pd.DataFrame,
    image_dir: Path,
    concepts: tuple[str, ...],
    output_path: Path,
) -> pd.DataFrame:
    if output_path.exists():
        cached = pd.read_csv(output_path)
        if cached["id"].astype(str).tolist() == frame["id"].astype(str).tolist():
            if set(concepts).issubset(cached.columns):
                print(f"proxy cache: {output_path}")
                return cached

    rows = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc=output_path.stem):
        with Image.open(image_dir / f"{row.id}.tif") as image:
            scores = visual_proxy_scores(image.convert("RGB"))
        rows.append({"id": str(row.id), "label": int(row.label), **scores})
    scored = pd.DataFrame(rows)
    scored.to_csv(output_path, index=False)
    return scored


def _load_embedding_cache(path: Path, frame: pd.DataFrame) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as cached:
            result = {key: cached[key].copy() for key in cached.files}
    except (OSError, ValueError):
        return None
    expected_ids = frame["id"].astype(str).to_numpy()
    if not np.array_equal(result.get("ids"), expected_ids):
        return None
    if result.get("embeddings", np.empty((0, 0))).shape[0] != len(frame):
        return None
    print(f"embedding cache: {path}")
    return result


def extract_embeddings(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    image_dir: Path,
    transform,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    output_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    cached = _load_embedding_cache(output_path, frame)
    if cached is not None:
        return cached, {
            "head_reconstruction_max_abs_diff": float(
                cached["head_reconstruction_max_abs_diff"][0]
            ),
            "full_forward_max_abs_diff": float(cached["full_forward_max_abs_diff"][0]),
        }

    dataset = HistopathologyDataset(frame, image_dir=image_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    all_ids, all_labels, all_embeddings, all_logits = [], [], [], []
    reconstruction_diff = 0.0
    full_forward_diff = 0.0
    with torch.no_grad():
        for batch_index, (images, labels, ids) in enumerate(
            tqdm(loader, desc=f"embeddings:{output_path.stem}")
        ):
            images = images.to(device, non_blocking=True)
            embeddings, logits = vit_head_input(model, images)
            reconstructed = reconstructed_head_logits(model, embeddings)
            reconstruction_diff = max(
                reconstruction_diff,
                float((logits - reconstructed).abs().max().detach().cpu()),
            )
            if batch_index == 0:
                direct_logits = model(images)
                full_forward_diff = float(
                    (direct_logits - logits).abs().max().detach().cpu()
                )
            all_ids.extend(str(sample_id) for sample_id in ids)
            all_labels.extend(labels.numpy().astype(np.int64).tolist())
            all_embeddings.append(embeddings.detach().cpu().numpy().astype(np.float32))
            all_logits.append(logits[:, 0].detach().cpu().numpy().astype(np.float32))

    result = {
        "ids": np.asarray(all_ids),
        "labels": np.asarray(all_labels, dtype=np.int64),
        "embeddings": np.concatenate(all_embeddings, axis=0),
        "logits": np.concatenate(all_logits, axis=0),
        "probabilities": torch.sigmoid(
            torch.from_numpy(np.concatenate(all_logits, axis=0))
        ).numpy(),
        "head_reconstruction_max_abs_diff": np.asarray([reconstruction_diff]),
        "full_forward_max_abs_diff": np.asarray([full_forward_diff]),
    }
    if result["ids"].tolist() != frame["id"].astype(str).tolist():
        raise RuntimeError("Embedding extraction changed the input row order")
    np.savez(output_path, **result)
    return result, {
        "head_reconstruction_max_abs_diff": reconstruction_diff,
        "full_forward_max_abs_diff": full_forward_diff,
    }


def activation_lookup(cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(zip(cache["ids"].astype(str), cache["embeddings"], strict=True))


def _concept_metric_row(
    concept: str,
    model_name: str,
    band: str,
    task_stratum: str,
    metric_name: str,
    estimate: float,
    ci: tuple[float, float],
    labels: np.ndarray,
) -> dict[str, object]:
    return {
        "concept": concept,
        "model": model_name,
        "band": band,
        "task_stratum": task_stratum,
        "metric": metric_name,
        "estimate": float(estimate),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "n": int(len(labels)),
        "n_low": int((labels == 0).sum()),
        "n_high": int((labels == 1).sum()),
    }


def run_concept_validation(
    cfg: dict,
    train_scores: pd.DataFrame,
    holdout_scores: pd.DataFrame,
    train_cache: dict[str, np.ndarray],
    holdout_cache: dict[str, np.ndarray],
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    settings = cfg["concept_validation"]
    concepts = tuple(settings.get("names", PROXY_CONCEPTS))
    thresholds = compute_concept_thresholds(train_scores, concepts)
    thresholds.to_csv(output_dir / "concept_thresholds.csv", index=False)
    threshold_by_concept = thresholds.set_index("concept")
    train_activations = activation_lookup(train_cache)
    holdout_activations = holdout_cache["embeddings"]
    bootstrap_repetitions = int(settings["bootstrap_repetitions"])
    permutation_repetitions = int(settings.get("permutation_repetitions", 0))
    min_per_side = int(settings["min_eval_per_side"])
    seed = int(cfg["seed"])

    metric_rows, prediction_rows, bank_rows = [], [], []
    probe_rows, permutation_rows = [], []
    cav_dir = output_dir / "cavs"
    cav_dir.mkdir(exist_ok=True)

    for concept_index, concept in enumerate(concepts):
        print(f"concept {concept_index + 1}/{len(concepts)}: {concept}")
        concept_seed = seed + concept_index * 100
        threshold = threshold_by_concept.loc[concept]
        bank = build_balanced_concept_bank(
            train_scores,
            concept=concept,
            thresholds=threshold,
            max_per_cell=int(settings["max_train_per_cell"]),
            seed=concept_seed,
        )
        bank_rows.append(bank)
        x_train = np.stack(
            [train_activations[str(sample_id)] for sample_id in bank["id"]]
        )
        y_train = bank["concept_label"].to_numpy(dtype=np.int64)
        models = fit_independent_concept_models(
            x_train,
            y_train,
            seed=concept_seed,
            cv_folds=int(settings["cv_folds"]),
            n_jobs=int(settings.get("n_jobs", 1)),
        )
        np.save(cav_dir / f"{concept}.npy", models.cav)
        probe_rows.append(
            {
                "concept": concept,
                "train_n": int(len(bank)),
                "linear_cv_auc": models.linear_cv_auc,
                "car_cv_auc": models.car_cv_auc,
                "linear_params": json.dumps(
                    models.linear.get_params(deep=False), default=str, sort_keys=True
                ),
                "linear_C": float(models.linear.named_steps["probe"].C),
                "car_C": float(models.car.named_steps["probe"].C),
                "car_gamma": str(models.car.named_steps["probe"].gamma),
            }
        )

        proxy = holdout_scores[concept].to_numpy(dtype=np.float64)
        task_labels = holdout_scores["label"].to_numpy(dtype=np.int64)
        linear_scores = models.linear.decision_function(holdout_activations)
        car_scores = models.car.decision_function(holdout_activations)
        extreme_labels = concept_band_labels(proxy, threshold, "extreme")
        moderate_labels = concept_band_labels(proxy, threshold, "moderate")
        for index, sample_id in enumerate(holdout_scores["id"].astype(str)):
            prediction_rows.append(
                {
                    "id": sample_id,
                    "task_label": int(task_labels[index]),
                    "concept": concept,
                    "proxy_score": float(proxy[index]),
                    "extreme_label": int(extreme_labels[index]),
                    "moderate_label": int(moderate_labels[index]),
                    "cav_score": float(linear_scores[index]),
                    "car_score": float(car_scores[index]),
                }
            )

        for model_offset, (model_name, decisions) in enumerate(
            (("CAV", linear_scores), ("CAR", car_scores))
        ):
            correlation = spearman_value(proxy, decisions)
            correlation_ci = bootstrap_ci(
                proxy,
                decisions,
                metric=spearman_value,
                repetitions=bootstrap_repetitions,
                seed=concept_seed + 10 + model_offset,
            )
            metric_rows.append(
                {
                    "concept": concept,
                    "model": model_name,
                    "band": "full_range",
                    "task_stratum": "all",
                    "metric": "spearman",
                    "estimate": correlation,
                    "ci_low": correlation_ci[0],
                    "ci_high": correlation_ci[1],
                    "n": int(len(proxy)),
                    "n_low": -1,
                    "n_high": -1,
                }
            )

            for band, labels in (
                ("extreme", extreme_labels),
                ("moderate", moderate_labels),
            ):
                eligible = labels >= 0
                eligible_labels = labels[eligible]
                if min((eligible_labels == 0).sum(), (eligible_labels == 1).sum()) < min_per_side:
                    raise RuntimeError(
                        f"{concept} {band} has fewer than {min_per_side} samples per side"
                    )
                eligible_decisions = decisions[eligible]
                eligible_task_labels = task_labels[eligible]
                strata = [("all", np.ones(len(eligible_labels), dtype=bool))]
                strata.extend(
                    (f"task_{task_label}", eligible_task_labels == task_label)
                    for task_label in (0, 1)
                )
                for stratum_offset, (stratum_name, stratum_mask) in enumerate(strata):
                    y = eligible_labels[stratum_mask]
                    scores = eligible_decisions[stratum_mask]
                    if len(np.unique(y)) != 2:
                        continue
                    estimates = concept_metrics(y, scores)
                    auc_ci = bootstrap_ci(
                        y,
                        scores,
                        metric=lambda a, b: float(roc_auc_score(a, b)),
                        repetitions=bootstrap_repetitions,
                        seed=concept_seed + 20 + model_offset * 10 + stratum_offset,
                        strata=y,
                    )
                    bacc_ci = bootstrap_ci(
                        y,
                        scores,
                        metric=lambda a, b: float(
                            balanced_accuracy_score(a, (b >= 0).astype(np.int64))
                        ),
                        repetitions=bootstrap_repetitions,
                        seed=concept_seed + 40 + model_offset * 10 + stratum_offset,
                        strata=y,
                    )
                    metric_rows.append(
                        _concept_metric_row(
                            concept,
                            model_name,
                            band,
                            stratum_name,
                            "auc",
                            estimates["auc"],
                            auc_ci,
                            y,
                        )
                    )
                    metric_rows.append(
                        _concept_metric_row(
                            concept,
                            model_name,
                            band,
                            stratum_name,
                            "balanced_accuracy",
                            estimates["balanced_accuracy"],
                            bacc_ci,
                            y,
                        )
                    )

        extreme_mask = extreme_labels >= 0
        x_extreme = holdout_activations[extreme_mask]
        y_extreme = extreme_labels[extreme_mask]
        observed = {
            "CAV": roc_auc_score(y_extreme, linear_scores[extreme_mask]),
            "CAR": roc_auc_score(y_extreme, car_scores[extreme_mask]),
        }
        rng = np.random.default_rng(concept_seed + 500)
        for repeat in range(permutation_repetitions):
            shuffled = rng.permutation(y_train)
            for model_name, base_model in (
                ("CAV", models.linear),
                ("CAR", models.car),
            ):
                null_model = clone(base_model).fit(x_train, shuffled)
                null_auc = roc_auc_score(
                    y_extreme, null_model.decision_function(x_extreme)
                )
                permutation_rows.append(
                    {
                        "concept": concept,
                        "model": model_name,
                        "repeat": repeat,
                        "null_auc": float(null_auc),
                        "observed_auc": float(observed[model_name]),
                    }
                )

    bank_frame = pd.concat(bank_rows, ignore_index=True)
    metric_frame = pd.DataFrame(metric_rows)
    prediction_frame = pd.DataFrame(prediction_rows)
    probe_frame = pd.DataFrame(probe_rows)
    permutation_frame = pd.DataFrame(permutation_rows)
    bank_frame.to_csv(output_dir / "concept_train_bank.csv", index=False)
    metric_frame.to_csv(output_dir / "concept_validation_metrics.csv", index=False)
    prediction_frame.to_csv(output_dir / "concept_holdout_predictions.csv", index=False)
    probe_frame.to_csv(output_dir / "concept_probe_training.csv", index=False)
    permutation_frame.to_csv(output_dir / "concept_permutation_null.csv", index=False)
    return {
        "thresholds": thresholds,
        "bank": bank_frame,
        "metrics": metric_frame,
        "predictions": prediction_frame,
        "probes": probe_frame,
        "permutations": permutation_frame,
    }


def _head_metric_function(metric: str, threshold: float):
    if metric == "auc":
        return lambda y, p: float(roc_auc_score(y, p))
    if metric == "ap":
        return lambda y, p: float(average_precision_score(y, p))
    if metric == "ece":
        return lambda y, p: expected_calibration_error(y, p, n_bins=15)
    if metric == "balanced_accuracy":
        return lambda y, p: float(
            balanced_accuracy_score(y, (p >= threshold).astype(np.int64))
        )
    if metric == "sensitivity":
        return lambda y, p: float(((p >= threshold) & (y == 1)).sum() / (y == 1).sum())
    if metric == "specificity":
        return lambda y, p: float(((p < threshold) & (y == 0)).sum() / (y == 0).sum())
    raise KeyError(metric)


def run_head_diagnostics(
    cfg: dict,
    train_cache: dict[str, np.ndarray],
    validation_cache: dict[str, np.ndarray],
    holdout_cache: dict[str, np.ndarray],
    device: torch.device,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    settings = cfg["head_diagnostics"]
    seed = int(cfg["seed"])
    x_train = train_cache["embeddings"]
    y_train = train_cache["labels"]
    evaluation = {
        "validation": (validation_cache["embeddings"], validation_cache["labels"]),
        "holdout": (holdout_cache["embeddings"], holdout_cache["labels"]),
    }
    probabilities: dict[str, dict[str, np.ndarray]] = {
        "current_head": {
            "train": train_cache["probabilities"],
            "validation": validation_cache["probabilities"],
            "holdout": holdout_cache["probabilities"],
        }
    }
    metadata: dict[str, object] = {"current_head": {"source": "checkpoint"}}

    print("head 1/3: logistic regression")
    logistic = fit_logistic_head(
        x_train,
        y_train,
        seed=seed,
        cv_folds=int(settings["linear_cv_folds"]),
        n_jobs=int(settings.get("n_jobs", 1)),
    )
    probabilities[logistic.name] = {
        "train": logistic.train_probabilities,
        **{
            split: logistic.estimator.predict_proba(values[0])[:, 1]
            for split, values in evaluation.items()
        },
    }
    metadata[logistic.name] = logistic.metadata

    print("head 2/3: k-NN")
    knn = fit_knn_head(
        x_train,
        y_train,
        seed=seed,
        tuning_size=int(settings["knn_tuning_size"]),
        cv_folds=int(settings["knn_cv_folds"]),
        n_jobs=int(settings.get("n_jobs", 1)),
    )
    probabilities[knn.name] = {
        "train": knn.train_probabilities,
        **{
            split: knn.estimator.predict_proba(values[0])[:, 1]
            for split, values in evaluation.items()
        },
    }
    metadata[knn.name] = knn.metadata

    print("head 3/3: small MLP ensemble")
    mlp_train, mlp_outputs, mlp_metadata = fit_mlp_ensemble(
        x_train,
        y_train,
        prediction_sets={split: values[0] for split, values in evaluation.items()},
        seeds=[int(value) for value in settings["mlp_seeds"]],
        device=device,
        hidden_dim=int(settings["mlp_hidden_dim"]),
        dropout=float(settings["mlp_dropout"]),
        learning_rate=float(settings["mlp_learning_rate"]),
        weight_decay=float(settings["mlp_weight_decay"]),
        batch_size=int(settings["mlp_batch_size"]),
        max_epochs=int(settings["mlp_max_epochs"]),
        patience=int(settings["mlp_patience"]),
        dev_fraction=float(settings["mlp_dev_fraction"]),
    )
    probabilities["small_mlp"] = {"train": mlp_train, **mlp_outputs}
    metadata["small_mlp"] = mlp_metadata

    thresholds = {
        "current_head": 0.5,
        "logistic_regression": optimal_balanced_threshold(
            y_train, probabilities["logistic_regression"]["train"]
        ),
        "knn": optimal_balanced_threshold(y_train, probabilities["knn"]["train"]),
        "small_mlp": float(mlp_metadata["operating_threshold"]),
    }
    threshold_sources = {
        "current_head": "pre_registered_training_config",
        "logistic_regression": "out_of_fold",
        "knn": "out_of_fold",
        "small_mlp": "inner_development",
    }
    bootstrap_repetitions = int(settings["bootstrap_repetitions"])
    metric_rows, prediction_rows = [], []
    for model_index, (model_name, split_probabilities) in enumerate(probabilities.items()):
        for split_index, (split, (_x, labels)) in enumerate(evaluation.items()):
            probabilities_for_split = split_probabilities[split]
            for row_index, (sample_id, label, probability) in enumerate(
                zip(
                    validation_cache["ids"] if split == "validation" else holdout_cache["ids"],
                    labels,
                    probabilities_for_split,
                    strict=True,
                )
            ):
                prediction_rows.append(
                    {
                        "id": str(sample_id),
                        "label": int(label),
                        "split": split,
                        "model": model_name,
                        "probability": float(probability),
                        "prediction_0_5": int(probability >= 0.5),
                        "prediction_train_threshold": int(
                            probability >= thresholds[model_name]
                        ),
                    }
                )

            for threshold_mode, threshold in (
                ("fixed_0.5", 0.5),
                ("train_optimal", thresholds[model_name]),
            ):
                estimates = binary_metrics(labels, probabilities_for_split, threshold)
                metric_names = (
                    ("auc", "none"),
                    ("ap", "none"),
                    ("ece", "none"),
                    ("balanced_accuracy", threshold_mode),
                    ("sensitivity", threshold_mode),
                    ("specificity", threshold_mode),
                )
                for metric_offset, (metric_name, stored_mode) in enumerate(metric_names):
                    if stored_mode == "none" and threshold_mode != "fixed_0.5":
                        continue
                    metric_function = _head_metric_function(metric_name, threshold)
                    ci = bootstrap_ci(
                        labels,
                        probabilities_for_split,
                        metric=metric_function,
                        repetitions=bootstrap_repetitions,
                        seed=(
                            seed
                            + model_index * 100
                            + split_index * 20
                            + metric_offset
                            + (10 if threshold_mode == "train_optimal" else 0)
                        ),
                        strata=labels,
                    )
                    metric_rows.append(
                        {
                            "model": model_name,
                            "split": split,
                            "threshold_mode": stored_mode,
                            "threshold": float(threshold) if stored_mode != "none" else np.nan,
                            "metric": metric_name,
                            "estimate": estimates[metric_name],
                            "ci_low": ci[0],
                            "ci_high": ci[1],
                            "n": int(len(labels)),
                        }
                    )

    metric_frame = pd.DataFrame(metric_rows)
    prediction_frame = pd.DataFrame(prediction_rows)
    delta_rows = []
    y_holdout = holdout_cache["labels"]
    reference = probabilities["current_head"]["holdout"]
    comparisons = [
        (model_name, "current_head")
        for model_name in probabilities
        if model_name != "current_head"
    ]
    comparisons.extend(
        [
            ("small_mlp", "logistic_regression"),
            ("knn", "logistic_regression"),
        ]
    )
    for model_index, (model_name, reference_name) in enumerate(comparisons):
        candidate = probabilities[model_name]["holdout"]
        reference = probabilities[reference_name]["holdout"]
        for metric_offset, metric_name in enumerate(("auc", "ap", "ece")):
            function = _head_metric_function(metric_name, 0.5)
            estimate, low, high = paired_bootstrap_difference(
                y_holdout,
                reference,
                candidate,
                metric=function,
                repetitions=bootstrap_repetitions,
                seed=seed + 1000 + model_index * 10 + metric_offset,
            )
            delta_rows.append(
                {
                    "model": model_name,
                    "reference": reference_name,
                    "split": "holdout",
                    "metric": metric_name,
                    "difference": estimate,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    delta_frame = pd.DataFrame(delta_rows)
    threshold_frame = pd.DataFrame(
        [
            {
                "model": model_name,
                "train_optimal_threshold": threshold,
                "source": threshold_sources[model_name],
            }
            for model_name, threshold in thresholds.items()
        ]
    )
    metric_frame.to_csv(output_dir / "head_comparison_metrics.csv", index=False)
    prediction_frame.to_csv(output_dir / "head_predictions.csv", index=False)
    delta_frame.to_csv(output_dir / "head_paired_differences.csv", index=False)
    threshold_frame.to_csv(output_dir / "head_thresholds.csv", index=False)
    (output_dir / "head_model_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return {
        "metrics": metric_frame,
        "predictions": prediction_frame,
        "differences": delta_frame,
        "thresholds": threshold_frame,
    }


def formatted_interval(row: pd.Series) -> str:
    return f"{row['estimate']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"


def write_report(
    output_dir: Path,
    split_frames,
    extraction_checks: dict[str, dict[str, float]],
    historical_prediction_diff: float,
    concepts: dict[str, pd.DataFrame],
    heads: dict[str, pd.DataFrame],
) -> None:
    concept_metrics_frame = concepts["metrics"]
    concept_table = concept_metrics_frame[
        (concept_metrics_frame["task_stratum"] == "all")
        & (
            ((concept_metrics_frame["band"].isin(["extreme", "moderate"]))
             & (concept_metrics_frame["metric"] == "auc"))
            | ((concept_metrics_frame["band"] == "full_range")
               & (concept_metrics_frame["metric"] == "spearman"))
        )
    ].copy()
    concept_table["result"] = concept_table.apply(formatted_interval, axis=1)
    concept_pivot = concept_table.pivot(
        index=["concept", "model"], columns=["band", "metric"], values="result"
    ).reset_index()
    concept_pivot.columns = [
        column if isinstance(column, str) else "_".join(value for value in column if value)
        for column in concept_pivot.columns
    ]

    head_metrics = heads["metrics"]
    head_table = head_metrics[
        (head_metrics["split"] == "holdout")
        & (
            ((head_metrics["threshold_mode"] == "none")
             & head_metrics["metric"].isin(["auc", "ap", "ece"]))
            | ((head_metrics["threshold_mode"] == "train_optimal")
               & head_metrics["metric"].isin(["sensitivity", "specificity"]))
        )
    ].copy()
    head_table["result"] = head_table.apply(formatted_interval, axis=1)
    head_pivot = head_table.pivot(index="model", columns="metric", values="result").reset_index()

    split_counts = pd.DataFrame(
        [
            {
                "split": name,
                "n": len(frame),
                "negative": int((frame["label"] == 0).sum()),
                "positive": int((frame["label"] == 1).sum()),
            }
            for name, frame in (
                ("train", split_frames.train),
                ("checkpoint_validation", split_frames.validation),
                ("untouched_holdout", split_frames.holdout),
            )
        ]
    )
    max_reconstruction = max(
        value["head_reconstruction_max_abs_diff"] for value in extraction_checks.values()
    )
    max_forward = max(value["full_forward_max_abs_diff"] for value in extraction_checks.values())

    delta_table = heads["differences"].copy()
    permutation_summary = (
        concepts["permutations"]
        .groupby(["concept", "model"], as_index=False)
        .agg(
            observed_auc=("observed_auc", "first"),
            null_mean=("null_auc", "mean"),
            null_q95=("null_auc", lambda values: float(values.quantile(0.95))),
        )
    )
    logistic_delta_auc = delta_table[
        (delta_table["model"] == "logistic_regression")
        & (delta_table["reference"] == "current_head")
        & (delta_table["metric"] == "auc")
    ].iloc[0]
    mlp_vs_logistic_auc = delta_table[
        (delta_table["model"] == "small_mlp")
        & (delta_table["reference"] == "logistic_regression")
        & (delta_table["metric"] == "auc")
    ].iloc[0]
    moderate_auc = concept_metrics_frame[
        (concept_metrics_frame["band"] == "moderate")
        & (concept_metrics_frame["task_stratum"] == "all")
        & (concept_metrics_frame["metric"] == "auc")
    ]["estimate"]
    full_spearman = concept_metrics_frame[
        (concept_metrics_frame["band"] == "full_range")
        & (concept_metrics_frame["metric"] == "spearman")
    ]["estimate"]
    report = f"""# Independent ViT Concept Validation and Head Diagnostics

## Protocol

All concept thresholds and classifier hyperparameters were determined from the
original 10,000-image task training split. The primary evaluation set is a fixed,
stratified 5,000-image sample from the 208,025 labeled images unused by either
gradient training or checkpoint selection. The original 2,000-image validation
split is retained only as a secondary historical comparison.

```text
{split_counts.to_string(index=False)}
```

The splits are image-ID disjoint. Source-slide/patient identifiers are unavailable,
so this is sample-level rather than patient-level independence.

## Extraction Checks

- Maximum reconstructed-head logit difference: `{max_reconstruction:.3e}`
- Maximum direct-forward logit difference: `{max_forward:.3e}`
- Maximum difference from saved historical validation probabilities: `{historical_prediction_diff:.3e}`

The cached representation is the post-encoder-LayerNorm CLS vector directly
consumed by the existing linear classifier head.

## Independent Concept Validation

CAV and CAR probes were trained on task-label-balanced outer training quintiles.
Extreme and moderate holdout bands use the frozen training quantiles. Spearman
correlation uses every holdout image. Values are estimate [95% bootstrap CI].

```text
{concept_pivot.to_string(index=False)}
```

These remain automatically measured visual proxy concepts, not pathologist-validated
clinical concepts. Label-conditional results are in `concept_validation_metrics.csv`.

The label-permutation control used fixed train-selected probe hyperparameters:

```text
{permutation_summary.to_string(index=False)}
```

## Frozen-Backbone Head Comparison

All replacement classifiers use the same frozen final CLS representation. AUC, AP,
and ECE are threshold-free/raw-probability metrics. Sensitivity and specificity use
a threshold chosen from training predictions only. Values are estimate [95% paired
or stratified bootstrap CI].

```text
{head_pivot.to_string(index=False)}
```

Paired holdout differences relative to the checkpoint head:

```text
{delta_table.to_string(index=False)}
```

## Evidence-Based Conclusion

- Independent moderate-band concept AUC ranges from `{moderate_auc.min():.4f}` to
  `{moderate_auc.max():.4f}` and full-range Spearman correlation ranges from
  `{full_spearman.min():.4f}` to `{full_spearman.max():.4f}`. The former perfect
  extreme-bank result was optimistic as a general score, but it was not solely a
  training-set overfit artifact.
- Re-fitting a regularized linear head improves holdout AUC by
  `{logistic_delta_auc['difference']:.4f}` with 95% paired CI
  `[{logistic_delta_auc['ci_low']:.4f}, {logistic_delta_auc['ci_high']:.4f}]`.
  The frozen CLS representation therefore contains task signal that the checkpoint
  head does not use optimally.
- The MLP adds only `{mlp_vs_logistic_auc['difference']:.4f}` AUC over logistic
  regression, with CI `[{mlp_vs_logistic_auc['ci_low']:.4f},
  {mlp_vs_logistic_auc['ci_high']:.4f}]`. There is no reliable evidence that a
  nonlinear classifier boundary is required.
- The supported conclusion is a modest original-head optimization/calibration
  limitation, not that all remaining ViT errors originate in the classifier head
  or that the proxy concepts constitute complete pathology-level features.

## Interpretation Rules

- A replacement linear head improving holdout AUC supports a loss/optimization or
  regularization issue in the checkpoint head.
- An MLP improving beyond the replacement linear head supports a nonlinear-boundary
  limitation.
- k-NN outperforming linear heads supports local but not global linear separability.
- Calibration-only changes do not establish a feature or decision-boundary problem.
- Similar discrimination across all heads argues against the classifier head being
  the primary bottleneck, but does not by itself prove representation completeness.
"""
    (output_dir / "diagnostic_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    set_seed(int(cfg["seed"]))

    output_dir = resolve_path(cfg["output"]["dir"])
    cache_dir = output_dir / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    data_root = resolve_path(cfg["data"]["root"])
    image_dir = data_root / "train"

    frames = make_diagnostic_frames(
        data_root,
        train_size=int(cfg["data"]["train_size"]),
        val_size=int(cfg["data"]["val_size"]),
        holdout_size=int(cfg["data"]["holdout_size"]),
        seed=int(cfg["seed"]),
        holdout_seed=int(cfg["data"]["holdout_seed"]),
    )
    for name, frame in (
        ("train", frames.train),
        ("validation", frames.validation),
        ("holdout", frames.holdout),
    ):
        frame.to_csv(output_dir / f"{name}_manifest.csv", index=False)

    device_setting = cfg.get("device", "auto")
    device = torch.device(
        "cuda" if device_setting == "auto" and torch.cuda.is_available() else device_setting
    )
    print(f"device: {device}")
    model, checkpoint = load_model(resolve_path(cfg["model"]["checkpoint"]), device)
    _, transform = make_transforms(int(cfg["data"]["image_size"]))

    caches, extraction_checks = {}, {}
    for name, frame in (
        ("train", frames.train),
        ("validation", frames.validation),
        ("holdout", frames.holdout),
    ):
        caches[name], extraction_checks[name] = extract_embeddings(
            model,
            frame,
            image_dir,
            transform,
            device,
            batch_size=int(cfg["extraction"]["batch_size"]),
            num_workers=int(cfg["data"].get("num_workers", 0)),
            output_path=cache_dir / f"{name}_embeddings.npz",
        )
    if max(
        value["head_reconstruction_max_abs_diff"] for value in extraction_checks.values()
    ) > float(cfg["extraction"]["max_logit_difference"]):
        raise RuntimeError("Cached CLS vectors do not reconstruct the checkpoint head")

    historical = pd.read_csv(resolve_path(cfg["model"]["predictions"]))
    historical_by_id = historical.set_index("id")["probability"]
    validation_ids = pd.Index(caches["validation"]["ids"].astype(str))
    if set(validation_ids) != set(historical_by_id.index.astype(str)):
        raise RuntimeError("Historical predictions do not match the reproduced validation split")
    historical_diff = float(
        np.max(
            np.abs(
                caches["validation"]["probabilities"]
                - historical_by_id.loc[validation_ids].to_numpy(dtype=np.float64)
            )
        )
    )

    concepts = tuple(cfg["concept_validation"].get("names", PROXY_CONCEPTS))
    train_scores = score_proxy_frame(
        frames.train,
        image_dir,
        concepts,
        cache_dir / "train_proxy_scores.csv",
    )
    holdout_scores = score_proxy_frame(
        frames.holdout,
        image_dir,
        concepts,
        cache_dir / "holdout_proxy_scores.csv",
    )
    concept_results = run_concept_validation(
        cfg,
        train_scores,
        holdout_scores,
        caches["train"],
        caches["holdout"],
        output_dir,
    )
    head_results = run_head_diagnostics(
        cfg,
        caches["train"],
        caches["validation"],
        caches["holdout"],
        device,
        output_dir,
    )
    write_report(
        output_dir,
        frames,
        extraction_checks,
        historical_diff,
        concept_results,
        head_results,
    )
    summary = {
        "checkpoint_best_auc": float(checkpoint.get("best_auc", float("nan"))),
        "train_n": len(frames.train),
        "validation_n": len(frames.validation),
        "holdout_n": len(frames.holdout),
        "historical_prediction_max_abs_diff": historical_diff,
        "head_reconstruction_max_abs_diff": max(
            value["head_reconstruction_max_abs_diff"]
            for value in extraction_checks.values()
        ),
        "concept_moderate_auc_min": float(
            concept_results["metrics"].loc[
                (concept_results["metrics"]["band"] == "moderate")
                & (concept_results["metrics"]["task_stratum"] == "all")
                & (concept_results["metrics"]["metric"] == "auc"),
                "estimate",
            ].min()
        ),
        "concept_full_spearman_min": float(
            concept_results["metrics"].loc[
                (concept_results["metrics"]["band"] == "full_range")
                & (concept_results["metrics"]["metric"] == "spearman"),
                "estimate",
            ].min()
        ),
    }
    holdout_auc = head_results["metrics"].loc[
        (head_results["metrics"]["split"] == "holdout")
        & (head_results["metrics"]["metric"] == "auc"),
        ["model", "estimate"],
    ]
    summary["holdout_auc"] = dict(
        zip(holdout_auc["model"], holdout_auc["estimate"], strict=True)
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"results: {output_dir}")


if __name__ == "__main__":
    main()
