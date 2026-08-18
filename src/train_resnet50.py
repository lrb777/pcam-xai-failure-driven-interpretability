import argparse
import csv
import os
import random
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str((Path.cwd() / ".cache" / "torch").resolve()))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import HistopathologyDataset, make_train_val_frames, make_transforms
from metrics import classify_error, compute_binary_metrics
from losses import get_loss
from models import build_resnet50


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic mode for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Note: full deterministic algorithms (torch.use_deterministic_algorithms)
    # is NOT set because it breaks some cuDNN ops used in ResNet-50.
    # Results are reproducible within floating-point tolerance across runs
    # on the same GPU architecture.


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    for images, labels, _ids in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True).view(-1, 1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold):
    model.eval()
    total_loss = 0.0
    all_ids, all_labels, all_probs = [], [], []
    for images, labels, ids in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        labels_tensor = labels.float().to(device, non_blocking=True).view(-1, 1)
        logits = model(images)
        loss = criterion(logits, labels_tensor)

        probs = torch.sigmoid(logits).view(-1).detach().cpu().numpy()
        total_loss += loss.item() * images.size(0)
        all_ids.extend(ids)
        all_labels.extend(labels.numpy().astype(int).tolist())
        all_probs.extend(probs.tolist())

    metrics = compute_binary_metrics(all_labels, all_probs, threshold=threshold)
    return total_loss / len(loader.dataset), metrics, all_ids, all_labels, all_probs


def write_predictions(path, ids, labels, probabilities, threshold):
    rows = []
    for sample_id, label, probability in zip(ids, labels, probabilities):
        prediction = int(probability >= threshold)
        rows.append(
            {
                "id": sample_id,
                "label": int(label),
                "probability": float(probability),
                "prediction": prediction,
                "error_type": classify_error(int(label), prediction),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    cfg = load_config(args.config)

    set_seed(int(cfg["data"]["seed"]))

    output_dir = Path(cfg["output"]["dir"])
    checkpoint_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    train_frame, val_frame = make_train_val_frames(
        root=cfg["data"]["root"],
        train_size=int(cfg["data"]["train_size"]),
        val_size=int(cfg["data"]["val_size"]),
        seed=int(cfg["data"]["seed"]),
    )
    print(f"train samples: {len(train_frame)} | val samples: {len(val_frame)}")
    print("train label counts:", train_frame["label"].value_counts().to_dict())
    print("val label counts:", val_frame["label"].value_counts().to_dict())

    train_tf, val_tf = make_transforms(int(cfg["data"]["image_size"]))
    image_dir = Path(cfg["data"]["root"]) / "train"
    train_ds = HistopathologyDataset(train_frame, image_dir=image_dir, transform=train_tf)
    val_ds = HistopathologyDataset(val_frame, image_dir=image_dir, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model = build_resnet50(
        pretrained=bool(cfg["model"]["pretrained"]),
        freeze_backbone=bool(cfg["model"]["freeze_backbone"]),
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    criterion = get_loss(cfg, train_labels=torch.tensor(
        train_frame["label"].values, dtype=torch.float32
    )).to(device)
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    # Early-stopping setup
    es_cfg = cfg["training"].get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 0))
    es_min_delta = float(es_cfg.get("min_delta", 0.001))
    patience_counter = 0

    history_path = metrics_dir / "training_history.csv"
    best_auc = -1.0
    history_rows = []
    best_payload = None
    threshold = float(cfg["training"].get("threshold", 0.5))

    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_metrics, val_ids, val_labels, val_probs = evaluate(
            model, val_loader, criterion, device, threshold
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics,
        }
        history_rows.append(row)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"auc={val_metrics['auc']:.4f} acc={val_metrics['accuracy']:.4f} "
            f"fp={val_metrics['fp']} fn={val_metrics['fn']}"
        )

        # Write history every epoch (before early-stop check so last epoch is saved)
        with open(history_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)

        # Early-stopping check (monitor val_auc)
        if val_metrics["auc"] > best_auc + es_min_delta:
            best_auc = val_metrics["auc"]
            patience_counter = 0
            best_payload = (val_ids, val_labels, val_probs)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_auc": best_auc,
                    "config": cfg,
                },
                checkpoint_dir / "resnet50_best.pt",
            )
        else:
            patience_counter += 1
            if es_patience > 0 and patience_counter >= es_patience:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best_auc={best_auc:.4f}, no improvement for {patience_counter} epochs)"
                )
                break

    if best_payload is not None:
        write_predictions(metrics_dir / "val_predictions.csv", *best_payload, threshold=threshold)

    print(f"saved checkpoint: {checkpoint_dir / 'resnet50_best.pt'}")
    print(f"saved history: {history_path}")
    print(f"saved predictions: {metrics_dir / 'val_predictions.csv'}")


if __name__ == "__main__":
    main()
