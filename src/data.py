from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


class HistopathologyDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        image_path = self.image_dir / f"{row['id']}.tif"
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = float(row["label"])
        return image, label, row["id"]


def make_transforms(image_size: int):
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train_tf, val_tf


def make_train_val_frames(root: str, train_size: int, val_size: int, seed: int):
    root = Path(root)
    labels_path = root / "train_labels.csv"
    frame = pd.read_csv(labels_path)

    total_size = train_size + val_size
    if total_size > len(frame):
        raise ValueError(f"Requested {total_size} samples, but only {len(frame)} labels exist.")

    subset, _ = train_test_split(
        frame,
        train_size=total_size,
        stratify=frame["label"],
        random_state=seed,
    )
    train_frame, val_frame = train_test_split(
        subset,
        train_size=train_size,
        test_size=val_size,
        stratify=subset["label"],
        random_state=seed,
    )
    return train_frame.reset_index(drop=True), val_frame.reset_index(drop=True)

