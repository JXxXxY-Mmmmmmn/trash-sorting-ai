# -*- coding: utf-8 -*-
"""共用工具：类别定义、数据集、数据增强、指标计算。"""
import csv, json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRASHNET6 = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def build_transforms(input_size=128, train=True):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(input_size, scale=(0.08, 1.0), ratio=(3/4, 4/3)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(input_size),          # 短边等比缩放到 128
        transforms.CenterCrop(input_size),       # 中心裁剪 128×128
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TrashDataset(Dataset):
    """根据 labels.csv 与 split.json 读取已清洗的 256×256 匿名图像。"""
    def __init__(self, data_dir, split="train", transform=None, classes=None):
        self.data_dir = Path(data_dir)
        self.classes = classes or TRASHNET6
        self.transform = transform
        meta = json.loads((self.data_dir / "split.json").read_text(encoding="utf-8"))
        labels = {r["filename"]: r for r in csv.DictReader(open(self.data_dir / "labels.csv", encoding="utf-8-sig"))}
        self.items = []
        for fn, sp in meta["assignments"].items():
            if sp != split:
                continue
            r = labels[fn]
            self.items.append((self.data_dir / "clean" / r["class_name"] / fn, self.classes.index(r["class_name"])))
        self.items.sort(key=lambda x: str(x[0]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def compute_metrics(y_true, y_pred, classes):
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score, f1_score
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(classes))), zero_division=0)
    per_class = {}
    for i, c in enumerate(classes):
        per_class[c] = {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i])}
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class": per_class, "confusion_matrix": cm}


def find_data_dir(explicit=None, name="trashnet6"):
    """在常见位置查找清洗划分后的数据目录（含 split.json）。"""
    if explicit:
        return Path(explicit)
    here = Path(__file__).resolve().parent
    cands = []
    for base in (Path.cwd(), here.parent, here.parent.parent, ROOT):
        cands += [base / "data" / name, base / "dataset" / name]
    for c in cands:
        if (c / "split.json").exists():
            return c
    return cands[0]
