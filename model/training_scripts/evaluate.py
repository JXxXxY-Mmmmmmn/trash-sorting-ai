# -*- coding: utf-8 -*-
"""独立复评：加载 best_model.pth 在指定 split（默认 test）上重新评估，并与 metrics.json 对比。"""
import argparse, json, sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timm
from common import ROOT, build_transforms, TrashDataset, compute_metrics, find_data_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs" / "efficientnet_b0-schedule-v1" / "best_model.pth"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]; classes = cfg["classes"]
    model = timm.create_model(cfg["backbone"], pretrained=False, num_classes=len(classes), drop_rate=float(cfg["dropout"]))
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    data_dir = find_data_dir(args.data_dir)
    dl = DataLoader(TrashDataset(data_dir, args.split, build_transforms(cfg["input_size"], False), classes), batch_size=64)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ys.extend(y.tolist()); ps.extend(model(x).argmax(1).tolist())
    res = compute_metrics(ys, ps, classes)
    print(f"[{args.split}] n={len(ys)} accuracy={res['accuracy']:.6f} macro_f1={res['macro_f1']:.6f}")
    mpath = Path(args.checkpoint).parent / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        key_acc = "test_accuracy" if args.split == "test" else "best_val_acc"
        diff = abs(res["accuracy"] - m[key_acc])
        print(f"metrics.json {key_acc}={m[key_acc]:.6f} diff={diff:.2e} -> {'MATCH' if diff < 1e-9 else 'MISMATCH'}")
        if args.split == "test":
            print(f"macro_f1 diff={abs(res['macro_f1'] - m['macro_f1']):.2e}")


if __name__ == "__main__":
    main()
