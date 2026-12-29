# -*- coding: utf-8 -*-
"""迁移学习训练脚本：支持五组正则化/优化对照（baseline / reg / opt / schedule / mixup）与 Dropout 扫描。
输出 outputs/{out}/best_model.pth、metrics.json、history.csv。
"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timm
from common import ROOT, TRASHNET6, build_transforms, TrashDataset, set_seed, compute_metrics, find_data_dir

EXPERIMENTS = {
    # optimizer, weight_decay, dropout, label_smoothing, cosine, mixup
    "baseline": dict(optimizer="adam",   weight_decay=0.0,  dropout=0.0, label_smoothing=0.0, cosine=False, mixup=False),
    "reg":      dict(optimizer="adam",   weight_decay=1e-4, dropout=0.3, label_smoothing=0.1, cosine=False, mixup=False),
    "opt":      dict(optimizer="adamw",  weight_decay=1e-4, dropout=0.3, label_smoothing=0.1, cosine=False, mixup=False),
    "schedule": dict(optimizer="adamw",  weight_decay=1e-4, dropout=0.3, label_smoothing=0.1, cosine=True,  mixup=False),
    "mixup":    dict(optimizer="adamw",  weight_decay=1e-4, dropout=0.3, label_smoothing=0.1, cosine=True,  mixup=True),
}


def evaluate(model, loader, device, criterion, classes):
    model.eval(); ys, ps, losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x); losses.append(float(criterion(logits, y).item()) * x.size(0))
            ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    res = compute_metrics(ys, ps, classes); res["loss"] = sum(losses) / len(ys)
    return res, ys, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--experiment", default="schedule", choices=list(EXPERIMENTS))
    ap.add_argument("--dataset", default="trashnet6")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--input-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eta-min", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--drop-rate", type=float, default=None, help="覆盖实验组的 Dropout（用于 Dropout 扫描）")
    ap.add_argument("--mixup-alpha", type=float, default=1.0)
    ap.add_argument("--cutmix-alpha", type=float, default=1.0)
    ap.add_argument("--mixup-prob", type=float, default=0.5)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--num-threads", type=int, default=os.cpu_count())
    args = ap.parse_args()

    assert args.dataset == "trashnet6", "当前仓库仅提供 trashnet6 复现数据"
    data_dir = find_data_dir(args.data_dir)
    classes = TRASHNET6
    cfg = dict(EXPERIMENTS[args.experiment])
    if args.drop_rate is not None:
        cfg["dropout"] = args.drop_rate
    run_name = args.out or f"{args.backbone}-{args.experiment}-v1"
    out_dir = Path(run_name) if os.path.isabs(run_name) or run_name.startswith("outputs") else ROOT / "outputs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    device = torch.device("cpu")
    tf_train = build_transforms(args.input_size, True); tf_eval = build_transforms(args.input_size, False)
    ds_train = TrashDataset(data_dir, "train", tf_train, classes)
    ds_val = TrashDataset(data_dir, "val", tf_eval, classes)
    ds_test = TrashDataset(data_dir, "test", tf_eval, classes)
    g = torch.Generator(); g.manual_seed(args.seed)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=0, generator=g, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    dl_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[data] train={len(ds_train)} val={len(ds_val)} test={len(ds_test)} | run={out_dir}")

    model = timm.create_model(args.backbone, pretrained=True, num_classes=len(classes), drop_rate=float(cfg["dropout"])).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg["label_smoothing"]))
    if cfg["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=float(cfg["weight_decay"]))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min) if cfg["cosine"] else None

    config = {
        "run_name": out_dir.name, "backbone": args.backbone, "experiment": args.experiment, "dataset": args.dataset,
        "classes": classes, "epochs": args.epochs, "batch_size": args.batch_size, "input_size": args.input_size,
        "lr": args.lr, "eta_min": args.eta_min if cfg["cosine"] else None, "weight_decay": cfg["weight_decay"],
        "dropout": cfg["dropout"], "label_smoothing": cfg["label_smoothing"], "optimizer": cfg["optimizer"],
        "cosine": cfg["cosine"], "mixup": cfg["mixup"], "mixup_alpha": args.mixup_alpha if cfg["mixup"] else None,
        "cutmix_alpha": args.cutmix_alpha if cfg["mixup"] else None, "mixup_prob": args.mixup_prob if cfg["mixup"] else None,
        "seed": args.seed, "patience": args.patience, "trainable_params": int(n_params),
        "train_size": len(ds_train), "val_size": len(ds_val), "test_size": len(ds_test),
        "environment": {"torch": torch.__version__, "timm": timm.__version__, "device": "cpu", "os": "Windows 11", "cpu": "i7-13700H"},
    }
    print("[config]", json.dumps({k: config[k] for k in ("backbone","experiment","optimizer","dropout","label_smoothing","weight_decay","cosine","mixup")}))

    best = {"val_acc": -1.0, "val_loss": 1e9, "epoch": 0}
    history, bad_epochs, t0 = [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        te = time.time(); model.train(); tr_loss, tr_correct, tr_n = 0.0, 0, 0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if cfg["mixup"] and torch.rand(1).item() < args.mixup_prob:
                lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
                perm = torch.randperm(x.size(0))
                if torch.rand(1).item() < 0.5:  # Mixup
                    x_mix = lam * x + (1 - lam) * x[perm]
                else:  # CutMix
                    H, W = x.shape[2], x.shape[3]
                    r = np.sqrt(1 - lam); cw = int(W * r); ch = int(H * r)
                    cx, cy = np.random.randint(W), np.random.randint(H)
                    x1, x2 = np.clip(cx - cw // 2, 0, W), np.clip(cx + cw // 2, 0, W)
                    y1, y2 = np.clip(cy - ch // 2, 0, H), np.clip(cy + ch // 2, 0, H)
                    x_mix = x.clone(); x_mix[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
                    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
                logits = model(x_mix)
                loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[perm])
                pred = logits.argmax(1)
                tr_correct += (lam * (pred == y).float() + (1 - lam) * (pred == y[perm]).float()).sum().item()
            else:
                logits = model(x); loss = criterion(logits, y)
                tr_correct += (logits.argmax(1) == y).sum().item()
            loss.backward(); optimizer.step()
            tr_loss += float(loss.item()) * x.size(0); tr_n += x.size(0)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        val_res, _, _ = evaluate(model, dl_val, device, nn.CrossEntropyLoss(), classes)
        rec = {"epoch": epoch, "lr": lr_now, "train_loss": tr_loss / tr_n, "train_acc": tr_correct / tr_n,
               "val_loss": val_res["loss"], "val_acc": val_res["accuracy"], "val_macro_f1": val_res["macro_f1"],
               "time_sec": round(time.time() - te, 2)}
        history.append(rec)
        print(f"[ep {epoch}/{args.epochs}] lr={lr_now:.2e} train_loss={rec['train_loss']:.4f} train_acc={rec['train_acc']:.4f} "
              f"val_loss={rec['val_loss']:.4f} val_acc={rec['val_acc']:.4f} val_f1={rec['val_macro_f1']:.4f} ({rec['time_sec']}s)")
        improved = (val_res["accuracy"] > best["val_acc"] + 1e-6) or (abs(val_res["accuracy"] - best["val_acc"]) <= 1e-6 and val_res["loss"] < best["val_loss"])
        if improved:
            best = {"val_acc": val_res["accuracy"], "val_loss": val_res["loss"], "epoch": epoch}
            torch.save({"state_dict": model.state_dict(), "config": config, "best_epoch": epoch}, out_dir / "best_model.pth")
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[early-stop] no improvement for {args.patience} epochs at epoch {epoch}")
                break

    ckpt = torch.load(out_dir / "best_model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_res, y_true, y_pred = evaluate(model, dl_test, device, nn.CrossEntropyLoss(), classes)
    last = history[-1]
    metrics = {
        "config": config, "history": history, "best_epoch": best["epoch"], "best_val_acc": best["val_acc"], "best_val_loss": best["val_loss"],
        "test_accuracy": test_res["accuracy"], "macro_f1": test_res["macro_f1"], "test_loss": test_res["loss"],
        "per_class": test_res["per_class"], "confusion_matrix": test_res["confusion_matrix"],
        "classes": classes, "overfit_gap": last["train_acc"] - last["val_acc"],
        "generalization_gap": best["val_acc"] - test_res["accuracy"], "total_time_sec": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
    print(f"[best] epoch={best['epoch']} val_acc={best['val_acc']:.4f} val_loss={best['val_loss']:.4f} | "
          f"TEST acc={test_res['accuracy']:.4f} macro_f1={test_res['macro_f1']:.4f} | "
          f"gap(last)={metrics['overfit_gap']:+.4f} gen_gap={metrics['generalization_gap']:+.4f}")
    for c in classes:
        pc = test_res["per_class"][c]
        print(f"   {c:10s} P={pc['precision']:.4f} R={pc['recall']:.4f} F1={pc['f1']:.4f} n={pc['support']}")


if __name__ == "__main__":
    main()
