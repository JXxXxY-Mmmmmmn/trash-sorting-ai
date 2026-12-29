# -*- coding: utf-8 -*-
"""导出 ONNX（TorchScript 导出器，opset 17，动态 batch）并与 PyTorch 做一致性校验。
产物：models/trash_classifier.onnx、trash_classifier.pth、model_meta.json、metrics.json。
"""
import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timm
import onnx
import onnxruntime as ort
from common import ROOT, build_transforms, TrashDataset, find_data_dir

CLASS_CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属", "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs" / "efficientnet_b0-schedule-v1" / "best_model.pth"))
    ap.add_argument("--out", default=str(ROOT / "models" / "trash_classifier.onnx"))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--calib-samples", type=int, default=64)
    ap.add_argument("--latency-samples", type=int, default=64)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    models_dir = Path(args.models_dir); models_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]; classes = cfg["classes"]; input_size = cfg["input_size"]
    model = timm.create_model(cfg["backbone"], pretrained=False, num_classes=len(classes), drop_rate=float(cfg["dropout"]))
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    # 1) 导出 ONNX
    dummy = torch.randn(1, 3, input_size, input_size)
    out_onnx = Path(args.out)
    torch.onnx.export(
        model, dummy, str(out_onnx), opset_version=args.opset, input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_onnx)))
    # 2) 保存备选 PyTorch 权重
    out_pth = models_dir / "trash_classifier.pth"
    torch.save({"state_dict": model.state_dict(), "config": cfg, "best_epoch": ckpt.get("best_epoch")}, out_pth)
    # 3) 一致性校验：ONNX Runtime vs PyTorch（用真实 test 图片）
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    tf_eval = build_transforms(input_size, train=False)
    data_dir = find_data_dir(args.data_dir)
    ds_test = TrashDataset(data_dir, "test", tf_eval, classes)
    n_calib = min(args.calib_samples, len(ds_test))
    max_diff = 0.0
    with torch.no_grad():
        for i in range(n_calib):
            x, _ = ds_test[i]
            xb = x.unsqueeze(0)
            torch_out = model(xb).numpy()
            ort_out = sess.run(["logits"], {"input": xb.numpy()})[0]
            max_diff = max(max_diff, float(np.abs(torch_out - ort_out).max()))
    passed = bool(max_diff < args.tolerance)
    # 4) 延迟测试（预处理 + 推理，单张）
    lat = []
    for i in range(min(args.latency_samples, len(ds_test))):
        t0 = time.perf_counter()
        from PIL import Image
        path, _ = ds_test.items[i]
        img = tf_eval(Image.open(path).convert("RGB")).unsqueeze(0).numpy()
        _ = sess.run(["logits"], {"input": img})[0]
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat = np.array(lat)
    size_mib = out_onnx.stat().st_size / (1024 * 1024)
    metrics_src = Path(args.checkpoint).parent / "metrics.json"
    metrics = json.loads(metrics_src.read_text(encoding="utf-8")) if metrics_src.exists() else {}
    meta = {
        "model_version": cfg.get("run_name", "efficientnet_b0-schedule-v1"),
        "backbone": cfg["backbone"], "experiment": cfg["experiment"], "dataset": cfg["dataset"],
        "classes": classes, "class_cn": {c: CLASS_CN.get(c, c) for c in classes},
        "input_size": [input_size, input_size], "input_size_text": f"{input_size} × {input_size}",
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "low_confidence_threshold": 0.6, "preferred_backend": "auto",
        "onnx_file": "trash_classifier.onnx", "pytorch_file": "trash_classifier.pth",
        "onnx_ready": True, "pytorch_ready": True,
        "onnx_size_mib": round(size_mib, 2), "onnx_size_mb": round(out_onnx.stat().st_size / 1e6, 2),
        "onnx_sha256": sha256_file(out_onnx), "opset": args.opset, "dynamic_batch": True,
        "onnx_checker_passed": True, "consistency": {"max_abs_logits_diff": max_diff, "tolerance": args.tolerance, "samples": n_calib, "passed": passed},
        "latency_ms": {"samples": len(lat), "mean": float(lat.mean()), "p95": float(np.percentile(lat, 95)), "median": float(np.median(lat))},
        "training_config": {k: cfg.get(k) for k in ("epochs", "batch_size", "input_size", "lr", "eta_min", "weight_decay", "dropout", "label_smoothing", "optimizer", "cosine", "mixup", "seed")},
        "metrics": {k: metrics.get(k) for k in ("best_epoch", "best_val_acc", "best_val_loss", "test_accuracy", "macro_f1", "overfit_gap", "generalization_gap")},
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (models_dir / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if metrics:
        shutil.copyfile(metrics_src, models_dir / "metrics.json")
    print(json.dumps({k: meta[k] for k in ("model_version", "onnx_size_mib", "consistency", "latency_ms", "metrics")}, ensure_ascii=False, indent=2))
    print("saved:", out_onnx, out_pth, models_dir / "model_meta.json")


if __name__ == "__main__":
    main()
