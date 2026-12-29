# -*- coding: utf-8 -*-
"""最小推理示例：优先 ONNX Runtime，失败回退 PyTorch。
用法：python ml/inference_example.py --image path/to/img.jpg [--models-dir models]
"""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image

def preprocess(path, size):
    img = Image.open(path).convert("RGB")
    w, h = img.size; s = size / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = img.size; left = (w - size) // 2; top = (h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    x = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32); std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    return x.transpose(2, 0, 1)[None, ...].astype(np.float32)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True); e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    _here = Path(__file__).resolve().parent
    _def_models = _here if (_here / "trash_classifier.onnx").exists() else _here.parent / "models"
    ap.add_argument("--models-dir", default=str(_def_models))
    ap.add_argument("--backend", default="auto", choices=["auto", "onnx", "pytorch"])
    args = ap.parse_args()
    md = Path(args.models_dir)
    meta = json.loads((md / "model_meta.json").read_text(encoding="utf-8"))
    classes = meta["classes"]; size = meta["input_size"][0]
    x = preprocess(args.image, size)
    logits = None; backend = None
    if args.backend in ("auto", "onnx") and (md / "trash_classifier.onnx").exists():
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(md / "trash_classifier.onnx"), providers=["CPUExecutionProvider"])
            logits = sess.run(["logits"], {"input": x})[0]; backend = "ONNX Runtime"
        except Exception as e:
            if args.backend == "onnx":
                raise
    if logits is None:
        import torch, timm
        ckpt = torch.load(md / "trash_classifier.pth", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = timm.create_model(cfg["backbone"], pretrained=False, num_classes=len(classes), drop_rate=float(cfg["dropout"]))
        model.load_state_dict(ckpt["state_dict"]); model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x)).numpy()
        backend = "PyTorch"
    prob = softmax(logits)[0]
    order = prob.argsort()[::-1][:3]
    print(f"backend={backend} model_version={meta['model_version']}")
    for i in order:
        print(f"  {classes[i]:10s} {meta['class_cn'].get(classes[i], ''):6s} {prob[i]*100:6.2f}%")

if __name__ == "__main__":
    main()
