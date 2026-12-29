# -*- coding: utf-8 -*-
"""TrashNet 6 类数据清洗：损坏检测 → SHA-256 精确去重 → dHash 近似去重 → 统一 256×256
→ 去 EXIF / 重编码 JPEG(q95) → 匿名重命名 {class}_{序号}.jpg。
输出 clean/、labels.csv、cleaning_report.json。
"""
import argparse, csv, hashlib, json, os, re, shutil, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属", "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def dhash64(im):
    """64 位差值哈希：灰度 9×8，横向相邻像素比较。"""
    a = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int32)
    v = 0
    for b in (a[:, 1:] > a[:, :-1]).flatten():
        v = (v << 1) | int(b)
    return v


def hamming(a, b):
    return bin(int(a) ^ int(b)).count("1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"D:\trash-datasets\trashnet\raw\dataset-resized")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "trashnet6"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--near-threshold", type=int, default=1, help="dHash 汉明距离阈值（经复现校准，与原始 2509 张结果一致）")
    args = ap.parse_args()

    out = Path(args.out); clean = out / "clean"
    if clean.exists():
        shutil.rmtree(clean)
    clean.mkdir(parents=True, exist_ok=True)
    sizes = {c: args.size for c in CLASSES}
    per_class = {c: {"raw_files": 0, "kept": 0, "corrupted": 0, "duplicate": 0, "near_duplicate": 0} for c in CLASSES}
    rejected_examples = []
    kept_sha, kept_dhash = set(), []   # 全局去重（跨类别，按 CLASSES 顺序 + 文件名自然排序）
    rows = []
    t0 = time.time()
    for cls in CLASSES:
        src_dir = Path(args.raw) / cls
        files = sorted([f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))], key=natural_key)
        per_class[cls]["raw_files"] = len(files)
        seq = 0
        for f in files:
            p = src_dir / f
            raw_bytes = p.read_bytes()
            sha_raw = hashlib.sha256(raw_bytes).hexdigest()
            # 1) 损坏检测
            try:
                im = Image.open(p); im.load()
            except Exception as e:
                per_class[cls]["corrupted"] += 1
                rejected_examples.append({"file": f"{cls}/{f}", "reason": f"无法解码：{e}"})
                continue
            # 2) SHA-256 精确去重（全局）
            if sha_raw in kept_sha:
                per_class[cls]["duplicate"] += 1
                rejected_examples.append({"file": f"{cls}/{f}", "reason": "SHA-256 精确重复"})
                continue
            # 3) dHash 近似去重：在 256×256（BICUBIC 缩放）图像上计算 64 位 dHash，汉明距离 <= 阈值 视为重复
            im = ImageOps.exif_transpose(im).convert("RGB")
            probe = im.resize((args.size, args.size), Image.BICUBIC)
            dh = dhash64(probe)
            hit = None
            for u in kept_dhash:
                if hamming(dh, u) <= args.near_threshold:
                    hit = u; break
            if hit is not None:
                per_class[cls]["near_duplicate"] += 1
                rejected_examples.append({"file": f"{cls}/{f}", "reason": f"dHash 视觉近似（汉明距离 <= {args.near_threshold}）"})
                continue
            # 4/5/6) 统一 256×256 → 去 EXIF 重编码 JPEG(q95) → 匿名重命名 {class}_{序号}.jpg
            final = im.resize((args.size, args.size), Image.LANCZOS)
            seq += 1
            new_name = f"{cls}_{seq:05d}.jpg"
            dst = clean / cls / new_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            final.save(dst, "JPEG", quality=args.quality)   # 不写入 EXIF/ICC
            kept_sha.add(sha_raw); kept_dhash.append(dh)
            per_class[cls]["kept"] += 1
            rows.append({
                "filename": new_name, "class_name": cls, "class_cn": CLASS_CN[cls],
                "width": args.size, "height": args.size,
                "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
            })
        print(f"{cls:10s} raw={per_class[cls]['raw_files']} kept={per_class[cls]['kept']} "
              f"dup={per_class[cls]['duplicate']} near={per_class[cls]['near_duplicate']}")

    # labels.csv
    with open(out / "labels.csv", "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["filename", "class_name", "class_cn", "width", "height", "sha256"])
        w.writeheader(); w.writerows(rows)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_dir": str(args.raw), "output_dir": "clean", "output_size": [args.size, args.size],
        "near_dup_threshold": args.near_threshold, "jpeg_quality": args.quality,
        "total_raw_files": sum(v["raw_files"] for v in per_class.values()),
        "total_kept": sum(v["kept"] for v in per_class.values()),
        "total_corrupted": sum(v["corrupted"] for v in per_class.values()),
        "total_duplicate": sum(v["duplicate"] for v in per_class.values()),
        "total_near_duplicate": sum(v["near_duplicate"] for v in per_class.values()),
        "per_class": per_class,
        "rejected_examples": rejected_examples,
    }
    (out / "cleaning_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("total kept:", report["total_kept"], "corrupted:", report["total_corrupted"],
          "duplicate:", report["total_duplicate"], "near_dup:", report["total_near_duplicate"],
          f"({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
