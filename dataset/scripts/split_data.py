# -*- coding: utf-8 -*-
"""按类别分层划分 train / val / test = 70% / 15% / 15%，固定 seed=42。
每个类别：n_train = round(n*0.7)，n_val = round(n*0.15)，其余为 test。
输出 split.json（含逐文件归属与各类别统计）。"""
import argparse, csv, json, random, time
from collections import OrderedDict
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data" / "trashnet6"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", default="0.7,0.15,0.15")
    args = ap.parse_args()
    ratios = [float(x) for x in args.ratios.split(",")]
    data = Path(args.data)
    rows = list(csv.DictReader(open(data / "labels.csv", encoding="utf-8-sig")))
    by_cls = OrderedDict((c, []) for c in CLASSES)
    for r in rows:
        by_cls[r["class_name"]].append(r["filename"])
    rng = random.Random(args.seed)
    assignments, counts = {}, {"train": {"total": 0, "per_class": {}}, "val": {"total": 0, "per_class": {}}, "test": {"total": 0, "per_class": {}}}
    for cls in CLASSES:
        files = list(by_cls[cls]); rng.shuffle(files)
        n = len(files); n_train = round(n * ratios[0]); n_val = round(n * ratios[1])
        parts = {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}
        for sp, fl in parts.items():
            counts[sp]["per_class"][cls] = len(fl); counts[sp]["total"] += len(fl)
            for f in fl:
                assignments[f] = sp
    split = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed, "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "total": len(rows), "counts": counts, "assignments": {k: assignments[k] for k in sorted(assignments)},
    }
    out = data / "split.json"
    out.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    for sp in ("train", "val", "test"):
        print(sp, counts[sp]["total"], counts[sp]["per_class"])
    print("saved", out)


if __name__ == "__main__":
    main()
