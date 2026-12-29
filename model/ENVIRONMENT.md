# 运行环境配置说明（model/）

## 1. 实测运行环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11（64 位）；Linux / macOS 亦可运行 |
| CPU | Intel i7-13700H，20 线程，仅 CPU（无需 GPU） |
| Python | 3.11.9（项目虚拟环境 `.venv`） |
| 深度学习框架 | PyTorch 2.16.0+cpu、torchvision 0.29.2+cpu |
| 模型库 | timm 1.0.32（`efficientnet_b0`，ImageNet 预训练权重 `timm/efficientnet_b0.ra_in1k`） |
| 导出与推理 | onnx 1.24.0、onnxruntime 1.32.0（CPUExecutionProvider） |
| 其他 | numpy 2.4.6、Pillow 13.0.0、scikit-learn 1.9.1、pandas 3.1.2、matplotlib 3.11.2 |

> 说明：完整依赖版本见同目录 `requirements.txt`。如需 GPU 训练，可将 `torch` 替换为对应 CUDA 版本，其余不变。

## 2. 安装步骤

```bash
# 建议使用 Python 3.11 创建虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

若下载预训练权重较慢，可设置国内镜像后训练/微调：

```bash
set HF_ENDPOINT=https://hf-mirror.com        # Linux/macOS: export HF_ENDPOINT=https://hf-mirror.com
```

> 仅做推理时不需要下载任何预训练权重：`trash_classifier.onnx` 与 `trash_classifier.pth` 已包含全部训练好的参数。

## 3. 模型文件与输入输出规范

| 文件 | 说明 |
|---|---|
| `trash_classifier.onnx` | 部署模型（推荐）：opset 17、动态 batch、输入名 `input`、输出名 `logits`，大小 15.29 MiB |
| `trash_classifier.pth` | PyTorch 备选权重：`{"state_dict", "config", "best_epoch"}`，结构与 timm `efficientnet_b0`（6 类、drop_rate=0.3）一致 |
| `model_meta.json` | 元数据：模型版本、类别顺序、输入尺寸、归一化参数、低置信度阈值、ONNX 一致性校验与延迟实测 |
| `metrics.json` | 本次复现权重的评估指标：逐轮曲线、混淆矩阵、各类别 Precision/Recall/F1/Support |
| `history.csv` | 逐轮训练记录（lr、train_loss、val_loss、val_acc 等） |
| `inference_example.py` | 最小推理示例（ONNX 优先，失败自动回退 PyTorch） |
| `training_scripts/` | 训练 / 复现脚本：`train.py`、`common.py`、`evaluate.py`、`export_onnx.py` |

### 输入预处理（必须与训练时验证/测试预处理一致）

1. PIL 打开图片 → 转 RGB；
2. 短边等比缩放到 128，再中心裁剪 128×128；
3. 像素值缩放到 [0,1]，按 ImageNet 均值 `[0.485, 0.456, 0.406]`、标准差 `[0.229, 0.224, 0.225]` 归一化；
4. 转 NCHW float32 张量，shape = `(1, 3, 128, 128)`。

### 输出与类别顺序

- ONNX 输出 `logits`：shape `(N, 6)`，类别顺序固定为
  `["cardboard", "glass", "metal", "paper", "plastic", "trash"]`
  （纸板、玻璃、金属、纸张、塑料、其他垃圾）；
- 对 logits 做 softmax 得到概率；Top-1 置信度低于 **0.60** 时标记低置信度并提示人工确认。

## 4. 最小推理示例

```bash
python inference_example.py --image ../dataset/trashnet6/samples/cardboard.jpg
# 输出示例：
# backend=ONNX Runtime model_version=efficientnet_b0-schedule-v1
#   cardboard  纸板      98.30%
#   plastic    塑料       0.61%
#   metal      金属       0.43%
```

Python 代码示例（ONNX Runtime）：

```python
import json, numpy as np, onnxruntime as ort
from PIL import Image

meta = json.load(open("model_meta.json", encoding="utf-8"))
classes = meta["classes"]; size = meta["input_size"][0]

img = Image.open("test.jpg").convert("RGB")
w, h = img.size; s = size / min(w, h)
img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
w, h = img.size; l, t = (w - size) // 2, (h - size) // 2
img = img.crop((l, t, l + size, t + size))
x = (np.asarray(img, dtype=np.float32) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
x = x.transpose(2, 0, 1)[None].astype(np.float32)

sess = ort.InferenceSession("trash_classifier.onnx", providers=["CPUExecutionProvider"])
logits = sess.run(["logits"], {"input": x})[0][0]
prob = np.exp(logits - logits.max()); prob /= prob.sum()
idx = prob.argsort()[::-1][:3]
print([(classes[i], round(float(prob[i]) * 100, 2)) for i in idx])
```

## 5. 训练配置与复现步骤

配置与原实验一致：

| 超参数 | 取值 |
|---|---|
| backbone | `efficientnet_b0`（ImageNet 预训练 `timm/efficientnet_b0.ra_in1k`，可训练参数 4,015,234） |
| 实验组 | `schedule`：AdamW + Dropout 0.3 + L2 1e-4 + Label Smoothing 0.1 + CosineAnnealingLR |
| 训练预算 | epochs 8、batch 64、输入 128×128、seed 42、patience 4、eta_min 1e-6 |
| 数据增强 | RandomResizedCrop、水平翻转、旋转 ±15°、ColorJitter |
| 优化器 | AdamW，lr 1e-3，weight_decay 1e-4 |
| 损失函数 | CrossEntropyLoss(label_smoothing=0.1) |
| 运行设备 | CPU（20 线程，约 58 s / epoch，8 轮约 8 分钟） |

复现前先准备数据：把 `dataset/trashnet6/clean_zips/*.zip` 全部解压到 `dataset/trashnet6/clean/`（得到 6 类共 2,509 张），然后在仓库根目录执行：

```bash
# 1) 训练（读取 dataset/trashnet6 的 labels.csv 与 split.json）
python training_scripts/train.py --backbone efficientnet_b0 --experiment schedule --dataset trashnet6 \
    --epochs 8 --batch-size 64 --input-size 128 --seed 42 --out outputs/efficientnet_b0-schedule-v1

# 2) 独立复评（与 metrics.json 对比）
python training_scripts/evaluate.py --checkpoint outputs/efficientnet_b0-schedule-v1/best_model.pth --split test

# 3) 导出 ONNX（opset 17、动态 batch）与一致性校验
python training_scripts/export_onnx.py --checkpoint outputs/efficientnet_b0-schedule-v1/best_model.pth \
    --out models/trash_classifier.onnx --models-dir models --opset 17
```

> `training_scripts/*.py` 会自动在 `<仓库根目录>/data/trashnet6` 与 `<仓库根目录>/dataset/trashnet6` 查找数据；如路径不同请用 `--data-dir` 指定。`inference_example.py` 默认读取其所在目录（即 `model/`）下的模型文件。

## 6. 本次复现权重与原始答辩模型的指标对照

本目录中的 `trash_classifier.onnx / .pth` 是按上述原实验配置重新训练得到的权重（原始项目目录被删除，数据集清洗/划分脚本按原统计重建：2,527 → 2,509，1,756 / 376 / 377，seed 42）。在本次重建的划分上实测：

| 指标 | 本次复现权重（metrics.json） | 原始答辩部署模型（PPT） |
|---|---|---|
| 训练集准确率（eval 模式） | 93.17% | 92.82% |
| 最佳验证集准确率 | 87.23%（epoch 8） | 90.16%（epoch 6） |
| 测试集 Accuracy | 86.74% | 88.86% |
| 测试集 Macro-F1 | 0.8448 | 0.8786 |
| 过拟合 gap | +0.0594 | +0.0416 |
| ONNX 大小 | 15.29 MiB | 15.3 MiB |
| ONNX 一致性 maxdiff | 1.29e-05（< 1e-3 通过） | 3.58e-05 |

差异说明：两次训练超参数与随机种子完全一致，但重建划分后每个文件落入 train/val/test 的归属以及随机增强序列与原始运行不同，属于同配置单次运行在 377 张小测试集上的正常波动（1 张 ≈ 0.27pp；val/test 指标差约 2pp ≈ 8–9 张图片）。原始答辩模型的指标仍以答辩 PPT 与算法实现文档第 1、5、6 章为准；本目录 `metrics.json` 如实记录复现权重的实测指标。
