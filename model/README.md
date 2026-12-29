# model/ —— 模型文件夹

本文件夹存放「校园垃圾分类识别与投放指导系统」的**训练好的模型参数**与**运行环境配置说明**。

- 部署模型：`efficientnet_b0-schedule-v1`
  - Backbone：EfficientNet-B0（timm `efficientnet_b0`，ImageNet 预训练权重 `timm/efficientnet_b0.ra_in1k`，可训练参数 4,015,234）
  - 正则化 / 优化配置：Dropout 0.3 + L2（weight_decay 1e-4）+ Label Smoothing 0.1 + AdamW + CosineAnnealingLR（eta_min 1e-6）
  - 训练预算：epochs 8、batch 64、输入 128×128、seed 42、patience 4
  - 类别（6 类，顺序与 logits 一致）：`cardboard 纸板 / glass 玻璃 / metal 金属 / paper 纸张 / plastic 塑料 / trash 其他垃圾`
  - 低置信度阈值：Top-1 置信度 < 0.60 标记 low_confidence

## 1. 文件清单

| 文件 | 说明 |
|---|---|
| `trash_classifier.onnx` | **训练好的参数（ONNX，部署推荐）**：opset 17、动态 batch、输入 `input`、输出 `logits`，15.29 MiB |
| `trash_classifier.pth` | **训练好的参数（PyTorch 备选权重）**：`{"state_dict", "config", "best_epoch"}` |
| `model_meta.json` | 模型元数据：模型版本、类别顺序、输入尺寸、归一化参数、低置信度阈值、ONNX 大小 / SHA-256 / 一致性校验 / 延迟实测 |
| `metrics.json` | 本次复现权重的完整评估结果：配置、逐轮曲线、混淆矩阵、各类别 Precision/Recall/F1/Support |
| `history.csv` | 逐轮训练记录 |
| `requirements.txt` | 运行环境依赖与版本（Python 3.11、PyTorch 2.16.0+cpu、timm 1.0.32、ONNX Runtime 1.32.0 等） |
| `ENVIRONMENT.md` | **运行环境配置说明**：环境要求、安装步骤、输入输出规范、Python 推理示例、训练配置与复现步骤 |
| `inference_example.py` | 最小推理示例（ONNX Runtime 优先，失败自动回退 PyTorch） |
| `training_scripts/` | 复现脚本：`common.py`、`train.py`、`evaluate.py`、`export_onnx.py` |

## 2. 本次复现权重的实测结果

| 指标 | 数值 |
|---|---|
| 训练集准确率（eval 模式） | 93.17% |
| 最佳验证集准确率 | 87.23%（best epoch = 8，val_loss 0.4357） |
| 测试集 Accuracy | **86.74%**（327 / 377） |
| 测试集 Macro-F1 | **0.8448** |
| 过拟合 gap（末轮 train_acc − val_acc） | +0.0594 |
| ONNX 模型大小 | 15.29 MiB |
| ONNX 一致性校验 | onnx.checker 通过；ONNX Runtime vs PyTorch logits 最大误差 1.29e-05（阈值 1e-3，通过） |
| CPU 推理延迟（预处理 + 推理，20 线程） | 均值 5.39 ms，P95 5.74 ms |

各类别测试集指标（`metrics.json`）：

| 类别 | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cardboard 纸板 | 0.9661 | 0.9344 | 0.9500 | 61 |
| glass 玻璃 | 0.8714 | 0.8133 | 0.8414 | 75 |
| metal 金属 | 0.7463 | 0.8197 | 0.7812 | 61 |
| paper 纸张 | 0.9302 | 0.9091 | 0.9195 | 88 |
| plastic 塑料 | 0.9014 | 0.8889 | 0.8951 | 72 |
| trash 其他垃圾 | 0.6250 | 0.7500 | 0.6818 | 20 |

### 与原答辩部署模型的对照

原始项目目录被删除后，本项目按原统计重建了 TrashNet 清洗与分层划分脚本（2,527 → 2,509；train 1,756 / val 376 / test 377，seed 42），并使用**完全相同的训练配置与随机种子**重新训练得到本目录权重。在重建的划分上实测结果与原始答辩模型的差异如下：

| 指标 | 本次复现权重（`metrics.json`） | 原始答辩部署模型（答辩 PPT / 算法文档） |
|---|---|---|
| 训练集准确率（eval） | 93.17% | 92.82% |
| 最佳验证集准确率 | 87.23%（epoch 8） | 90.16%（epoch 6） |
| 测试集 Accuracy | 86.74% | 88.86% |
| 测试集 Macro-F1 | 0.8448 | 0.8786 |
| 过拟合 gap | +0.0594 | +0.0416 |
| ONNX 大小 | 15.29 MiB | 15.3 MiB |
| ONNX 一致性 maxdiff | 1.29e-05 | 3.58e-05 |
| CPU 推理（预处理 + 推理） | 5.39 ms（20 线程） | 15.0 ms |

差异原因：重建划分后每个文件落入 train / val / test 的归属以及随机增强序列与原始运行不同；test 集仅 377 张（1 张 ≈ 0.27pp），约 2pp 的差异相当于 8–9 张图片，属于同配置单次运行的正常波动。原始答辩模型（指标 88.86% / 0.8786）的完整实验数据见项目答辩 PPT 与《算法实现文档》第 5–6 章；本目录 `metrics.json` 如实记录复现权重的实测指标，未做任何修改。

## 3. 快速开始

```bash
pip install -r requirements.txt
python inference_example.py --image ../dataset/trashnet6/samples/cardboard.jpg
```

输出示例：

```
backend=ONNX Runtime model_version=efficientnet_b0-schedule-v1
  cardboard  纸板      98.30%
  plastic    塑料       0.61%
  metal      金属       0.43%
```

运行环境、输入预处理、输出类别顺序、Python 推理代码示例与训练复现步骤详见 [`ENVIRONMENT.md`](ENVIRONMENT.md)。
