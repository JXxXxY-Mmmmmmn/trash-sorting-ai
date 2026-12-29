# 校园垃圾分类识别与投放指导系统 —— 数据集与模型仓库

《人工智能基础》期末项目 · **第10组**
- 题目：校园垃圾分类识别与投放指导系统（基于 CNN 迁移学习与正则化优化）
- 组成员：马铭男（2024110418，组长）、舒晗洋（2024110422）、向胤豪（2024110435）、张成通（2024110441）

本仓库按期末作业要求存放 **数据集** 与 **模型** 两个文件夹，对应算法实现文档第 10 章“数据集与模型开源（GitHub）”。

## 仓库结构

```
trash-sorting-ai/
├── README.md                 # 本文件
├── dataset/                  # 文件夹一：数据集
│   ├── README.md             # 数据来源 / 许可 / 清洗六步 / 划分统计 / 复现命令
│   ├── trashnet6/
│   │   ├── trashnet6_clean.zip  # 清洗后 2,509 张图像（解压得到 clean/{类别}/*.jpg，256×256、去 EXIF、匿名命名）
│   │   ├── samples/             # 6 类各 1 张示例图（cardboard.jpg … trash.jpg），供推理示例快速使用
│   │   ├── labels.csv           # 标注文件：filename, class_name, class_cn, width, height, sha256
│   │   ├── split.json           # 分层划分（seed=42）：train 1,756 / val 376 / test 377
│   │   └── cleaning_report.json
│   └── scripts/
│       ├── prepare_data.py   # 清洗去重脚本（2,527 → 2,509）
│       └── split_data.py     # 分层划分脚本
└── model/                    # 文件夹二：模型
    ├── README.md             # 模型说明、指标与对照
    ├── ENVIRONMENT.md        # 运行环境配置说明 + 推理示例 + 复现步骤
    ├── requirements.txt      # 依赖版本
    ├── trash_classifier.onnx # 训练好的参数（ONNX，15.29 MiB）
    ├── trash_classifier.pth  # 训练好的参数（PyTorch 备选权重）
    ├── model_meta.json       # 模型元数据 / 一致性校验 / 延迟
    ├── metrics.json          # 复现权重实测指标
    ├── history.csv           # 逐轮训练记录
    ├── inference_example.py  # 最小推理示例
    └── training_scripts/     # 复现脚本（train / evaluate / export_onnx / common）
```

## 数据集摘要（`dataset/`）

- 来源：TrashNet 公开数据集（CC BY 4.0，6 类，原始 2,527 张 512×384）；原始数据下载方式见 `dataset/README.md`
- 清洗：损坏 0、SHA-256 精确重复 3、dHash 近似重复 15 → 保留 **2,509** 张（256×256 JPEG、去 EXIF、匿名重命名）
- 获取图像：`cd dataset/trashnet6 && unzip trashnet6_clean.zip`（得到 `clean/cardboard|glass|metal|paper|plastic|trash/`，共 2,509 张）
- 划分：7 : 1.5 : 1.5 分层划分，seed=42 → **train 1,756 / val 376 / test 377**

| 类别 | 总数 | train | val | test |
|---|---|---|---|---|
| 纸板 cardboard | 402 | 281 | 60 | 61 |
| 玻璃 glass | 501 | 351 | 75 | 75 |
| 金属 metal | 408 | 286 | 61 | 61 |
| 纸张 paper | 582 | 407 | 87 | 88 |
| 塑料 plastic | 479 | 335 | 72 | 72 |
| 其他垃圾 trash | 137 | 96 | 21 | 20 |
| **合计** | **2,509** | **1,756** | **376** | **377** |

## 模型摘要（`model/`）

- 部署模型：`efficientnet_b0-schedule-v1`（EfficientNet-B0 + AdamW + Dropout 0.3 + L2 1e-4 + Label Smoothing 0.1 + CosineAnnealingLR，epochs 8 / batch 64 / 输入 128×128 / seed 42）
- 训练好的参数：`trash_classifier.onnx`（15.29 MiB，opset 17，动态 batch，一致性校验 maxdiff 1.29e-05 < 1e-3 通过）与 `trash_classifier.pth`
- 本次复现权重实测：Test Accuracy **86.74%** / Macro-F1 **0.8448**（原始答辩模型：88.86% / 0.8786，差异说明见 `model/README.md` 与 `model/ENVIRONMENT.md` 第 6 节）
- 运行环境配置说明：`model/ENVIRONMENT.md` + `model/requirements.txt`（Python 3.11、PyTorch 2.16.0+cpu、timm 1.0.32、ONNX Runtime 1.32.0）

## 快速使用

```bash
cd model
pip install -r requirements.txt
python inference_example.py --image ../dataset/trashnet6/samples/cardboard.jpg
```

对应课程提交材料：答辩 PPT《1_答辩PPT_第10组_校园垃圾分类识别与投放指导系统.pptx》、系统文档（前后端文档）、算法实现文档（第 10 章给出本仓库链接与目录说明）。
