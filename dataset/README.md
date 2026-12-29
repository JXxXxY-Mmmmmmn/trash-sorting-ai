# dataset/ —— 数据集文件夹

本文件夹存放「校园垃圾分类识别与投放指导系统」使用的 **TrashNet 6 类**数据集（清洗后图像、标注文件、划分文件与清洗脚本）。

## 1. 数据来源与许可

- 数据集名称：**TrashNet**（6 类垃圾图像分类公开数据集）
- 原始数据获取方式：GitHub 仓库 `garythung/trashnet` 中的 `data/dataset-resized.zip`
  - 仓库地址：<https://github.com/garythung/trashnet>
  - 原始压缩包下载：<https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip>
- 原始数据：2,527 张 RGB 图像，分辨率 512×384，6 个类别（cardboard / glass / metal / paper / plastic / trash）
- 许可：CC BY 4.0（仅用于课程学习与学术实验；清洗阶段去除 EXIF 等元数据并匿名重命名，不含个人隐私信息）
- 无原始数据时的复现：下载上述 `dataset-resized.zip` 并解压到 `dataset-resized/`，执行 `scripts/prepare_data.py --raw <解压目录>` 即可得到与本目录完全一致的输出（见第 4 节）。

## 2. 目录结构

```
dataset/
├── README.md                     # 本文件
├── trashnet6/
│   ├── trashnet6_clean.zip       # 清洗后 2,509 张图像（解压后为 clean/{class}/{class}_{序号}.jpg，256×256 JPEG q95、去 EXIF、匿名命名）
│   │                             # 压缩包内目录：clean/cardboard(402) glass(501) metal(408) paper(582) plastic(479) trash(137)
│   ├── samples/                  # 6 类各 1 张示例图（cardboard.jpg / glass.jpg / metal.jpg / paper.jpg / plastic.jpg / trash.jpg），供推理示例使用
│   ├── labels.csv                # 标注文件：filename, class_name, class_cn, width, height, sha256
│   ├── split.json                # 分层划分：seed=42，逐文件归属 train / val / test
│   └── cleaning_report.json      # 清洗报告：每类保留/剔除数量与示例原因
└── scripts/
    ├── prepare_data.py           # 数据清洗与去重脚本（Raw → Clean）
    └── split_data.py             # 分层划分脚本（7 : 1.5 : 1.5，seed=42）
```

## 3. 数据清洗与划分统计

### 3.1 清洗六步（`scripts/prepare_data.py`）

1. **损坏检测**：PIL 无法完整解码的图片剔除并记录原因；
2. **SHA-256 精确去重**（全局，按 cardboard → glass → metal → paper → plastic → trash 顺序与文件名自然排序，保留先出现者）；
3. **dHash 64 位近似去重**：将图像缩放为 256×256（BICUBIC）后转灰度 9×8 计算相邻像素差值哈希，与已保留图像的汉明距离 ≤ 1 视为近似重复（经复现校准的阈值，结果与原实验一致）；
4. **统一尺寸**：`ImageOps.exif_transpose` 校正方向 → RGB → 256×256（LANCZOS）；
5. **去 EXIF 重编码**：重新保存为 JPEG，质量 95，不写入相机元数据；
6. **匿名重命名**：`{class}_{序号:05d}.jpg`，不保留原始文件名。

### 3.2 清洗结果

| 项目 | 数量 |
|---|---|
| 原始图片 | 2,527 |
| 损坏 / 无法解码 | 0 |
| SHA-256 精确重复 | 3（glass115=metal91、glass176=plastic152、glass389=plastic332，保留 glass 侧） |
| dHash 近似重复 | 15 |
| 清洗后保留 | **2,509** |

| 类别（中 / 英） | 原始 | 精确重复 | 近似重复 | 保留 | train | val | test |
|---|---|---|---|---|---|---|---|
| 纸板 cardboard | 403 | 0 | 1 | 402 | 281 | 60 | 61 |
| 玻璃 glass | 501 | 0 | 0 | 501 | 351 | 75 | 75 |
| 金属 metal | 410 | 1 | 1 | 408 | 286 | 61 | 61 |
| 纸张 paper | 594 | 0 | 12 | 582 | 407 | 87 | 88 |
| 塑料 plastic | 482 | 2 | 1 | 479 | 335 | 72 | 72 |
| 其他垃圾 trash | 137 | 0 | 0 | 137 | 96 | 21 | 20 |
| **合计** | **2,527** | **3** | **15** | **2,509** | **1,756** | **376** | **377** |

### 3.3 分层划分（`scripts/split_data.py`）

- 比例：train : val : test = 7 : 1.5 : 1.5（每类 `n_train = round(n×0.7)`、`n_val = round(n×0.15)`，其余为 test）；
- 随机种子：`seed=42`（`random.Random(42)` 逐类洗牌）；
- `split.json` 中 `assignments` 记录每个文件名的归属，可逐个文件复现实验划分。

## 4. 使用与复现

```bash
# 0) 解压清洗后图像：得到 clean/cardboard … clean/trash（2,509 张）
#    Windows: 右键 trashnet6_clean.zip → 全部解压缩；命令行：unzip trashnet6_clean.zip
cd trashnet6 && unzip trashnet6_clean.zip && cd ..

# 1) 清洗（可选：从 TrashNet 原始数据重新生成；--raw 指定解压后的 dataset-resized 目录）
python scripts/prepare_data.py --raw <dataset-resized 目录> --out trashnet6

# 2) 分层划分（可选：重新生成 split.json）
python scripts/split_data.py --data trashnet6 --seed 42

# 3) 自检：应输出 total kept: 2509 corrupted: 0 duplicate: 3 near_dup: 15
```

> 说明：为避免 GitHub 单仓库文件数过多，2,509 张清洗后图像以 `trashnet6_clean.zip` 形式存放（JPEG 本身已压缩，ZIP 仅打包不增大体积）；解压后的 `clean/` 目录结构与 `labels.csv` 中的 `filename` 一一对应。

## 5. 标注文件字段说明（`trashnet6/labels.csv`）

| 字段 | 说明 |
|---|---|
| filename | 匿名后的文件名，如 `cardboard_00001.jpg` |
| class_name | 英文类别名（6 类之一，与模型输出顺序一致：cardboard / glass / metal / paper / plastic / trash） |
| class_cn | 中文类别名（纸板 / 玻璃 / 金属 / 纸张 / 塑料 / 其他垃圾） |
| width, height | 图像尺寸（256 × 256） |
| sha256 | 清洗后 JPEG 文件的 SHA-256 摘要 |
