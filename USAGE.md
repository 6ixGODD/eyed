# 使用说明

## 环境配置

### 安装 uv

**macOS/Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**

```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

验证安装：

```bash
uv --version
```

### 同步依赖

```bash
uv sync
```

## 数据集结构

```
dataset/
├── sample_001/
│   ├── LDown.jpg
│   ├── LLeft.jpg
│   ├── LN.jpg
│   ├── LRight.jpg
│   ├── LUp.jpg
│   ├── RDown.jpg
│   ├── RLeft.jpg
│   ├── RN.jpg
│   ├── RRight.jpg
│   └── RUp.jpg
├── sample_002/
│   └── ...
└── sample_N/
    └── ...
```

**要求：**

- 每个样本为独立子目录
- 子目录名作为样本ID
- 必须包含完整的10张图片
- 图片命名严格按上述格式（区分大小写）
- 支持格式：.jpg、.jpeg、.png、.bmp、.tiff

## 运行提取

### 基本用法

```bash
python extract.py --dataset <输入目录> --output <输出目录>
```

### 参数说明

| 参数          | 简写   | 说明                     | 默认值   |
|-------------|------|------------------------|-------|
| `--dataset` | `-d` | 数据集根目录                 | 必需    |
| `--output`  | `-o` | 输出目录                   | 必需    |
| `--format`  | `-f` | 输出格式：`csv`/`pkl`/`all` | `all` |

### 示例

```bash
# 输出CSV和PKL
python extract.py -d data/dataset -o outputs

# 仅输出CSV
python extract.py -d data/dataset -o outputs -f csv

# 仅输出PKL
python extract.py -d data/dataset -o outputs -f pkl
```

## 输出文件

### CSV格式 (`features.csv`)

```
id,LN_geo_area,LN_geo_perimeter,...,confidence_score
sample_001,12345.67,234.56,...,0.95
sample_002,13456.78,245.67,...,0.92
...
```

### PKL格式 (`features.pkl`)

序列化的`Dataset`对象，包含：

- `ids`: 样本ID数组
- `data`: 特征矩阵 (n_samples × n_features)
- `target`: 标签数组（默认全0）
- `info`: 特征名称列表

加载方式：

```python
from common.dataset import Dataset

dataset = Dataset.load("outputs/features.pkl")
```

## 控制台输出示例

```
Scanning dataset directory: data/dataset
Found 100 sample directories
✓ Extracted features from sample 'sample_001'
✓ Extracted features from sample 'sample_002'
✗ Skipping sample 'sample_050' due to missing images
✓ Features saved to CSV: outputs/features.csv
✓ Features saved to PKL: outputs/features.pkl
────────────────────────────────────────────────────────────
Feature Extraction Summary:
  Total samples processed    99
  Total features extracted   969
  Output directory           outputs
  Output CSV                 outputs/features.csv
  Output PKL                 outputs/features.pkl
────────────────────────────────────────────────────────────
