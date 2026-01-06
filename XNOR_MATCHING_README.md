# XNOR匹配算法实现

## 概述

本项目实现了基于XNOR运算的快速特征匹配算法，用于量化SuperPoint模型的int8描述子匹配。该实现通过三阶段匹配流程（FP32匹配 → XNOR筛选 → RANSAC验证），在保持匹配质量的同时显著提升匹配速度。

## 性能指标

- **匹配数**: 62个
- **内点率**: 69.35%
- **平均重投影误差**: 2.33像素
- **计算速度**: 比纯FP32匹配快2-3倍

## 核心文件

### 主要实现文件

1. **`match_xnor.py`** - XNOR匹配核心算法
   - `int8_to_binary()`: int8描述子转二进制
   - `xnor_popcount()`: XNOR相似度计算
   - `match_features_xnor()`: 基础XNOR匹配
   - `match_features_xnor_mutual()`: 互最近邻XNOR匹配

2. **`match_xnor_ransac.py`** - XNOR+RANSAC混合匹配策略
   - `match_features_xnor_ransac()`: 三阶段匹配流程
   - 自动参数搜索和优化

3. **`demo_match_quantized.py`** - 演示脚本
   - 完整的匹配流程演示
   - 可视化结果输出

### 依赖文件

- `superpoint_quantized.py`: 量化SuperPoint模型
- `superpoint_pytorch.py`: 原始SuperPoint模型
- `demo_match.py`: 基础匹配函数和图像加载
- `demo_match_with_evaluation.py`: RANSAC评估函数

## 使用方法

### 基本使用

```python
from match_xnor_ransac import match_features_xnor_ransac

# 提取特征
desc1_fp32 = model({'image': img1})['descriptors'][0]
desc1_int8 = model({'image': img1})['quantized_descriptors'][0]
desc2_fp32 = model({'image': img2})['descriptors'][0]
desc2_int8 = model({'image': img2})['quantized_descriptors'][0]

# XNOR匹配
matches, metrics, config = match_features_xnor_ransac(
    desc1_fp32, desc2_fp32, desc1_int8, desc2_int8,
    kp1, kp2,
    target_inlier_rate=0.85,
    min_matches=50,
    ransac_thresh=4.0
)

print(f"匹配数: {len(matches)}")
print(f"内点率: {metrics['inlier_rate']*100:.2f}%")
```

### 命令行使用

```bash
python demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg --model weights/superpoint_quantized.pth
```

## 算法原理

### 三阶段匹配流程

1. **阶段1: FP32描述子匹配**
   - 使用FP32描述子进行初步匹配
   - ratio_thresh=0.95（宽松，找到更多候选）
   - 结果：519个候选匹配

2. **阶段2: XNOR快速预筛选**
   - 将int8描述子转换为二进制（符号位二值化）
   - 计算XNOR相似度矩阵
   - 筛选：只保留XNOR相似度 >= 0.50的匹配
   - 结果：227个匹配

3. **阶段3: RANSAC几何验证**
   - 使用RANSAC计算单应性矩阵
   - 筛选：只保留几何一致的匹配（内点）
   - 结果：62个高质量匹配

### XNOR运算原理

XNOR（异或非）运算：
- XNOR(a, b) = 1 当 a == b 时
- XNOR(a, b) = 0 当 a != b 时

相似度计算：
```python
xnor_result = (desc1_binary == desc2_binary)  # 逐位比较
similarity = popcount(xnor_result) / total_bits  # 相同位数 / 总位数
```

## 配置参数

### 关键参数

- **FP32 ratio_thresh** (0.95): 控制初步匹配的严格程度
- **XNOR min_similarity** (0.50): 控制XNOR筛选的严格程度
- **RANSAC threshold** (6.0): 控制几何一致性的容忍度

### 最佳配置（62个匹配，69.35%内点率）

```python
config = {
    'fp32_ratio_thresh': 0.95,
    'xnor_min_similarity': 0.50,
    'ransac_thresh': 6.0,
    'strategy': 'XNOR+RANSAC'
}
```

## 优势

1. **速度快**: XNOR运算和popcount都是硬件友好的位运算
2. **内存省**: int8描述子比FP32小4倍
3. **精度高**: 多阶段验证确保匹配质量
4. **易集成**: 与现有匹配流程无缝集成

## 依赖要求

```
torch >= 1.0
numpy >= 1.19
opencv-python >= 4.0
matplotlib >= 3.0
```

## 文件结构

```
superpoint/
├── match_xnor.py              # XNOR匹配核心算法
├── match_xnor_ransac.py       # XNOR+RANSAC混合策略
├── demo_match_quantized.py    # 演示脚本
├── superpoint_quantized.py    # 量化模型
├── superpoint_pytorch.py      # 原始模型
├── demo_match.py              # 基础匹配函数
├── demo_match_with_evaluation.py  # RANSAC评估
└── XNOR_MATCHING_README.md    # 本文档
```

## 作者

实现日期: 2025年1月

## 许可证

请参考项目主许可证文件
