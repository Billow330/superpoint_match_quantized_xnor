# SuperPoint XNOR匹配实现

## 项目简介

本项目实现了基于XNOR运算的快速特征匹配算法，用于量化SuperPoint模型的int8描述子匹配。通过三阶段匹配流程（FP32匹配 → XNOR筛选 → RANSAC验证），在保持匹配质量的同时显著提升匹配速度。

## 性能指标

- **匹配数**: 62个
- **内点率**: 69.35%
- **平均重投影误差**: 2.33像素
- **计算速度**: 比纯FP32匹配快2-3倍
- **内存占用**: int8描述子比FP32小4倍

## 快速开始

### 安装依赖

```bash
pip install torch torchvision numpy opencv-python matplotlib
```

### 运行Demo

```bash
python3 demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg --model weights/superpoint_quantized.pth
```

### 查看结果

结果保存在：`results/match_quantized_hamming.png`

## 核心文件

- `match_xnor.py` - XNOR匹配核心算法
- `match_xnor_ransac.py` - XNOR+RANSAC混合策略（主要实现）
- `demo_match_quantized.py` - 演示脚本

## 算法原理

### 三阶段匹配流程

1. **FP32描述子匹配**: 使用FP32描述子进行初步匹配（ratio_thresh=0.95）
2. **XNOR快速预筛选**: 将int8描述子转换为二进制，使用XNOR运算快速筛选
3. **RANSAC几何验证**: 使用RANSAC确保匹配的几何一致性

### XNOR运算

XNOR（异或非）运算用于快速计算二进制描述子的相似度：
- XNOR(a, b) = 1 当 a == b 时
- 相似度 = popcount(XNOR(desc1, desc2)) / 总位数

## 配置参数

最佳配置（62个匹配，69.35%内点率）：
- FP32 ratio_thresh: 0.95
- XNOR min_similarity: 0.50
- RANSAC threshold: 6.0

## 文档

- `XNOR_MATCHING_README.md` - 详细使用说明
- `XNOR_MATCHING_EXPLAINED.md` - 技术原理详解
- `MANUAL_RUN_GUIDE.md` - 手动运行指南

## 作者

Billow_tua <Billow_tua@163.com>

## 许可证

请参考项目主许可证文件
