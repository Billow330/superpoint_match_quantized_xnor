# XNOR匹配算法 - 文件清单

## 核心实现文件（必需）

以下文件是实现"62个匹配，内点率69.35%"版本的核心代码：

1. **`match_xnor.py`** - XNOR匹配核心算法
   - `int8_to_binary()`: int8描述子转二进制（支持3种方法）
   - `xnor_popcount()`: XNOR相似度计算
   - `match_features_xnor()`: 基础XNOR匹配
   - `match_features_xnor_mutual()`: 互最近邻XNOR匹配

2. **`match_xnor_ransac.py`** - XNOR+RANSAC混合匹配策略 ⭐
   - `match_features_xnor_ransac()`: 三阶段匹配流程
   - 这是产生62个匹配、69.35%内点率的主要函数

3. **`demo_match_quantized.py`** - 演示脚本 ⭐
   - 完整的匹配流程演示
   - 可视化结果输出
   - 调用`match_features_xnor_ransac()`函数

## 依赖文件（必需）

这些文件是核心实现所依赖的：

1. **`superpoint_quantized.py`** - 量化SuperPoint模型
   - `SuperPointQuantized`类
   - `QuantizedDescriptor`模块

2. **`superpoint_pytorch.py`** - 原始SuperPoint模型
   - `SuperPoint`类（用于FP32描述子提取）

3. **`demo_match.py`** - 基础匹配函数
   - `load_image()`: 图像加载
   - `match_features()`: FP32描述子匹配
   - `visualize_matches()`: 可视化函数

4. **`demo_match_with_evaluation.py`** - RANSAC评估
   - `compute_homography_ransac()`: RANSAC单应性计算
   - `print_evaluation_report()`: 评估报告打印
   - `visualize_matches_with_evaluation()`: 带评估的可视化

## 文档文件

1. **`XNOR_MATCHING_README.md`** - 使用说明文档
2. **`XNOR_MATCHING_EXPLAINED.md`** - 详细技术文档

## 使用示例

### 运行演示

```bash
python demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg --model weights/superpoint_quantized.pth
```

### 预期输出

```
使用XNOR+RANSAC混合匹配策略（目标：>=50个匹配，内点率>=85%）...
步骤1 - FP32匹配数: 519 (ratio_thresh=0.95)
  步骤2 - XNOR筛选后: 227个匹配 (XNOR min_sim=0.50)
  步骤3 - RANSAC筛选后 (thresh=6.0): 62个内点, 内点率=27.31%

找到的配置:
  FP32 ratio_thresh: 0.95
  XNOR min_similarity: 0.50
  RANSAC threshold: 6.0
  策略: XNOR+RANSAC

找到 62 个匹配

RANSAC评估 (阈值=5.0像素)...
总匹配数:           62
内点数:             43
外点数:             19
内点率:             69.35% ✅ 良好
```

## 文件依赖关系

```
demo_match_quantized.py
  ├── match_xnor_ransac.py
  │     ├── match_xnor.py
  │     ├── demo_match.py
  │     └── demo_match_with_evaluation.py
  ├── superpoint_quantized.py
  └── superpoint_pytorch.py
```

## 版本信息

- **实现日期**: 2025年1月6日
- **测试结果**: 62个匹配，69.35%内点率
- **配置参数**:
  - FP32 ratio_thresh: 0.95
  - XNOR min_similarity: 0.50
  - RANSAC threshold: 6.0（函数内部），5.0（最终评估）
