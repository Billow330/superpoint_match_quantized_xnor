# 手动运行指南 - XNOR匹配Demo

## 快速开始

### 基本命令

```bash
cd /home/gaoft/superpoint
python3 demo_match_quantized.py <图片1路径> <图片2路径> [--model 模型路径]
```

### 示例

#### 1. 使用默认模型路径
```bash
python3 demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg
```

#### 2. 指定模型路径
```bash
python3 demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg --model weights/superpoint_quantized.pth
```

#### 3. 使用其他图片
```bash
python3 demo_match_quantized.py /path/to/image1.jpg /path/to/image2.jpg --model weights/superpoint_quantized.pth
```

## 完整操作步骤

### 步骤1: 进入项目目录
```bash
cd /home/gaoft/superpoint
```

### 步骤2: 检查依赖文件是否存在
```bash
# 检查模型文件
ls -lh weights/superpoint_quantized.pth

# 检查测试图片
ls -lh images/demo/img1.jpg images/demo/img2.jpg

# 检查Python依赖
python3 -c "import torch, cv2, numpy, matplotlib; print('✅ 所有依赖已安装')"
```

### 步骤3: 运行Demo
```bash
python3 demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg --model weights/superpoint_quantized.pth
```

### 步骤4: 查看结果
```bash
# 查看可视化结果
ls -lh results/match_quantized_hamming.png

# 在Linux上打开图片（如果安装了）
xdg-open results/match_quantized_hamming.png
```

## 参数说明

### 必需参数
- `<图片1路径>`: 第一张图片的路径
- `<图片2路径>`: 第二张图片的路径

### 可选参数
- `--model <模型路径>`: 量化模型路径（默认：`weights/superpoint_quantized.pth`）

## 输出说明

### 控制台输出
运行时会显示：
1. **设备信息**: 使用CPU还是CUDA
2. **模型加载**: 量化模型和FP32模型加载状态
3. **特征提取**: 关键点数量和描述子信息
4. **匹配过程**: 
   - 步骤1: FP32匹配数
   - 步骤2: XNOR筛选后的匹配数
   - 步骤3: RANSAC筛选后的内点数和内点率
5. **最终结果**: 
   - 匹配数
   - 内点率
   - 重投影误差
6. **匹配统计**: 匹配分数分布

### 文件输出
- **可视化结果**: `results/match_quantized_hamming.png`
  - 绿色连线 = 内点（正确匹配）
  - 红色连线 = 外点（错误匹配）

## 常见问题

### 问题1: 找不到模型文件
```bash
# 检查模型文件是否存在
ls weights/superpoint_quantized.pth

# 如果不存在，检查其他位置
find . -name "superpoint_quantized.pth" 2>/dev/null
```

### 问题2: 找不到图片文件
```bash
# 检查图片文件
ls images/demo/img1.jpg images/demo/img2.jpg

# 使用绝对路径
python3 demo_match_quantized.py /绝对路径/img1.jpg /绝对路径/img2.jpg
```

### 问题3: CUDA不可用
如果显示"使用设备: cpu"，说明CUDA不可用，但代码仍可运行（速度较慢）

### 问题4: 内存不足
如果遇到内存错误，可以：
- 使用更小的图片
- 在代码中调整图片大小（resize参数）

## 自定义运行

### 修改匹配参数
如果需要修改匹配参数，可以编辑 `match_xnor_ransac.py` 文件中的参数：

```python
# 在 match_xnor_ransac.py 中修改
fp32_ratio_threshs = [0.95, 1.0]  # FP32匹配阈值
xnor_min_sims = [0.35, 0.40, 0.45, 0.50]  # XNOR筛选阈值
ransac_threshs = [4.0, 5.0, 6.0]  # RANSAC阈值
```

### 修改目标参数
在 `demo_match_quantized.py` 中修改：

```python
matches, metrics_pre, config = match_features_xnor_ransac(
    desc1_fp32, desc2_fp32, desc1_quant, desc2_quant,
    kp1, kp2,
    target_inlier_rate=0.85,  # 修改目标内点率
    min_matches=50,  # 修改最小匹配数
    ransac_thresh=4.0  # 修改RANSAC阈值
)
```

## 一键运行脚本

你也可以创建一个简单的运行脚本：

```bash
# 创建 run_demo.sh
cat > run_demo.sh << 'EOF'
#!/bin/bash
cd /home/gaoft/superpoint
python3 demo_match_quantized.py \
    images/demo/img1.jpg \
    images/demo/img2.jpg \
    --model weights/superpoint_quantized.pth
EOF

# 添加执行权限
chmod +x run_demo.sh

# 运行
./run_demo.sh
```

## 预期输出示例

```
使用设备: cuda
加载量化模型: weights/superpoint_quantized.pth
量化模型加载成功！
加载原始FP32模型用于匹配...
原始FP32模型加载成功！

加载图片...
提取特征...
使用原始FP32模型的特征（关键点+描述子）
  图片1: 1519 个关键点
  图片2: 1404 个关键点
  描述子类型: float32
  描述子范围: [-0.3261, 0.2929]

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

✅ 结果已保存到: /home/gaoft/superpoint/results/match_quantized_hamming.png
```

## 总结

最简单的运行方式：
```bash
cd /home/gaoft/superpoint
python3 demo_match_quantized.py images/demo/img1.jpg images/demo/img2.jpg --model weights/superpoint_quantized.pth
```

然后查看结果：
```bash
ls -lh results/match_quantized_hamming.png
```
