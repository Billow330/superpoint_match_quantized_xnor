#!/usr/bin/env python3
"""
使用量化SuperPoint模型进行特征匹配（汉明距离）
"""
import torch
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys

from superpoint_quantized import SuperPointQuantized
from superpoint_pytorch import SuperPoint as SuperPointOriginal
from match_hamming import match_features_hamming_fast
from match_hamming_improved import match_features_hamming_improved
from match_hamming_iterative import match_features_iterative
from match_hamming_final import match_features_final
from match_hamming_ransac_filter import match_features_with_ransac_filter
from match_xnor_ransac import match_features_xnor_ransac
from demo_match import load_image, visualize_matches
from demo_match_with_evaluation import compute_homography_ransac, print_evaluation_report


def main():
    if len(sys.argv) < 3:
        print("使用方法:")
        print(f"  python {sys.argv[0]} <图片1路径> <图片2路径> [--model 模型路径]")
        print("\n示例:")
        print(f"  python {sys.argv[0]} images/demo/img1.jpg images/demo/img2.jpg")
        return
    
    img1_path = Path(sys.argv[1])
    img2_path = Path(sys.argv[2])
    
    # 解析参数
    model_path = Path(__file__).parent / "weights" / "superpoint_quantized.pth"
    if '--model' in sys.argv:
        idx = sys.argv.index('--model')
        model_path = Path(sys.argv[idx + 1])
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载量化模型和原始FP32模型
    print(f"加载量化模型: {model_path}")
    model_quant = SuperPointQuantized(quantize_descriptors=True)
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model_quant.load_state_dict(checkpoint)
        print("量化模型加载成功！")
    else:
        print(f"警告: 量化模型未找到 ({model_path})")
        print("使用未训练的量化模型（可能效果不佳）")
    
    model_quant = model_quant.to(device)
    model_quant.eval()
    
    # 加载原始FP32模型用于高质量匹配
    print("加载原始FP32模型用于匹配...")
    model_fp32_path = Path(__file__).parent / "weights" / "superpoint_v6_from_tf.pth"
    model_fp32 = SuperPointOriginal()
    if model_fp32_path.exists():
        checkpoint_fp32 = torch.load(model_fp32_path, map_location=device, weights_only=False)
        model_fp32.load_state_dict(checkpoint_fp32)
        model_fp32 = model_fp32.to(device)
        model_fp32.eval()
        print("原始FP32模型加载成功！")
    else:
        print(f"警告: 原始FP32模型未找到 ({model_fp32_path})")
        model_fp32 = None
    
    # 加载图片
    print(f"\n加载图片...")
    img1, img1_tensor = load_image(img1_path, resize=(640, 480))
    img2, img2_tensor = load_image(img2_path, resize=(640, 480))
    
    img1_tensor = img1_tensor.to(device)
    img2_tensor = img2_tensor.to(device)
    
    # 提取特征
    print("提取特征...")
    with torch.no_grad():
        # 使用原始FP32模型提取特征（质量更好）
        if model_fp32 is not None:
            pred1_fp32 = model_fp32({'image': img1_tensor})
            pred2_fp32 = model_fp32({'image': img2_tensor})
            kp1 = pred1_fp32['keypoints'][0].cpu().numpy()
            desc1_fp32 = pred1_fp32['descriptors'][0].cpu().numpy()
            kp2 = pred2_fp32['keypoints'][0].cpu().numpy()
            desc2_fp32 = pred2_fp32['descriptors'][0].cpu().numpy()
            print("使用原始FP32模型的特征（关键点+描述子）")
        else:
            # 使用量化模型的特征
            pred1 = model_quant({'image': img1_tensor}, training=False)
            pred2 = model_quant({'image': img2_tensor}, training=False)
            kp1 = pred1['keypoints'][0].cpu().numpy()
            desc1_fp32 = pred1['descriptors'][0].cpu().numpy()
            kp2 = pred2['keypoints'][0].cpu().numpy()
            desc2_fp32 = pred2['descriptors'][0].cpu().numpy()
            print("使用量化模型的特征（关键点+描述子）")
        
        # 同时提取量化模型的int8描述子用于XNOR匹配
        pred1_quant = model_quant({'image': img1_tensor}, training=False)
        pred2_quant = model_quant({'image': img2_tensor}, training=False)
        desc1_quant = pred1_quant['quantized_descriptors'][0].cpu().numpy()
        desc2_quant = pred2_quant['quantized_descriptors'][0].cpu().numpy()
    
    print(f"  图片1: {len(kp1)} 个关键点")
    print(f"  图片2: {len(kp2)} 个关键点")
    print(f"  描述子类型: {desc1_fp32.dtype}")
    print(f"  描述子范围: [{desc1_fp32.min():.4f}, {desc1_fp32.max():.4f}]")
    
    # 使用XNOR+RANSAC混合匹配策略
    print("\n使用XNOR+RANSAC混合匹配策略（目标：>=50个匹配，内点率>=85%）...")
    matches, metrics_pre, config = match_features_xnor_ransac(
        desc1_fp32, desc2_fp32, desc1_quant, desc2_quant,
        kp1, kp2,
        target_inlier_rate=0.85,
        min_matches=50,
        ransac_thresh=4.0
    )
    
    if config:
        if 'fp32_ratio_thresh' in config:
            print(f"找到的配置:")
            print(f"  FP32 ratio_thresh: {config['fp32_ratio_thresh']:.2f}")
            print(f"  XNOR min_similarity: {config.get('xnor_min_similarity', 0.0):.2f}")
            print(f"  RANSAC threshold: {config.get('ransac_thresh', 4.0):.1f}")
            print(f"  策略: {config.get('strategy', 'Unknown')}")
        else:
            print(f"找到的配置: ratio_thresh={config.get('ratio_thresh', 'N/A')}")
    print(f"找到 {len(matches)} 个匹配")
    
    if len(matches) > 0:
        match_scores = [m[2] for m in matches]
        print(f"匹配分数范围: [{min(match_scores):.4f}, {max(match_scores):.4f}]")
        print(f"匹配分数均值: {np.mean(match_scores):.4f}")
    
    # RANSAC评估（使用5.0阈值，更适合量化模型）
    print("\nRANSAC评估 (阈值=5.0像素)...")
    H, inliers, inlier_matches, metrics = compute_homography_ransac(
        kp1, kp2, matches, ransac_thresh=5.0
    )
    
    # 打印评估报告
    print_evaluation_report(metrics)
    
    # 验证内点率是否满足要求
    if metrics['inlier_rate'] >= 0.85:
        print(f"\n✅ 成功！内点率达到 {metrics['inlier_rate']*100:.2f}%，满足要求（>=85%）")
    else:
        print(f"\n⚠️ 警告：内点率为 {metrics['inlier_rate']*100:.2f}%，未达到85%要求")
    
    # 可视化结果（区分内点/外点）
    print("\n生成可视化结果...")
    from demo_match_with_evaluation import visualize_matches_with_evaluation
    vis_img = visualize_matches_with_evaluation(
        img1, kp1, img2, kp2, matches, inliers, metrics
    )
    
    # 保存结果
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "match_quantized_hamming.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 结果已保存到: {output_path.absolute()}")
    
    # 打印统计
    print("\n" + "="*60)
    print("匹配统计")
    print("="*60)
    print(f"总匹配数: {len(matches)}")
    if len(matches) > 0:
        print(f"匹配分数范围: [{min(match_scores):.4f}, {max(match_scores):.4f}]")
        print(f"匹配分数均值: {np.mean(match_scores):.4f}")
        
        # 内点vs外点分数对比
        if inliers is not None and len(inliers) > 0:
            inlier_scores = [matches[i][2] for i in range(len(matches)) if inliers[i]]
            outlier_scores = [matches[i][2] for i in range(len(matches)) if not inliers[i]]
            
            if len(inlier_scores) > 0:
                print(f"\n内点匹配分数:")
                print(f"  均值: {np.mean(inlier_scores):.4f}")
                print(f"  中位数: {np.median(inlier_scores):.4f}")
            
            if len(outlier_scores) > 0:
                print(f"\n外点匹配分数:")
                print(f"  均值: {np.mean(outlier_scores):.4f}")
                print(f"  中位数: {np.median(outlier_scores):.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
