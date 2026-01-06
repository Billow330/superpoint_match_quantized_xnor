"""XNOR+RANSAC混合匹配策略：
   1. 使用FP32描述子进行初步匹配（找到更多候选）
   2. 使用XNOR进行快速预筛选（去除明显错误的匹配）
   3. 使用RANSAC进行最终筛选（确保高内点率）
"""
import numpy as np
import torch
from demo_match import match_features
from demo_match_with_evaluation import compute_homography_ransac
from match_xnor import int8_to_binary, xnor_popcount


def match_features_xnor_ransac(desc1_fp32, desc2_fp32, desc1_int8, desc2_int8,
                                kp1, kp2,
                                target_inlier_rate=0.85,
                                min_matches=50,
                                ransac_thresh=4.0):
    """
    XNOR+RANSAC混合匹配策略
    
    策略：
    1. 使用FP32描述子进行初步匹配（ratio_thresh=0.95，找到更多候选）
    2. 使用XNOR进行快速预筛选（去除明显错误的匹配，保留相似度较高的）
    3. 使用RANSAC进行最终筛选（确保高内点率）
    
    Args:
        desc1_fp32, desc2_fp32: FP32描述子
        desc1_int8, desc2_int8: int8量化描述子
        kp1, kp2: 关键点
        target_inlier_rate: 目标内点率
        min_matches: 最小匹配数
        ransac_thresh: RANSAC阈值
    
    Returns:
        matches: 最终匹配列表（RANSAC内点）
        metrics: 评估指标
        config: 使用的配置
    """
    print(f"使用XNOR+RANSAC混合匹配策略（目标：>={min_matches}个匹配，内点率>={target_inlier_rate*100:.0f}%）")
    
    # 转换为numpy
    if isinstance(desc1_int8, torch.Tensor):
        desc1_int8 = desc1_int8.cpu().numpy()
    if isinstance(desc2_int8, torch.Tensor):
        desc2_int8 = desc2_int8.cpu().numpy()
    
    desc1_int8 = desc1_int8.astype(np.int8)
    desc2_int8 = desc2_int8.astype(np.int8)
    
    # 将int8描述子转换为二进制（使用符号位二值化，最快）
    desc1_binary = int8_to_binary(desc1_int8, method='sign')
    desc2_binary = int8_to_binary(desc2_int8, method='sign')
    
    # 计算XNOR相似度矩阵（一次性计算，后续复用）
    xnor_similarities, xnor_distances = xnor_popcount(desc1_binary, desc2_binary)
    
    # 尝试不同的FP32匹配参数和XNOR筛选阈值
    fp32_ratio_threshs = [0.95, 1.0]
    xnor_min_sims = [0.35, 0.40, 0.45, 0.50]  # XNOR相似度阈值（较低，只去除明显错误的）
    ransac_threshs = [4.0, 5.0, 6.0]  # 尝试不同的RANSAC阈值
    
    best_matches = None
    best_metrics = None
    best_config = None
    
    for fp32_ratio in fp32_ratio_threshs:
        # 步骤1：使用FP32描述子进行初步匹配
        fp32_matches = match_features(desc1_fp32, desc2_fp32, ratio_thresh=fp32_ratio)
        
        if len(fp32_matches) < min_matches:
            continue
        
        print(f"\n步骤1 - FP32匹配数: {len(fp32_matches)} (ratio_thresh={fp32_ratio:.2f})")
        
        # 步骤2：使用XNOR进行快速预筛选
        for xnor_min_sim in xnor_min_sims:
            xnor_filtered = []
            
            for idx1, idx2, fp32_sim in fp32_matches:
                # 检查XNOR相似度（只去除明显错误的匹配）
                xnor_sim = xnor_similarities[idx1, idx2]
                
                # XNOR相似度阈值设置较低，只去除明显错误的匹配
                if xnor_sim >= xnor_min_sim:
                    # 保留此匹配（结合FP32和XNOR相似度）
                    combined_sim = 0.8 * fp32_sim + 0.2 * xnor_sim
                    xnor_filtered.append((idx1, idx2, combined_sim))
            
            if len(xnor_filtered) < min_matches:
                continue
            
            # 去重
            img2_matches = {}
            for idx1, idx2, sim in xnor_filtered:
                if idx2 not in img2_matches or sim > img2_matches[idx2][2]:
                    img2_matches[idx2] = (idx1, idx2, sim)
            
            xnor_filtered = list(img2_matches.values())
            
            if len(xnor_filtered) < min_matches:
                continue
            
            print(f"  步骤2 - XNOR筛选后: {len(xnor_filtered)}个匹配 (XNOR min_sim={xnor_min_sim:.2f})")
            
            # 步骤3：使用RANSAC进行最终筛选（尝试不同的RANSAC阈值）
            for ransac_t in ransac_threshs:
                H, inliers, _, metrics = compute_homography_ransac(
                    kp1, kp2, xnor_filtered, ransac_thresh=ransac_t
                )
                
                # 只保留内点
                inlier_matches = [xnor_filtered[i] for i in range(len(xnor_filtered)) if inliers[i]]
                inlier_rate = metrics['inlier_rate']
                num_inliers = len(inlier_matches)
                
                print(f"  步骤3 - RANSAC筛选后 (thresh={ransac_t:.1f}): {num_inliers}个内点, 内点率={inlier_rate*100:.2f}%")
                
                # 如果满足条件，返回结果
                if num_inliers >= min_matches and inlier_rate >= target_inlier_rate:
                    print(f"✅ 找到满足条件的配置!")
                    return inlier_matches, metrics, {
                        'fp32_ratio_thresh': fp32_ratio,
                        'xnor_min_similarity': xnor_min_sim,
                        'ransac_thresh': ransac_t,
                        'strategy': 'XNOR+RANSAC'
                    }
                
                # 记录最佳配置
                if best_matches is None or (num_inliers >= min_matches and
                                           (inlier_rate > best_metrics['inlier_rate'] or
                                            (inlier_rate == best_metrics['inlier_rate'] and num_inliers > len(best_matches)))):
                    best_matches = inlier_matches
                    best_metrics = metrics
                    best_config = {
                        'fp32_ratio_thresh': fp32_ratio,
                        'xnor_min_similarity': xnor_min_sim,
                        'ransac_thresh': ransac_t,
                        'strategy': 'XNOR+RANSAC'
                    }
    
    # 如果没找到满足条件的，返回最佳配置
    if best_matches is not None:
        print(f"\n未找到完全满足条件的配置，返回最佳配置:")
        return best_matches, best_metrics, best_config
    
    # 如果还是没找到，返回最宽松的配置（不使用XNOR筛选）
    print("\n未找到满足条件的配置，返回最宽松配置（不使用XNOR筛选）...")
    fp32_matches = match_features(desc1_fp32, desc2_fp32, ratio_thresh=1.0)
    H, inliers, _, metrics = compute_homography_ransac(
        kp1, kp2, fp32_matches, ransac_thresh=ransac_thresh
    )
    inlier_matches = [fp32_matches[i] for i in range(len(fp32_matches)) if inliers[i]]
    return inlier_matches, metrics, {
        'fp32_ratio_thresh': 1.0,
        'xnor_min_similarity': 0.0,
        'ransac_thresh': ransac_thresh,
        'strategy': 'RANSAC only'
    }
