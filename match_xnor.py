"""XNOR匹配算法：使用XNOR运算进行快速二进制匹配
   将int8描述子转换为二进制表示，使用XNOR运算计算相似度
"""
import numpy as np
import torch


def int8_to_binary(desc_int8, method='sign'):
    """
    将int8描述子转换为二进制表示
    
    Args:
        desc_int8: [N, D] int8描述子，值范围[-128, 127]
        method: 转换方法
            - 'sign': 符号位二值化（最快，每个值1位）
            - 'unpackbits': 完整二进制展开（每个值8位）
            - 'threshold': 阈值二值化（每个值1位，可调阈值）
    
    Returns:
        desc_binary: [N, D_bin] 二进制描述子
    """
    if isinstance(desc_int8, torch.Tensor):
        desc_int8 = desc_int8.cpu().numpy()
    
    desc_int8 = desc_int8.astype(np.int8)
    N, D = desc_int8.shape
    
    if method == 'sign':
        # 符号位二值化：>0 -> 1, <=0 -> 0
        # 这是最快的二值化方法，每个值只占1位
        desc_binary = (desc_int8 > 0).astype(np.uint8)
        return desc_binary
    
    elif method == 'unpackbits':
        # 完整二进制展开：每个int8值转换为8位二进制
        desc_uint8 = desc_int8.astype(np.uint8)
        desc_binary = np.unpackbits(desc_uint8, axis=1)  # [N, D*8]
        return desc_binary
    
    elif method == 'threshold':
        # 阈值二值化：使用中位数或均值作为阈值
        threshold = np.median(desc_int8)
        desc_binary = (desc_int8 > threshold).astype(np.uint8)
        return desc_binary
    
    else:
        raise ValueError(f"Unknown method: {method}")


def xnor_popcount(desc1_binary, desc2_binary):
    """
    使用XNOR运算计算两个二进制描述子之间的相似度
    
    XNOR匹配原理：
    - XNOR(a, b) = 1 当 a == b 时
    - XNOR(a, b) = 0 当 a != b 时
    - 相似度 = popcount(XNOR(desc1, desc2)) / 总位数
    - 汉明距离 = 总位数 - popcount(XNOR(desc1, desc2))
    
    Args:
        desc1_binary: [N1, D_bin] 二进制描述子
        desc2_binary: [N2, D_bin] 二进制描述子
    
    Returns:
        similarities: [N1, N2] 相似度矩阵（0-1之间）
        distances: [N1, N2] 汉明距离矩阵
    """
    # 转换为numpy
    if isinstance(desc1_binary, torch.Tensor):
        desc1_binary = desc1_binary.cpu().numpy()
    if isinstance(desc2_binary, torch.Tensor):
        desc2_binary = desc2_binary.cpu().numpy()
    
    desc1_binary = desc1_binary.astype(np.uint8)
    desc2_binary = desc2_binary.astype(np.uint8)
    
    N1, D_bin = desc1_binary.shape
    N2 = desc2_binary.shape[0]
    
    # 使用向量化操作计算XNOR匹配
    # XNOR(a, b) = ~(a XOR b) = (a == b)
    # 相似度 = popcount(XNOR) / D_bin
    
    # 方法1：使用广播和位运算（对于二进制数据）
    # 由于numpy的位运算对uint8数组逐元素操作，我们需要展开计算
    
    # 更高效的方法：使用矩阵乘法
    # 对于二进制数据，相似度 = (desc1_binary @ desc2_binary.T + 
    #                            (~desc1_binary) @ (~desc2_binary).T) / D_bin
    # 但这需要desc_binary是0/1格式
    
    # 实际实现：使用逐元素比较
    desc1_expanded = desc1_binary[:, np.newaxis, :]  # [N1, 1, D_bin]
    desc2_expanded = desc2_binary[np.newaxis, :, :]   # [1, N2, D_bin]
    
    # XNOR: (desc1 == desc2)
    xnor_result = (desc1_expanded == desc2_expanded).astype(np.uint8)
    
    # Popcount: 计算每行中1的个数
    popcounts = xnor_result.sum(axis=2)  # [N1, N2]
    
    # 相似度 = popcount / 总位数
    similarities = popcounts.astype(np.float32) / D_bin
    
    # 汉明距离 = 总位数 - popcount
    distances = D_bin - popcounts
    
    return similarities, distances


def match_features_xnor(desc1_int8, desc2_int8, ratio_thresh=0.8, 
                         min_similarity=0.7, max_distance=None):
    """
    使用XNOR运算进行特征匹配
    
    Args:
        desc1_int8, desc2_int8: [N, D] int8描述子
        ratio_thresh: Lowe's ratio test阈值
        min_similarity: 最小相似度阈值
        max_distance: 最大汉明距离（可选）
    
    Returns:
        matches: [(idx1, idx2, similarity), ...] 匹配列表
    """
    # 转换为二进制
    desc1_binary = int8_to_binary(desc1_int8)
    desc2_binary = int8_to_binary(desc2_int8)
    
    # 计算XNOR相似度和距离
    similarities, distances = xnor_popcount(desc1_binary, desc2_binary)
    
    # 如果没有指定max_distance，根据距离分布自动设置
    if max_distance is None:
        dist_flat = distances.flatten()
        max_distance = np.percentile(dist_flat, 25)  # 25%分位数
    
    matches = []
    
    # 从desc1到desc2的匹配
    for i in range(len(desc1_int8)):
        sims = similarities[i]
        dists = distances[i]
        
        # 排序（相似度越高越好）
        sorted_idx = np.argsort(sims)[::-1]  # 降序
        
        if len(sorted_idx) >= 2:
            best_idx = sorted_idx[0]
            second_best_idx = sorted_idx[1]
            best_sim = sims[best_idx]
            second_best_sim = sims[second_best_idx]
            best_dist = dists[best_idx]
            
            # Lowe's ratio test: ratio = distance_first / distance_second
            # 对于相似度，ratio = second_best_sim / best_sim（越小越好）
            if best_sim > 0:
                ratio = second_best_sim / best_sim
                valid = ratio < ratio_thresh
                
                # 距离检查
                if max_distance is not None:
                    valid = valid and best_dist < max_distance
                
                # 相似度检查
                valid = valid and best_sim >= min_similarity
                
                if valid:
                    matches.append((i, best_idx, float(best_sim)))
        elif len(sorted_idx) == 1:
            best_idx = sorted_idx[0]
            best_sim = sims[best_idx]
            best_dist = dists[best_idx]
            if (max_distance is None or best_dist < max_distance) and best_sim >= min_similarity:
                matches.append((i, best_idx, float(best_sim)))
    
    # 去重：如果img2的同一个点被多个img1的点匹配，只保留相似度最高的
    img2_matches = {}
    for idx1, idx2, sim in matches:
        if idx2 not in img2_matches or sim > img2_matches[idx2][2]:
            img2_matches[idx2] = (idx1, idx2, sim)
    
    matches = list(img2_matches.values())
    matches.sort(key=lambda x: x[2], reverse=True)
    return matches


def match_features_xnor_mutual(desc1_int8, desc2_int8, ratio_thresh=0.8,
                                min_similarity=0.7, max_distance=None):
    """
    使用XNOR运算进行互最近邻匹配（Mutual Nearest Neighbor）
    确保一对一匹配，质量更高
    
    Args:
        desc1_int8, desc2_int8: [N, D] int8描述子
        ratio_thresh: Lowe's ratio test阈值
        min_similarity: 最小相似度阈值
        max_distance: 最大汉明距离（可选）
    
    Returns:
        matches: [(idx1, idx2, similarity), ...] 匹配列表（一对一）
    """
    # 转换为二进制
    desc1_binary = int8_to_binary(desc1_int8)
    desc2_binary = int8_to_binary(desc2_int8)
    
    # 计算XNOR相似度和距离
    similarities, distances = xnor_popcount(desc1_binary, desc2_binary)
    
    if max_distance is None:
        dist_flat = distances.flatten()
        max_distance = np.percentile(dist_flat, 25)
    
    # 第一步：从desc1到desc2的匹配
    matches_1to2 = {}
    
    for i in range(len(desc1_int8)):
        sims = similarities[i]
        dists = distances[i]
        sorted_idx = np.argsort(sims)[::-1]
        
        if len(sorted_idx) >= 2:
            best_idx = sorted_idx[0]
            second_best_idx = sorted_idx[1]
            best_sim = sims[best_idx]
            second_best_sim = sims[second_best_idx]
            best_dist = dists[best_idx]
            
            if best_sim > 0:
                ratio = second_best_sim / best_sim
                valid = ratio < ratio_thresh
                if max_distance is not None:
                    valid = valid and best_dist < max_distance
                valid = valid and best_sim >= min_similarity
                
                if valid:
                    matches_1to2[i] = (best_idx, best_dist, best_sim, ratio)
        elif len(sorted_idx) == 1:
            best_idx = sorted_idx[0]
            best_sim = sims[best_idx]
            best_dist = dists[best_idx]
            if (max_distance is None or best_dist < max_distance) and best_sim >= min_similarity:
                matches_1to2[i] = (best_idx, best_dist, best_sim, 0.0)
    
    # 第二步：从desc2到desc1的匹配
    matches_2to1 = {}
    similarities_T = similarities.T
    distances_T = distances.T
    
    for j in range(len(desc2_int8)):
        sims = similarities_T[j]
        dists = distances_T[j]
        sorted_idx = np.argsort(sims)[::-1]
        
        if len(sorted_idx) >= 2:
            best_idx = sorted_idx[0]
            second_best_idx = sorted_idx[1]
            best_sim = sims[best_idx]
            second_best_sim = sims[second_best_idx]
            best_dist = dists[best_idx]
            
            if best_sim > 0:
                ratio = second_best_sim / best_sim
                valid = ratio < ratio_thresh
                if max_distance is not None:
                    valid = valid and best_dist < max_distance
                valid = valid and best_sim >= min_similarity
                
                if valid:
                    matches_2to1[j] = (best_idx, best_dist, best_sim, ratio)
        elif len(sorted_idx) == 1:
            best_idx = sorted_idx[0]
            best_sim = sims[best_idx]
            best_dist = dists[best_idx]
            if (max_distance is None or best_dist < max_distance) and best_sim >= min_similarity:
                matches_2to1[j] = (best_idx, best_dist, best_sim, 0.0)
    
    # 第三步：只保留互最近邻匹配
    final_matches = []
    for i, (j, dist, sim, ratio) in matches_1to2.items():
        if j in matches_2to1:
            j_best_match, j_dist, j_sim, j_ratio = matches_2to1[j]
            if j_best_match == i:  # 互最近邻
                avg_sim = (sim + j_sim) / 2.0
                if ratio < ratio_thresh and j_ratio < ratio_thresh:
                    final_matches.append((i, j, avg_sim))
    
    final_matches.sort(key=lambda x: x[2], reverse=True)
    return final_matches
