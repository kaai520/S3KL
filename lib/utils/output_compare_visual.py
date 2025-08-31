import numpy as np

def calculate_euclidean_distances(pred, gt):
    """
    批量计算模型预测和ground truth之间的欧式距离。
    
    参数：
    - pred: 预测关键点，形状为 (bs, 8, 2)
    - gt: ground truth，形状为 (bs, 8, 2)
    
    返回：
    - distances: 每个样本的欧氏距离，形状为 (bs, 8)
    """
    # 计算每个关键点的欧式距离
    distances = np.linalg.norm(pred - gt, axis=2)  # shape: (bs, 8)
    
    # 返回每个样本的距离总和
    return np.sum(distances, axis=1)  # shape: (bs,)

def compare_model_predictions(model_a_pred_path, model_b_pred_path, gt_path, save_path_txt):
    # 加载预测和ground truth的npy文件
    model_a_pred = np.load(model_a_pred_path)
    model_b_pred = np.load(model_b_pred_path)
    gt = np.load(gt_path)

    # 批量计算欧氏距离
    dist_a = calculate_euclidean_distances(model_a_pred, gt)
    dist_b = calculate_euclidean_distances(model_b_pred, gt)
    
    # 计算欧式距离的差值
    distance_differences = dist_a - dist_b
    
    # 按照差值从小到大排序
    sorted_indices = np.argsort(distance_differences)
    

    # 保存排序后的索引到.txt文件
    np.savetxt(save_path_txt, sorted_indices, fmt="%d")
    
    print(f"排序后的索引已保存至 {save_path_txt}")
# 使用示例
model_a_pred_path = '/mnt/cephfs/home/chenchuanshen/medical_rgpose/our_best_pred_npy.npy'  # 替换为实际路径
model_b_pred_path = '/mnt/cephfs/home/chenchuanshen/medical_rgpose/pureA_pred_npy.npy'  # 替换为实际路径
gt_path = '/mnt/cephfs/home/chenchuanshen/medical_rgpose/gt_npy.npy'                      # 替换为实际路径
save_path_txt = 'sorted_indices.txt'    # 保存为.txt文件x

sorted_indices = compare_model_predictions(model_a_pred_path, model_b_pred_path, gt_path, save_path_txt)
print("排序后的索引：", sorted_indices)