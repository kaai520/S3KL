import json
import numpy as np
import random


def extract_data(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 排序数据
    data.sort(key=lambda x: x['image'])

    label_length = int(len(data) * 0.25)
    random.seed(42)  # 设置随机种子，确保结果可复现
    random.shuffle(data)
    label_data = data[:label_length]
    unlabel_data = data[label_length:]
    # 处理标注数据（label）
    label_image_paths = [item['image'] for item in label_data]
    label_joints_vis_list = [item['joints_vis'] for item in label_data]
    label_joints_vis_np = np.array(label_joints_vis_list)
    label_joints_list = [item['joints'] for item in label_data]
    label_joints_np = np.array(label_joints_list)
    label_center_list = [item['center'] for item in label_data]
    label_center_np = np.array(label_center_list)
    label_scale_list = [item['scale'] for item in label_data]
    label_scale_np = np.array(label_scale_list)

    # 保存标注数据的 images 路径到 txt 文件
    with open('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/image_paths_label_25%.txt', 'w') as f:
        for path in label_image_paths:
            f.write('/mnt/cephfs/dataset/mpii/images/' + path + '\n')

    # 保存标注数据的 joints_vis 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/joints_vis_label_25%.npy',
            label_joints_vis_np)

    # 保存标注数据的 joints 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/joints_label_25%.npy',
            label_joints_np)
 # 保存标注数据的 center 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/center_label_25%.npy',
            label_center_np)

    # 保存标注数据的 scale 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/scale_label_25%.npy',
            label_scale_np)

    # 处理未标注数据（unlabel）
    unlabel_image_paths = [item['image'] for item in unlabel_data]
    unlabel_joints_vis_list = [item['joints_vis'] for item in unlabel_data]
    unlabel_joints_vis_np = np.array(unlabel_joints_vis_list)
    unlabel_joints_list = [item['joints'] for item in unlabel_data]
    unlabel_joints_np = np.array(unlabel_joints_list)
    
    unlabel_center_list = [item['center'] for item in unlabel_data]
    unlabel_center_np = np.array(unlabel_center_list)
    unlabel_scale_list = [item['scale'] for item in unlabel_data]
    unlabel_scale_np = np.array(unlabel_scale_list)

    # 保存未标注数据的 images 路径到 txt 文件
    with open('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/image_paths_unlabel_75%.txt', 'w') as f:
        for path in unlabel_image_paths:
            f.write('/mnt/cephfs/dataset/mpii/images/' + path + '\n')

    # 保存未标注数据的 joints_vis 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/joints_vis_unlabel_75%.npy',
            unlabel_joints_vis_np)

    # 保存未标注数据的 joints 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/joints_unlabel_75%.npy',
            unlabel_joints_np)

        #保存标注数据的 center 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/center_unlabel_75%.npy',
            unlabel_center_np)

    # 保存标注数据的 scale 到 numpy 文件
    np.save('/mnt/cephfs/home/chenchuanshen/medical_rgpose/lib/dataset/make_mpii_dataset/scale_unlabel_75%.npy',
            unlabel_scale_np)

if __name__ == "__main__":
    json_path = '/mnt/cephfs/dataset/mpii/annot/train.json'
    extract_data(json_path)
    