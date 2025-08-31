from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import logging
from matplotlib import image
import sys
import numpy as np
sys.path.append("..")
# from pose_estimation import deal_annotations
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
import torch
import cv2
from tqdm import tqdm
import os
import random
import torchvision.transforms as T
from PIL import Image, ImageDraw
logger = logging.getLogger(__name__)

root_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint'


def mask_joint(image,joints,MASK_JOINT_NUM=4):
    ## N,J,2 joints
    N,J = joints.shape[:2]
    _,_,width,height = image.shape
    re_joints = joints[:,:,:2]  + torch.randn((N,J,2)).cuda()*10
    re_joints = re_joints.int()
    size = torch.randint(10,20,(N,J,2)).int().cuda()

    x0 = re_joints[:,:,0]-size[:,:,0]
    y0 = re_joints[:,:,1]-size[:,:,1]

    x1 = re_joints[:,:,0]+size[:,:,0]
    y1 = re_joints[:,:,1]+size[:,:,1]

    torch.clamp_(x0,0,width)
    torch.clamp_(x1,0,width)
    torch.clamp_(y0,0,height)
    torch.clamp_(y1,0,height)

    for i in range(N):
        # num = np.random.randint(MASK_JOINT_NUM)
        # ind = np.random.choice(J, num)
        ind = np.random.choice(J, MASK_JOINT_NUM)
        for j in ind:
            image[i,:,y0[i,j]:y1[i,j],x0[i,j]:x1[i,j]] = 0
    return image



normalize = transforms.Normalize(
        mean=[0.548, 0.553, 0.551], std=[0.307, 0.307, 0.307]
    )

preprocess = transforms.Compose([
    transforms.ToTensor(),
    normalize
])

# def default_loader(img_path):
#     img = cv2.imread(img_path)
#     first_h, first_w, _ = img.shape
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img = cv2.resize(img, (192, 256))  # Resize to your target dimensions
#     img_tensor = preprocess(img)
#     return img_tensor, first_h, first_w

def default_loader(img_path):
    img = cv2.imread(img_path)
    first_h, first_w, _ = img.shape
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (192, 256))  # Resize to your target dimensions
    img_tensor = preprocess(img)  # Assuming preprocess is defined somewhere
    return img_tensor, first_h, first_w

def flip(img, joints, w=192, h=256):
    img = img[:, ::-1, :]
    joints[:, 0] = w - 1 - joints[:, 0]  # Adjust x-coordinates of keypoints
    return img, joints

def get_dir(src_point, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)

    src_result = [0, 0]
    src_result[0] = src_point[0] * cs - src_point[1] * sn
    src_result[1] = src_point[0] * sn + src_point[1] * cs

    return src_result

def get_3rd_point(a, b):
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)

def affine_transform(pt, t):
    new_pt = np.array([pt[0], pt[1], 1.]).T
    new_pt = np.dot(t, new_pt)
    return new_pt[:2]


def get_affine_transform(center,
                         scale,
                         rot,
                         output_size,
                         shift=np.array([0, 0], dtype=np.float32),
                         inv=0):
    
    if not isinstance(scale, np.ndarray) and not isinstance(scale, list):
        print(scale)
        scale = np.array([scale, scale])

    scale_tmp = scale * 200.0
    src_w = scale_tmp[0]
    dst_w = output_size[0]
    dst_h = output_size[1]

    rot_rad = np.pi * rot / 180
    src_dir = get_dir([0, src_w * -0.5], rot_rad)
    dst_dir = np.array([0, dst_w * -0.5], np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center + scale_tmp * shift
    src[1, :] = center + src_dir + scale_tmp * shift
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir

    src[2:, :] = get_3rd_point(src[0, :], src[1, :])
    dst[2:, :] = get_3rd_point(dst[0, :], dst[1, :])

    if inv:
        trans = cv2.getAffineTransform(np.float32(dst), np.float32(src))
    else:
        trans = cv2.getAffineTransform(np.float32(src), np.float32(dst))

    return trans


def read_annotations_files(images_path=None, data_path=None):
    if data_path is not None:
        keypoints_array_train = np.load(data_path)
    else:
        keypoints_array_train = None
    
    with open(images_path, 'r') as f:
        image_paths = f.read().strip().split('\n')
    
    # Return paths and keypoints without loading images into memory
    return keypoints_array_train, image_paths

def read_annotations_file_test():
    images_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/test_image_dir.txt"
    data_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_test.npy"
    keypoints_array_test = np.load(data_path)
    
    with open(images_path, 'r') as f:
        test_image_dir = f.read().strip().split('\n')
    
    # Return paths and keypoints, but not the images yet
    return keypoints_array_test, test_image_dir

class trainset(Dataset):
    def __init__(self, cfg, loader=None):
        super(trainset, self).__init__()
        
        # Read annotations (image paths and keypoints) - Don't load images yet
        if cfg.LABEL_LEN == 10:
            images_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/train_clean_image_dir_10.txt'
            data_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_train_clean_10.npy'
        if cfg.LABEL_LEN == 25:
            images_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/train_clean_image_dir_25.txt'
            data_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_train_clean_25.npy'
        elif cfg.LABEL_LEN == 50:
            images_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/train_clean_image_dir_50.txt'
            data_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_train_clean_50.npy'
        elif cfg.LABEL_LEN == 100:
            images_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/train_clean_image_dir.txt'
            data_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_train_clean.npy'
        
        if cfg.TRAIN.DINO == 384:
            dino_feat_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/unlabel_vitb_features.txt"
        elif cfg.TRAIN.DINO == 768:
            dino_feat_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/unlabel_vitl_features.txt"
        if cfg.TRAIN.DINO > 0:
            # self.dino_feat_path_list = read_annotations_files(images_path=dino_feat_path)[1]
            dino_feat_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/unlabel_vitb_features.txt"
            
        self.data = read_annotations_files(images_path=images_path, data_path=data_path)
        if cfg.TRAIN.G2LCPS:
            self.unsup_data = read_annotations_files(images_path='/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/unlabel_label_frames.txt')
        else:
            self.unsup_data = read_annotations_files(images_path='/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/unlabel_frames.txt')

        if cfg.TRAIN.MT:
            self.label_map_data = read_annotations_files(images_path='/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/high_freq_edges.txt')[1]
        self.images = self.data[1]  # List of image paths
        self.unsup_images = self.unsup_data[1]
        self.keypoints = self.data[0]  # Keypoints corresponding to images
        
        self.image_width = cfg.MODEL.IMAGE_SIZE[0]
        self.image_height = cfg.MODEL.IMAGE_SIZE[1]
        self.num_joints = cfg.MODEL.NUM_JOINTS
        self.sigma = cfg.MODEL.EXTRA.SIGMA
        self.image_size = np.array(cfg.MODEL.IMAGE_SIZE)
        self.heatmap_size = np.array(cfg.MODEL.EXTRA.HEATMAP_SIZE)
        self.target_type = 'gaussian'
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
        self.cfg = cfg
    def __getitem__(self, index):

        # rand_index = random.randint(0, len(self.images)-1)
        # rand_index = index % (len(self.images))
        rand_index = index
        if self.cfg.LABEL_LEN == 10 or self.cfg.LABEL_LEN == 25 or self.cfg.LABEL_LEN == 50:
            rand_index = rand_index % len(self.images)
        img_path =  os.path.join(root_path, self.images[rand_index])
        
        # Get the keypoints for the image
        joints = self.keypoints[rand_index]
        #仿射变换部分
        img = cv2.imread(img_path)
        first_h, first_w, _ = img.shape
        raw_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        c = np.array([first_w / 2, first_h / 2])
        s = np.array([first_w / 200, first_h / 200])
        if self.cfg.TRAIN.AFFINE:
            r = random.uniform(-30, 30) 
        else:
            #不进行数据增强
            r = 0
        trans = get_affine_transform(c, s, r, self.image_size)
        img = cv2.warpAffine(
            raw_img,
            trans,
            (int(self.image_size[0]), int(self.image_size[1])),
            flags=cv2.INTER_LINEAR)
        img = self.transform(img)
        
        for i in range(self.num_joints):
            joints[i, 0:2] = affine_transform(joints[i, 0:2], trans)  #把关键点也转化到现在的变换坐标上
            
        save = False
        if save:
            raw_img = cv2.resize(raw_img, (img.shape[1], img.shape[0]))
            save_img = np.concatenate((img, raw_img), axis=1)
            for i in range(self.num_joints):
                cv2.circle(save_img, (int(joints[i, 0]), int(joints[i, 1])), radius=3, color=(255, 0, 0), thickness=-1)
            output_img_path = os.path.join('temp_folder', f'img_{index}.png')
            folder_path = os.path.dirname(output_img_path)
            if not os.path.exists(folder_path):
                os.makedirs(folder_path, exist_ok=True)
            cv2.imwrite(output_img_path, save_img)
            

        target, target_weight = self.generate_target(joints)
        # Convert target and target weight to Torch tensors
        target = torch.from_numpy(target)
        target_weight = torch.from_numpy(target_weight)

        #unsup照常使用index，sup使用randint生成的
        # rand_index = index
        rand_index = random.randint(0, len(self.unsup_images)-1)
        unsup_img_path = os.path.join(root_path, self.unsup_images[rand_index])
        unsup_img = cv2.imread(unsup_img_path)

        first_h, first_w, _ = unsup_img.shape
        unsup_img = cv2.cvtColor(unsup_img, cv2.COLOR_BGR2RGB)
        c = np.array([first_w / 2, first_h / 2])
        s = np.array([first_w / 200, first_h / 200])
        r = random.uniform(-30, 30) 
        trans = get_affine_transform(c, s, r, self.image_size)
        unsup_img = cv2.warpAffine(
            unsup_img,
            trans,
            (int(self.image_size[0]), int(self.image_size[1])),
            flags=cv2.INTER_LINEAR)
        unsup_img = self.transform(unsup_img)
        
        ####读取labelmap
        if self.cfg.TRAIN.MT:
            unsup_labelmap_path = os.path.join(root_path, self.label_map_data[rand_index]) 
            # print(unsup_labelmap_path)
            unsup_labelmap = cv2.imread(unsup_labelmap_path, cv2.IMREAD_GRAYSCALE)
            # print(unsup_labelmap.shape)
            unsup_labelmap[unsup_labelmap>0] = 1
            unsup_labelmap = unsup_labelmap.astype(np.float32)
            # print(f"变换之前{unsup_labelmap.shape}")
            unsup_labelmap = cv2.warpAffine(
                unsup_labelmap,
                trans,
                (int(self.image_size[0]), int(self.image_size[1])),
                flags=cv2.INTER_LINEAR)
        else:
            unsup_labelmap = torch.tensor([0.0])
        if self.cfg.TRAIN.DINO > 0:
            dino_feat = torch.tensor([0.0])
            # dino_feat = np.load(self.dino_feat_path_list[rand_index])
            # c = np.array([dino_feat.shape[1] / 2, dino_feat.shape[0] / 2])
            # s = np.array([first_w / 200, first_h / 200])
            # r = random.uniform(-30, 30) 
            # trans = get_affine_transform(c, s, r, self.image_size)
            # dino_feat = cv2.warpAffine(
            # dino_feat,
            # trans,
            # (int(self.heatmap_size[0] / 2), int(self.heatmap_size[1] / 2)),
            # flags=cv2.INTER_LINEAR)
        else:
            dino_feat = torch.tensor([0.0])
        # print(f"变换之后{unsup_labelmap.shape}")
        joints_vis = torch.ones(joints.shape[0])
        return img, unsup_img, unsup_labelmap, target, target_weight, joints, dino_feat, joints_vis
 
    def __len__(self):
        # return len(self.unsup_images)
        if self.cfg.LABEL_LEN == 10 or self.cfg.LABEL_LEN == 25 or self.cfg.LABEL_LEN == 50:
            return 8300
        elif self.cfg.LABEL_LEN == 100:
            return len(self.images)
            # return int(len(self.images)*1.5)
        # return 512
    
    def generate_target(self, joints):
        '''
        :return: target, target_weight(1: represent visible, 0: represent invisible)
        '''
        target_weight = np.ones((self.num_joints, 1), dtype=np.float32)
        if self.target_type == 'gaussian':
            target = np.zeros((self.num_joints,
                               self.heatmap_size[1],
                               self.heatmap_size[0]),
                              dtype=np.float32)

            tmp_size = self.sigma * 3

            for joint_id in range(self.num_joints):
                feat_stride = self.image_size / self.heatmap_size
                mu_x = int(joints[joint_id][0] / feat_stride[0] + 0.5)
                mu_y = int(joints[joint_id][1] / feat_stride[1] + 0.5)
                # Check that any part of the gaussian is in-bounds
                ul = [int(mu_x - tmp_size), int(mu_y - tmp_size)]
                br = [int(mu_x + tmp_size + 1), int(mu_y + tmp_size + 1)]
                if ul[0] >= self.heatmap_size[0] or ul[1] >= self.heatmap_size[1] \
                        or br[0] < 0 or br[1] < 0:
                    # If not, just return the image as is
                    target_weight[joint_id] = 0
                    continue

                # # Generate gaussian
                size = 2 * tmp_size + 1
                x = np.arange(0, size, 1, np.float32)
                y = x[:, np.newaxis]
                x0 = y0 = size // 2
                # The gaussian is not normalized, we want the center value to equal 1
                g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * self.sigma ** 2))

                # Usable gaussian range
                g_x = max(0, -ul[0]), min(br[0], self.heatmap_size[0]) - ul[0]
                g_y = max(0, -ul[1]), min(br[1], self.heatmap_size[1]) - ul[1]
                # Image range
                img_x = max(0, ul[0]), min(br[0], self.heatmap_size[0])
                img_y = max(0, ul[1]), min(br[1], self.heatmap_size[1])

                v = target_weight[joint_id]
                if v > 0.5:
                    target[joint_id][img_y[0]:img_y[1], img_x[0]:img_x[1]] = \
                        g[g_y[0]:g_y[1], g_x[0]:g_x[1]]

        return target, target_weight
    

class testset(Dataset):

    def __init__(self, cfg, loader=None):
        super(testset, self).__init__()
        
        # Read annotations (image paths and keypoints) - Do not load images yet
        self.data = read_annotations_file_test()
        
        self.images = self.data[1]  # List of image paths
        self.keypoints = self.data[0]  # Keypoints corresponding to images
        self.loader = loader  # Assume loader handles loading and processing of images
        self.image_width = cfg.MODEL.IMAGE_SIZE[0]
        self.image_height = cfg.MODEL.IMAGE_SIZE[1]
        self.num_joints = cfg.MODEL.NUM_JOINTS
        self.sigma = cfg.MODEL.EXTRA.SIGMA
        self.image_size = np.array(cfg.MODEL.IMAGE_SIZE)
        self.heatmap_size = np.array(cfg.MODEL.EXTRA.HEATMAP_SIZE)
        self.target_type = 'gaussian'
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

    def __getitem__(self, index):
        # Load the image using the provided loader (this reads from disk)
        img_path = os.path.join(root_path, self.images[index])
        # img, first_h, first_w = default_loader(img_path)  # Assuming loader handles image loading
        
        # # Get the keypoints for this image
        joints = self.keypoints[index]
        # joints[:,0] = (192 / first_w) * joints[:,0]
        # joints[:,1] = (256 / first_h) * joints[:,1]
                #仿射变换部分

        img = cv2.imread(img_path)
        first_h, first_w, _ = img.shape
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        c = np.array([first_w / 2, first_h / 2])
        s = np.array([first_w / 200, first_h / 200])
        # r = random.uniform(-30, 30) 
        r = 0
        trans = get_affine_transform(c, s, r, self.image_size)
        img = cv2.warpAffine(
            img,
            trans,
            (int(self.image_size[0]), int(self.image_size[1])),
            flags=cv2.INTER_LINEAR)
        raw_img = img.copy()
        img = self.transform(img)
        for i in range(self.num_joints):
            joints[i, 0:2] = affine_transform(joints[i, 0:2], trans)  #把关键点也转化到现在的变换坐标上
        # Generate target heatmaps and target weights based on the keypoints
        target, target_weight = self.generate_target(joints)
        
        # Convert target and target weight to Torch tensors
        target = torch.from_numpy(target)
        target_weight = torch.from_numpy(target_weight)
        joints_vis = torch.ones(joints.shape[0])
        return img, target, target_weight, joints, raw_img, joints_vis

    def __len__(self):
        return len(self.images)

    def generate_target(self, joints):
        '''
        :return: target, target_weight(1: represent visible, 0: represent invisible)
        '''
        target_weight = np.ones((self.num_joints, 1), dtype=np.float32)
        if self.target_type == 'gaussian':
            target = np.zeros((self.num_joints,
                                self.heatmap_size[1],
                                self.heatmap_size[0]),
                                dtype=np.float32)

            tmp_size = self.sigma * 3

            for joint_id in range(self.num_joints):
                feat_stride = self.image_size / self.heatmap_size
                mu_x = int(joints[joint_id][0] / feat_stride[0] + 0.5)
                mu_y = int(joints[joint_id][1] / feat_stride[1] + 0.5)
                # Check that any part of the gaussian is in-bounds
                ul = [int(mu_x - tmp_size), int(mu_y - tmp_size)]
                br = [int(mu_x + tmp_size + 1), int(mu_y + tmp_size + 1)]
                if ul[0] >= self.heatmap_size[0] or ul[1] >= self.heatmap_size[1] \
                        or br[0] < 0 or br[1] < 0:
                    # If not, just return the image as is
                    target_weight[joint_id] = 0
                    continue

                # # Generate gaussian
                size = 2 * tmp_size + 1
                x = np.arange(0, size, 1, np.float32)
                y = x[:, np.newaxis]
                x0 = y0 = size // 2
                # The gaussian is not normalized, we want the center value to equal 1
                g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * self.sigma ** 2))

                # Usable gaussian range
                g_x = max(0, -ul[0]), min(br[0], self.heatmap_size[0]) - ul[0]
                g_y = max(0, -ul[1]), min(br[1], self.heatmap_size[1]) - ul[1]
                # Image range
                img_x = max(0, ul[0]), min(br[0], self.heatmap_size[0])
                img_y = max(0, ul[1]), min(br[1], self.heatmap_size[1])

                v = target_weight[joint_id]
                if v > 0.5:
                    target[joint_id][img_y[0]:img_y[1], img_x[0]:img_x[1]] = \
                        g[g_y[0]:g_y[1], g_x[0]:g_x[1]]

        return target, target_weight
