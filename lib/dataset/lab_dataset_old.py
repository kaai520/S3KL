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
logger = logging.getLogger(__name__)

root_path = '/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint'


def read_annotations_files_old(w=192, h=256, images_path=None, data_path=None):
    # images_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/train_clean_image_dir.txt"
    # data_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_train_clean.npy"
    if data_path is not None:
        keypoints_array_train = np.load(data_path)
    else:
        keypoints_array_train = None
    # train_image_dir = open("./dataset/train_image_dir.txt", "r").readlines()
    with open(images_path, 'r') as f:
        train_image_dir = f.read().strip().split('\n')
    imgs = []
    print('loading training images...')
    for i in tqdm(range(len(train_image_dir))):
        # train_image_dir[i] = train_image_dir[i][:-1]
        img_path = os.path.join(root_path,train_image_dir[i].strip())
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        first_h, first_w, _ = img.shape
        img = cv2.resize(img, (w, h))
        imgs.append(img)
        if data_path is not None:
            keypoints_array_train[i,:,0] = (w/first_w) * keypoints_array_train[i,:,0]
            keypoints_array_train[i,:,1] = (h/first_h) * keypoints_array_train[i,:,1]
        # if i == 128:
        #     break
        # for j in range(8):
        #     keypoints_array_train[i][j][0] = (192/first_w) * keypoints_array_train[i][j][0]
        #     keypoints_array_train[i][j][1] = (256/first_h) * keypoints_array_train[i][j][1]
    return keypoints_array_train, imgs

def read_annotations_file_test_old(w=192,h=256):
    images_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/test_image_dir.txt"
    data_path = "/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_test.npy"
    keypoints_array_test = np.load(data_path)
    with open(images_path, 'r') as f:
        test_image_dir = f.read().strip().split('\n')
    imgs = []
    print('loading testing images...')
    for i in tqdm(range(len(test_image_dir))):
        img = cv2.imread(os.path.join(root_path,test_image_dir[i].strip()))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        first_h, first_w, _ = img.shape
        img = cv2.resize(img, (w, h))
        imgs.append(img)
        keypoints_array_test[i,:,0] = (w/first_w) * keypoints_array_test[i,:,0]
        keypoints_array_test[i,:,1] = (h/first_h) * keypoints_array_test[i,:,1]
        # if i == 128:
        #     break
        # for j in range(8):
        #     keypoints_array_test[i][j][0] = (192/first_w) * keypoints_array_test[i][j][0]
        #     keypoints_array_test[i][j][1] = (256/first_h) * keypoints_array_test[i][j][1]
    return keypoints_array_test, imgs

class MosaicTransform:
    """
    自定义马赛克数据增强变换
    """
    def __init__(self, block_size):
        """
        :param block_size: 马赛克块的大小
        """
        self.block_size = block_size

    def __call__(self, img):
        """
        对输入图像应用马赛克效果
        :param img: 输入图像 (PIL Image or NumPy array)
        :return: 处理后的图像 (PIL Image)
        """
        h, w, c = img.shape
        h_block = h // self.block_size
        w_block = w // self.block_size

        # 调整到较小分辨率再放大，模拟马赛克
        small_img = cv2.resize(img, (w_block, h_block), interpolation=cv2.INTER_LINEAR)
        mosaic_img = cv2.resize(small_img, (w, h), interpolation=cv2.INTER_NEAREST)

        # 转换回PIL图像
        return mosaic_img


normalize = transforms.Normalize(
        mean=[0.548, 0.553, 0.551], std=[0.307, 0.307, 0.307]
    )
train_preprocess = transforms.Compose([
    transforms.ToTensor(),
    normalize
])

test_preprocess = transforms.Compose([
    transforms.ToTensor(),
    normalize
])



def train_loader(img):
    img_tensor = train_preprocess(img)
    return img_tensor

def test_loader(img):
    img_tensor = test_preprocess(img)
    return img_tensor


    
class trainset_old(Dataset):

    def __init__(self, cfg, loader=train_loader):
        super(trainset, self).__init__()
        self.data = read_annotations_files(w=cfg.MODEL.IMAGE_SIZE[0],h=cfg.MODEL.IMAGE_SIZE[1], 
                                           images_path='/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/train_clean_image_dir.txt', 
                                           data_path='/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/keypoints_array_train_clean.npy')
        self.unsup_data = read_annotations_files(w=cfg.MODEL.IMAGE_SIZE[0],h=cfg.MODEL.IMAGE_SIZE[1], images_path='/mnt/cephfs/home/zhoukai/Codes/vfss/vfss_keypoint/unlabel_frames.txt', )
        self.images = self.data[1]  # imgs after resized
        self.unsup_images = self.unsup_data[1]
        self.keypoints = self.data[0]  # keypoints after resized
        self.loader = loader
        self.image_width = cfg.MODEL.IMAGE_SIZE[0]
        self.image_height = cfg.MODEL.IMAGE_SIZE[1]
        self.num_joints = cfg.MODEL.NUM_JOINTS
        self.sigma = cfg.MODEL.EXTRA.SIGMA
        self.image_size = np.array(cfg.MODEL.IMAGE_SIZE)
        self.heatmap_size = np.array(cfg.MODEL.EXTRA.HEATMAP_SIZE)
        self.target_type = 'gaussian'
        

    def __getitem__(self, index):
        unsup_img = self.loader(self.unsup_images[index])
        rand_index = random.randint(0, len(self.images) - 1)
        img = self.loader(self.images[rand_index])
        joints = self.keypoints[index]
        target, target_weight = self.generate_target(self.keypoints[index])
        target = torch.from_numpy(target)
        target_weight = torch.from_numpy(target_weight)
        
        return img, unsup_img, target, target_weight, joints

    def __len__(self):
        return len(self.unsup_images)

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
        self.data = read_annotations_file_test(w=cfg.MODEL.IMAGE_SIZE[0], h=cfg.MODEL.IMAGE_SIZE[1])
        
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

    def __getitem__(self, index):
        # Load the image using the provided loader (this reads from disk)
        img_path = self.images[index]
        img = default_loader(img_path)  # loader handles the image loading and transformations
        
        # Get the keypoints for this image
        joints = self.keypoints[index]
        
        # Generate target heatmaps and target weights based on the keypoints
        target, target_weight = self.generate_target(self.keypoints[index])
        
        # Convert target and target weight to Torch tensors
        target = torch.from_numpy(target)
        target_weight = torch.from_numpy(target_weight)
        
        return img, target, target_weight, joints

    def __len__(self):
        return len(self.images)

    def generate_target(self, joints):
        '''
        :return: target, target_weight (1: visible, 0: invisible)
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
                
                # Check that any part of the Gaussian is within bounds
                ul = [int(mu_x - tmp_size), int(mu_y - tmp_size)]
                br = [int(mu_x + tmp_size + 1), int(mu_y + tmp_size + 1)]
                if ul[0] >= self.heatmap_size[0] or ul[1] >= self.heatmap_size[1] \
                        or br[0] < 0 or br[1] < 0:
                    target_weight[joint_id] = 0
                    continue

                # Generate Gaussian heatmap
                size = 2 * tmp_size + 1
                x = np.arange(0, size, 1, np.float32)
                y = x[:, np.newaxis]
                x0 = y0 = size // 2
                g = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * self.sigma ** 2))

                # Usable Gaussian range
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
    

class testset_old(Dataset):

    def __init__(self, cfg, loader=test_loader):
        super(testset, self).__init__()
        self.data = read_annotations_file_test(w=cfg.MODEL.IMAGE_SIZE[0],h=cfg.MODEL.IMAGE_SIZE[1])
        self.images = self.data[1]  # imgs after resized
        self.keypoints = self.data[0]  # keypoints after resized
        self.loader = loader
        self.image_width = cfg.MODEL.IMAGE_SIZE[0]
        self.image_height = cfg.MODEL.IMAGE_SIZE[1]
        self.num_joints = cfg.MODEL.NUM_JOINTS
        self.sigma = cfg.MODEL.EXTRA.SIGMA
        self.image_size = np.array(cfg.MODEL.IMAGE_SIZE)
        self.heatmap_size = np.array(cfg.MODEL.EXTRA.HEATMAP_SIZE)
        self.target_type = 'gaussian'

    def __getitem__(self, index):
        img = self.loader(self.images[index])
        joints = self.keypoints[index]
        target, target_weight = self.generate_target(self.keypoints[index])
        target = torch.from_numpy(target)
        target_weight = torch.from_numpy(target_weight)
        return img, target, target_weight, joints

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
        
    # def evaluate():
                