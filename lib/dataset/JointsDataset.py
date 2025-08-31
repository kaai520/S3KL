# ------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# Modified by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.transforms import get_affine_transform
from utils.transforms import affine_transform
from utils.transforms import fliplr_joints
import torchvision.transforms as transforms
import os
from PIL import Image
import sparse
logger = logging.getLogger(__name__)
def get_palette(num_cls=20):
        """ Returns the color map for visualizing the segmentation mask.
    Args:
        num_cls: Number of classes
    Returns:
        The color map
    """
        n = num_cls
        palette = [0] * (n * 3)
        for j in range(0, n):
            lab = j
            palette[j * 3 + 0] = 0
            palette[j * 3 + 1] = 0
            palette[j * 3 + 2] = 0
            i = 0
            while lab:
                palette[j * 3 + 0] |= (((lab >> 0) & 1) << (7 - i))
                palette[j * 3 + 1] |= (((lab >> 1) & 1) << (7 - i))
                palette[j * 3 + 2] |= (((lab >> 2) & 1) << (7 - i))
                i += 1
                lab >>= 3
        return palette
class JointsDataset(Dataset):
    def __init__(self, cfg, root, image_set, is_train, transform=None):
        self.num_joints = 0
        self.pixel_std = 200
        self.flip_pairs = []
        self.parent_ids = []

        self.is_train = is_train
        self.root = root
        self.image_set = image_set

        self.output_path = cfg.OUTPUT_DIR
        self.data_format = cfg.DATASET.DATA_FORMAT

        self.scale_factor = cfg.DATASET.SCALE_FACTOR
        self.rotation_factor = cfg.DATASET.ROT_FACTOR
        self.flip = cfg.DATASET.FLIP

        self.image_size = cfg.MODEL.IMAGE_SIZE
        self.target_type = cfg.MODEL.EXTRA.TARGET_TYPE
        self.heatmap_size = cfg.MODEL.EXTRA.HEATMAP_SIZE
        self.sigma = cfg.MODEL.EXTRA.SIGMA

        self.color_rgb = cfg.DATASET.COLOR_RGB
        self.num_joints_half_body = cfg.DATASET.NUM_JOINTS_HALF_BODY
        self.prob_half_body = cfg.DATASET.PROB_HALF_BODY

        self.transform = transform
            
        self.db = []
        self.label_map = cfg.TRAIN.LABEL_MAP
        self.image_width = cfg.MODEL.IMAGE_SIZE[0]
        self.image_height = cfg.MODEL.IMAGE_SIZE[1]
        self.aspect_ratio = self.image_width * 1.0 / self.image_height
        self.num_joints = 24
        self.palette = get_palette(7)
        self.union_joints = {
            0: 'root',   #0
            1: 'rhip', #1
            2: 'rkne', #1
            3: 'rank', #1
            4: 'lhip', #1
            5: 'lkne', #1
            6: 'lank', #1
            7: 'belly',  #7
            8: 'thorax', #8
            9: 'neck', #9
            10: 'upper neck', #10
            11: 'nose', #1
            12: 'head',  #12
            13: 'head top', #13
            14: 'lsho', #1
            15: 'lelb', #1
            16: 'lwri', #1
            17: 'rsho', #1
            18: 'relb', #1
            19: 'rwri', #1
            20: 'reye', #1
            21: 'leye', #1
            22: 'rear', #1
            23: 'lear', #!
        }

        self.upper_body_ids = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
        self.lower_body_ids = (0, 1, 2, 3, 4, 5, 6)

        self.actual_joints = {}
        self.u2a_mapping = {}
        self.labelmap_path = cfg.TRAIN.LABEL_MAP
    def get_mapping(self):
        union_keys = list(self.union_joints.keys())
        union_values = list(self.union_joints.values())

        mapping = {k: '*' for k in union_keys}
        for k, v in self.actual_joints.items():
            idx = union_values.index(v)  #找到nose在union_values中的下标
            key = union_keys[idx] #根据下标找到key值
            mapping[key] = k  #在mapping中的key对应真实的key 也就是这里的下标对应真实的下标是多少 比如mapping[11]是nose ，在coco中nose是0 那么mapping11就是0
        return mapping

    def do_mapping(self):
        mapping = self.u2a_mapping
        for item in self.db:
            joints = item['joints_3d']
            joints_vis = item['joints_3d_vis']

            njoints = len(mapping)
            joints_union = np.zeros(shape=(njoints, 3))
            joints_union_vis = np.zeros(shape=(njoints, 3))

            for i in range(njoints):
                if mapping[i] != '*':
                    index = int(mapping[i])
                    joints_union[i] = joints[index]  #i是union中的下标，index是实际coco的下标
                    joints_union_vis[i] = joints_vis[index]
            item['joints_3d'] = joints_union
            item['joints_3d_vis'] = joints_union_vis


    def half_body_transform(self, joints, joints_vis):
        upper_joints = []
        lower_joints = []
        for joint_id in range(self.num_joints):
            if joints_vis[joint_id][0] > 0:
                if joint_id in self.upper_body_ids:
                    upper_joints.append(joints[joint_id])
                else:
                    lower_joints.append(joints[joint_id])

        if np.random.randn() < 0.5 and len(upper_joints) > 2:
            selected_joints = upper_joints
        else:
            selected_joints = lower_joints \
                if len(lower_joints) > 2 else upper_joints

        if len(selected_joints) < 2:
            return None, None

        selected_joints = np.array(selected_joints, dtype=np.float32)
        center = selected_joints.mean(axis=0)[:2]

        left_top = np.amin(selected_joints, axis=0)
        right_bottom = np.amax(selected_joints, axis=0)

        w = right_bottom[0] - left_top[0]
        h = right_bottom[1] - left_top[1]

        if w > self.aspect_ratio * h:
            h = w * 1.0 / self.aspect_ratio
        elif w < self.aspect_ratio * h:
            w = h * self.aspect_ratio

        scale = np.array(
            [
                w * 1.0 / self.pixel_std,
                h * 1.0 / self.pixel_std
            ],
            dtype=np.float32
        )

        scale = scale * 1.5

        return center, scale

    def _get_db(self):
        raise NotImplementedError

    def evaluate(self, cfg, preds, output_dir, *args, **kwargs):
        raise NotImplementedError

    def __len__(self,):
        return len(self.db)
    
    #为了画框架图的代码 加了个label来区别
    def __getitem__(self, idx, rot_angle=None,scale=None,flip=None, name=None):
    
        db_rec = copy.deepcopy(self.db[idx])

        image_file = db_rec['image']
        filename = db_rec['filename'] if 'filename' in db_rec else ''
        imgnum = db_rec['imgnum'] if 'imgnum' in db_rec else ''

        if self.data_format == 'zip':
            from utils import zipreader
            data_numpy = zipreader.imread(
                image_file, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        else:
            data_numpy = cv2.imread(
                image_file, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        
        if data_numpy is None:
            logger.error('=> fail to read {}'.format(image_file))
            raise ValueError('Fail to read {}'.format(image_file))

        if self.color_rgb:
            data_numpy = cv2.cvtColor(data_numpy, cv2.COLOR_BGR2RGB)

            
        joints = db_rec['joints_3d']
        joints_vis = db_rec['joints_3d_vis']

        #bbox
        bbox = np.zeros((4,2)).astype(np.int32)
        if 'bbox' in db_rec.keys():
            bbox = db_rec['bbox']

        c = db_rec['center']
        s = db_rec['scale']
        score = db_rec['score'] if 'score' in db_rec else 1 
        r = 0
        
        #读取labelmap
        if self.is_train:
            (path, labelmap_file) = os.path.split(image_file)
            # labelmap_file = labelmap_file[0:12]
            labelmap_file = labelmap_file.split(".", 1)[0]
            # if name is None:
            #     if self.label_map == 'lip':
            #         f = 'dataset/human-parsing-npy/lip-npy/'
            #     elif self.label_map == 'atr':
            #         f = 'dataset/human-parsing-npy/atr-npy/'
            #     elif self.label_map == 'pascal':
            #         f = 'dataset/human-parsing-npy/pascal-npy/'
            # else:
            #     if name=='mpii': 
            #         f = 'dataset/human-parsing-npy_mpii/lip-npy/'
            #     elif name=='aic': 
            #         f = 'dataset/human-parsing-npy_aic/lip-npy/'
            if self.labelmap_path == 'rsepm':
                f = "rsepm_labelmap/"
            elif self.labelmap_path=='clip_dcrf':
                f = "clip_dcrf_labelmap/"
            elif self.labelmap_path=='clip_dcrf_human_mask':
                f = "clip_dcrf_human_mask/"
            elif self.labelmap_path=='clip_dcrf_labelmap_fusion':
                f = "clip_dcrf_labelmap_fusion/"
            elif self.labelmap_path=='clip_dcrf_labelmap_plus':
                f = "clip_dcrf_labelmap_plus/"
            elif self.labelmap_path=='clip_dcrf_human_mask_wild':
                f = "clip_dcrf_human_mask_wild/"
            elif self.labelmap_path=='clip_dcrf_labelmap_plus_wild':
                f = "clip_dcrf_labelmap_plus_wild/"
            elif self.labelmap_path=='clip_dcrf_labelmap_without_mask':
                f = "clip_dcrf_labelmap_without_mask/"
            elif self.labelmap_path=='mpii_clip_dcrf_labelmap_plus':
                f = "mpii_clip_dcrf_labelmap_plus/"
            vis_f = f
            # labelmap_file_name = "../" + f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6)
            labelmap_file_name = f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6)

            labelmap_path = labelmap_file_name + ".npy.npz" #'.npy'
            if not os.path.exists(labelmap_path) and self.labelmap_path=='clip_dcrf_labelmap_plus_wild':
                f = 'clip_dcrf_labelmap_plus/'
                # labelmap_file_name = "../" + f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6)
                labelmap_file_name = f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6)
                labelmap_path = labelmap_file_name + ".npy.npz" #'.npy'
            if not os.path.exists(labelmap_path):
                # labelmap = np.zeros((data_numpy.shape[0], data_numpy.shape[1]))
                raise AssertionError("{} not found".format(labelmap_path))
            else:
                labelmap = sparse.load_npz(labelmap_path).todense()
   
        if self.is_train:
            # Exclude the unlabeled
            if 'unlabel' not in self.image_set:
                if (np.sum(joints_vis[:, 0]) > self.num_joints_half_body
                    and np.random.rand() < self.prob_half_body):
                    c_half_body, s_half_body = self.half_body_transform(
                        joints, joints_vis
                    )

                    if c_half_body is not None and s_half_body is not None:
                        c, s = c_half_body, s_half_body

            sf = self.scale_factor
            rf = self.rotation_factor

            if scale is not None:
                s = s * scale
            else:
                scale = np.clip(np.random.randn()*sf + 1, 1 - sf, 1 + sf)
                s = s * scale
                
            if rot_angle is not None:
                r = rot_angle  #按照固定的增强 用于easy的
            else:
                r = np.clip(np.random.randn()*rf, -rf*2, rf*2) \
                    if random.random() <= 0.6 else 0   #随机的增强   用于labeled的img
            if flip is not None:
                f = flip
            else:
                f = random.random() <= 0.5

            if self.flip and f:
                data_numpy = data_numpy[:, ::-1, :]
                #跟随翻转
                labelmap = labelmap[:, ::-1]
                
                joints, joints_vis = fliplr_joints(
                    joints, joints_vis, data_numpy.shape[1], self.flip_pairs)
                c[0] = data_numpy.shape[1] - c[0] - 1

                if type(bbox) == list:
                    for b in bbox:
                        b[:, 0] = data_numpy.shape[1] - b[:, 0] - 1  
                else:
                    bbox[:, 0] = data_numpy.shape[1] - bbox[:, 0] - 1
        else:
            scale = 1
        
       
        h, w, _ = data_numpy.shape
        
        trans = get_affine_transform(c, s, r, self.image_size)
        input = cv2.warpAffine(
            data_numpy,
            trans,
            (int(self.image_size[0]), int(self.image_size[1])),
            flags=cv2.INTER_LINEAR)
        vis_input = input.copy()
        if self.is_train:
            labelmap = cv2.warpAffine(
                labelmap,
                trans,
                (int(self.image_size[0]), int(self.image_size[1])),
                flags=cv2.INTER_NEAREST)

        #用于可视化查看 labelmap生成是否正确 对得上
        if 0:
            img_name = '/home/zhoukai/chenchuanshen/RG-Pose/data/coco/images/unlabeled2017/'+labelmap_file+'.jpg'
            if os.path.exists(img_name):
                logger.info("存在该文件！:{}".format(img_name))
                output_img = Image.fromarray(np.asarray(labelmap, dtype=np.uint8)) 
                output_img.putpalette(self.palette)
                cv2.imwrite('/home/zhoukai/chenchuanshen/RG-Pose/visualization/'+ vis_f + labelmap_file + '.png', np.asarray(output_img, dtype=np.uint8))
                output_img.save('/home/zhoukai/chenchuanshen/RG-Pose/visualization/'+ vis_f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6) + '.png')
                cv2.imwrite('/home/zhoukai/chenchuanshen/RG-Pose/visualization/'+ vis_f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6) + 'aaa.png', input)
            else:
                logger.info("不存在该文件:{}".format(img_name))
        
        if self.transform: 
            input = self.transform(input)
            if self.is_train:
                labelmap = torch.from_numpy(labelmap).type(torch.FloatTensor)
                
        for i in range(self.num_joints):
            if joints_vis[i, 0] > 0.0:
                joints[i, 0:2] = affine_transform(joints[i, 0:2], trans)  #把关键点也转化到现在的变换坐标上
        
        # bbox
        if type(bbox) == list:
            for b in bbox:
                for i in range(len(b)):
                    b[i] = affine_transform(b[i], trans)      
                b = b.astype(np.int32)
        else:
            for i in range(4):
                bbox[i] = affine_transform(bbox[i], trans)      
            bbox = bbox.astype(np.int32)  #bbox的坐标也转换过来


        target, target_weight = self.generate_target(joints, joints_vis)

        target = torch.from_numpy(target)
        target_weight = torch.from_numpy(target_weight)

        mask_target = self.generate_mask(bbox)
        mask_target = torch.from_numpy(mask_target)

        # Just to Fill the Field
        if 'raw_box' in db_rec:
            raw_box =db_rec['raw_box'].astype(float)
        else:
            raw_box = np.array([1,1,2,2]).astype(float)

        # s = s * scale
        meta = {
            'image': image_file,
            'filename': filename,
            'imgnum': imgnum,
            'joints': joints,
            'joints_vis': joints_vis,
            'center': c,
            'scale': s,
            'scale_ratio': scale,
            'rotation': r,
            'score': score,
            'raw_box': raw_box, 
            'mask_target':mask_target,
            'width': w,
            'height': h,
            'vis_input': vis_input,
            # 'labelmap': labelmap
        }

        if self.is_train:
            return input, labelmap, target, target_weight, meta
        else:
            return input, target, target_weight, meta


    def generate_mask(self, bbox):
        # feat_stride = self.image_size / self.heatmap_size
        # bbox = bbox.copy()
        # bbox[:,0] = (bbox[:,0] / feat_stride[0])
        # bbox[:,1] = (bbox[:,1] / feat_stride[1])


        # x1,y1=np.min(bbox,0)
        # x2,y2=np.max(bbox,0)
        # bbox = np.array([[x1, y1],[x1, y2],[x2, y2],[x2, y1]]).astype(np.int32)

        target = np.zeros((
                    self.image_size[1],
                    self.image_size[0]),
                    dtype=np.float32)

        if type(bbox) == list:
            fore_mask = cv2.fillPoly(target.copy(), bbox, 1)
        else:
            fore_mask = cv2.fillPoly(target.copy(), [bbox], 1)
        back_mask = 1 - fore_mask

        target = np.stack([fore_mask,back_mask],0)

        # target = np.zeros((2,
        #             self.image_size[1],
        #             self.image_size[0]),
        #             dtype=np.float32)
        # # print(bbox.dtype)
        # # foreground
        # target[0,bbox[0,1]:bbox[1,1], bbox[0,0]:bbox[1,0]] = 1
        # # background
        # target[1] = 1
        # target[1,bbox[0,1]:bbox[1,1], bbox[0,0]:bbox[1,0]] = 0

        return target


    def select_data(self, db):
        db_selected = []
        for rec in db:
            num_vis = 0
            joints_x = 0.0
            joints_y = 0.0
            for joint, joint_vis in zip(
                    rec['joints_3d'], rec['joints_3d_vis']):
                if joint_vis[0] <= 0:
                    continue
                num_vis += 1

                joints_x += joint[0]
                joints_y += joint[1]
            if num_vis == 0:
                continue

            joints_x, joints_y = joints_x / num_vis, joints_y / num_vis

            area = rec['scale'][0] * rec['scale'][1] * (self.pixel_std**2)
            joints_center = np.array([joints_x, joints_y])
            bbox_center = np.array(rec['center'])
            diff_norm2 = np.linalg.norm((joints_center-bbox_center), 2)
            ks = np.exp(-1.0*(diff_norm2**2) / ((0.2)**2*2.0*area))

            metric = (0.2 / 16) * num_vis + 0.45 - 0.2 / 16
            if ks > metric:
                db_selected.append(rec)
        
        logger.info('=> num db: {}'.format(len(db)))
        logger.info('=> num selected db: {}'.format(len(db_selected)))
        return db_selected

    def generate_target(self, joints, joints_vis):
        '''
        :param joints:  [num_joints, 3]
        :param joints_vis: [num_joints, 3]
        :return: target, target_weight(1: visible, 0: invisible)
        '''
        target_weight = np.ones((self.num_joints, 1), dtype=np.float32)
        target_weight[:, 0] = joints_vis[:, 0]

        assert self.target_type == 'gaussian', \
            'Only support gaussian map now!'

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
                x0 = y0 = size // 2 #除，并且是向下取整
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

class JointsDataset_labelmap(Dataset):
    def __init__(self, cfg, root, image_set, is_train, transform=None):
        self.num_joints = 0
        self.pixel_std = 200
        self.flip_pairs = []
        self.parent_ids = []

        self.is_train = is_train
        self.root = root
        self.image_set = image_set

        self.output_path = cfg.OUTPUT_DIR
        self.data_format = cfg.DATASET.DATA_FORMAT

        self.scale_factor = cfg.DATASET.SCALE_FACTOR
        self.rotation_factor = cfg.DATASET.ROT_FACTOR
        self.flip = cfg.DATASET.FLIP

        self.image_size = cfg.MODEL.IMAGE_SIZE
        self.target_type = cfg.MODEL.EXTRA.TARGET_TYPE
        self.heatmap_size = cfg.MODEL.EXTRA.HEATMAP_SIZE
        self.sigma = cfg.MODEL.EXTRA.SIGMA

        self.color_rgb = cfg.DATASET.COLOR_RGB
        self.num_joints_half_body = cfg.DATASET.NUM_JOINTS_HALF_BODY
        self.prob_half_body = cfg.DATASET.PROB_HALF_BODY

        self.transform = transform
        self.db = []

        self.image_width = cfg.MODEL.IMAGE_SIZE[0]
        self.image_height = cfg.MODEL.IMAGE_SIZE[1]
        self.aspect_ratio = self.image_width * 1.0 / self.image_height
        self.labelmap_path = cfg.TRAIN.LABEL_MAP
        self.num_joints = 24
        self.union_joints = {
            0: 'root',   #0
            1: 'rhip', #1
            2: 'rkne', #1
            3: 'rank', #1
            4: 'lhip', #1
            5: 'lkne', #1
            6: 'lank', #1
            7: 'belly',  #7
            8: 'thorax', #8
            9: 'neck', #9
            10: 'upper neck', #10
            11: 'nose', #1
            12: 'head',  #12
            13: 'head top', #13
            14: 'lsho', #1
            15: 'lelb', #1
            16: 'lwri', #1
            17: 'rsho', #1
            18: 'relb', #1
            19: 'rwri', #1
            20: 'reye', #1
            21: 'leye', #1
            22: 'rear', #1
            23: 'lear', #!
        }

        self.upper_body_ids = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
        self.lower_body_ids = (0, 1, 2, 3, 4, 5, 6)

        self.actual_joints = {}
        self.u2a_mapping = {}
        self.GENERATE_LABELMAP = cfg.DATASET.GENERATE_LABELMAP

    def get_mapping(self):
        union_keys = list(self.union_joints.keys())
        union_values = list(self.union_joints.values())

        mapping = {k: '*' for k in union_keys}
        for k, v in self.actual_joints.items():
            idx = union_values.index(v)  #找到nose在union_values中的下标
            key = union_keys[idx] #根据下标找到key值
            mapping[key] = k  #在mapping中的key对应真实的key 也就是这里的下标对应真实的下标是多少 比如mapping[11]是nose ，在coco中nose是0 那么mapping11就是0
        return mapping

    def do_mapping(self):
        mapping = self.u2a_mapping
        for item in self.db:
            joints = item['joints_3d']
            joints_vis = item['joints_3d_vis']

            njoints = len(mapping)
            joints_union = np.zeros(shape=(njoints, 3))
            joints_union_vis = np.zeros(shape=(njoints, 3))

            for i in range(njoints):
                if mapping[i] != '*':
                    index = int(mapping[i])
                    joints_union[i] = joints[index]  #i是union中的下标，index是实际coco的下标
                    joints_union_vis[i] = joints_vis[index]
            item['joints_3d'] = joints_union
            item['joints_3d_vis'] = joints_union_vis


    def half_body_transform(self, joints, joints_vis):
        upper_joints = []
        lower_joints = []
        for joint_id in range(self.num_joints):
            if joints_vis[joint_id][0] > 0:
                if joint_id in self.upper_body_ids:
                    upper_joints.append(joints[joint_id])
                else:
                    lower_joints.append(joints[joint_id])

        if np.random.randn() < 0.5 and len(upper_joints) > 2:
            selected_joints = upper_joints
        else:
            selected_joints = lower_joints \
                if len(lower_joints) > 2 else upper_joints

        if len(selected_joints) < 2:
            return None, None

        selected_joints = np.array(selected_joints, dtype=np.float32)
        center = selected_joints.mean(axis=0)[:2]

        left_top = np.amin(selected_joints, axis=0)
        right_bottom = np.amax(selected_joints, axis=0)

        w = right_bottom[0] - left_top[0]
        h = right_bottom[1] - left_top[1]

        if w > self.aspect_ratio * h:
            h = w * 1.0 / self.aspect_ratio
        elif w < self.aspect_ratio * h:
            w = h * self.aspect_ratio

        scale = np.array(
            [
                w * 1.0 / self.pixel_std,
                h * 1.0 / self.pixel_std
            ],
            dtype=np.float32
        )

        scale = scale * 1.5

        return center, scale

    def _get_db(self):
        raise NotImplementedError

    def evaluate(self, cfg, preds, output_dir, *args, **kwargs):
        raise NotImplementedError

    def __len__(self,):
        return len(self.db)

    #为了画框架图的代码 加了个label来区别
    def __getitem__(self, idx, rot_angle=None,scale=None,flip=None):
    
        db_rec = copy.deepcopy(self.db[idx])

        image_file = db_rec['image']
        filename = db_rec['filename'] if 'filename' in db_rec else ''
        imgnum = db_rec['imgnum'] if 'imgnum' in db_rec else ''

        if self.data_format == 'zip':
            from utils import zipreader
            data_numpy = zipreader.imread(
                image_file, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        else:
            data_numpy = cv2.imread(
                image_file, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if data_numpy is None:
            logger.error('=> fail to read {}'.format(image_file))
            raise ValueError('Fail to read {}'.format(image_file))

        if self.color_rgb:
            data_numpy = cv2.cvtColor(data_numpy, cv2.COLOR_BGR2RGB)
        
        
        joints = db_rec['joints_3d']
        joints_vis = db_rec['joints_3d_vis']

        #bbox
        bbox = np.zeros((4,2)).astype(np.int32)
        if 'bbox' in db_rec.keys():
            bbox = db_rec['bbox']

        c = db_rec['center']
        s = db_rec['scale']
        score = db_rec['score'] if 'score' in db_rec else 1 
        r = 0
        (path, filename) = os.path.split(image_file)
        # filename = filename[0:12]
        filename = filename[0:-4]
        filename = filename + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6) + '.npy'
        #读取labelmap
    
        (path, labelmap_file) = os.path.split(image_file)
        # labelmap_file = labelmap_file[0:12]
        labelmap_file = labelmap_file.split(".", 1)[0]
        # if name is None:
        #     if self.label_map == 'lip':
        #         f = 'dataset/human-parsing-npy/lip-npy/'
        #     elif self.label_map == 'atr':
        #         f = 'dataset/human-parsing-npy/atr-npy/'
        #     elif self.label_map == 'pascal':
        #         f = 'dataset/human-parsing-npy/pascal-npy/'
        # else:
        #     if name=='mpii': 
        #         f = 'dataset/human-parsing-npy_mpii/lip-npy/'
        #     elif name=='aic': 
        #         f = 'dataset/human-parsing-npy_aic/lip-npy/'
        if self.labelmap_path == 'rsepm':
            f = "rsepm_labelmap/"
        elif self.labelmap_path=='clip_dcrf':
            f = "clip_dcrf_labelmap/"
        elif self.labelmap_path=='clip_dcrf_human_mask':
            f = "clip_dcrf_human_mask/"
        elif self.labelmap_path=='clip_dcrf_human_mask_wild':
            f = "clip_dcrf_human_mask_wild/"
        elif self.labelmap_path=='clip_dcrf_labelmap_fusion':
            f = "clip_dcrf_labelmap_fusion/"
        elif self.labelmap_path=='clip_dcrf_labelmap_plus':
            f = "clip_dcrf_labelmap_plus/"
        elif self.labelmap_path=='clip_dcrf_labelmap_plus_wild':
            f = "clip_dcrf_labelmap_plus_wild/"
        elif self.labelmap_path=='clip_dcrf_labelmap_without_mask':
            f = "clip_dcrf_labelmap_without_mask/"
        elif self.labelmap_path=='mpii_clip_dcrf_labelmap_mask':
            f = "/mnt/ssd/zhoukai/mpii_clip_dcrf_labelmap_mask/"
        if self.GENERATE_LABELMAP == 'labelmap_plus_human_mask': #用到mask来加成效果才会启动
            labelmap_file_name = f + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6)
            labelmap_path = labelmap_file_name + ".npy.npz" #'.npy'
            # labelmap = np.load(labelmap_path)
            if not os.path.exists(labelmap_path):
                # labelmap = np.zeros((data_numpy.shape[0], data_numpy.shape[1]))
                print(labelmap_path)
                raise AssertionError("labelmap not found")
            else:
                labelmap = sparse.load_npz(labelmap_path).todense()
            # f2 = "rsepm_labelmap/"
            # labelmap_file_name2 = f2 + labelmap_file + str(round(c[0], 2)).zfill(6)+str(round(c[1], 2)).zfill(6)
            # labelmap_path2 = labelmap_file_name2 + ".npy.npz" #'.npy'
            # labelmap = np.load(labelmap_path)
            # labelmap2 = sparse.load_npz(labelmap_path2).todense()
            labelmap2 = np.zeros_like(labelmap.shape)
        else:
            labelmap = torch.randn(10)
            labelmap2 = torch.randn(10)
            
            
        if self.is_train:
            # Exclude the unlabeled
            if 'unlabel' not in self.image_set:
                if (np.sum(joints_vis[:, 0]) > self.num_joints_half_body
                    and np.random.rand() < self.prob_half_body):
                    c_half_body, s_half_body = self.half_body_transform(
                        joints, joints_vis
                    )

                    if c_half_body is not None and s_half_body is not None:
                        c, s = c_half_body, s_half_body

            sf = self.scale_factor
            rf = self.rotation_factor

            if scale is not None:
                s = s * scale
            else:
                scale = np.clip(np.random.randn()*sf + 1, 1 - sf, 1 + sf)
                s = s * scale
                
            if rot_angle is not None:
                r = rot_angle  #按照固定的增强 用于easy的
            else:
                r = np.clip(np.random.randn()*rf, -rf*2, rf*2) \
                    if random.random() <= 0.6 else 0   #随机的增强   用于labeled的img
            if flip is not None:
                f = flip
            else:
                f = random.random() <= 0.5

            if self.flip and f:
                data_numpy = data_numpy[:, ::-1, :]
                joints, joints_vis = fliplr_joints(
                    joints, joints_vis, data_numpy.shape[1], self.flip_pairs)
                c[0] = data_numpy.shape[1] - c[0] - 1

                if type(bbox) == list:
                    for b in bbox:
                        b[:, 0] = data_numpy.shape[1] - b[:, 0] - 1  
                else:
                    bbox[:, 0] = data_numpy.shape[1] - bbox[:, 0] - 1
        else:
            scale = 1
        h, w, _ = data_numpy.shape
        trans_seg = get_affine_transform(c, s, r, [256, 256])
        #无数据增强，单纯从图片裁框然后做了仿射变换，然后变成网络所需的size
        
        input_seg= cv2.warpAffine(
            data_numpy,
            trans_seg,
            (int(256), int(256)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0))
        if self.transform:
            input_seg = self.transform(input_seg)

        # mask_target = self.generate_mask(bbox)
        # mask_target = torch.from_numpy(mask_target)

        # Just to Fill the Field
        if 'raw_box' in db_rec:
            raw_box =db_rec['raw_box'].astype(float)
        else:
            raw_box = np.array([1,1,2,2]).astype(float)
        meta = {
            'image': image_file,
            'filename': filename,
            'imgnum': imgnum,
            'joints': joints,
            'joints_vis': joints_vis,
            'center': c,
            'scale': s,
            'scale_ratio': scale,
            'rotation': r,
            'score': score,
            'raw_box': raw_box, 
            # 'mask_target':mask_target,
            'width': w,
            'height': h,
            'label_map_name': filename,
        }
        
        return input_seg, labelmap, labelmap2, meta
        


    def generate_mask(self, bbox):
        # feat_stride = self.image_size / self.heatmap_size
        # bbox = bbox.copy()
        # bbox[:,0] = (bbox[:,0] / feat_stride[0])
        # bbox[:,1] = (bbox[:,1] / feat_stride[1])


        # x1,y1=np.min(bbox,0)
        # x2,y2=np.max(bbox,0)
        # bbox = np.array([[x1, y1],[x1, y2],[x2, y2],[x2, y1]]).astype(np.int32)

        target = np.zeros((
                    self.image_size[1],
                    self.image_size[0]),
                    dtype=np.float32)

        if type(bbox) == list:
            fore_mask = cv2.fillPoly(target.copy(), bbox, 1)
        else:
            # fore_mask = cv2.fillPoly(target.copy(), [bbox], 1)
            fore_mask = cv2.fillPoly(target.copy(), np.array([bbox],dtype=np.int32), 1)
        back_mask = 1 - fore_mask

        target = np.stack([fore_mask,back_mask],0)

        # target = np.zeros((2,
        #             self.image_size[1],
        #             self.image_size[0]),
        #             dtype=np.float32)
        # # print(bbox.dtype)
        # # foreground
        # target[0,bbox[0,1]:bbox[1,1], bbox[0,0]:bbox[1,0]] = 1
        # # background
        # target[1] = 1
        # target[1,bbox[0,1]:bbox[1,1], bbox[0,0]:bbox[1,0]] = 0

        return target


    def select_data(self, db):
        db_selected = []
        for rec in db:
            num_vis = 0
            joints_x = 0.0
            joints_y = 0.0
            for joint, joint_vis in zip(
                    rec['joints_3d'], rec['joints_3d_vis']):
                if joint_vis[0] <= 0:
                    continue
                num_vis += 1

                joints_x += joint[0]
                joints_y += joint[1]
            if num_vis == 0:
                continue

            joints_x, joints_y = joints_x / num_vis, joints_y / num_vis

            area = rec['scale'][0] * rec['scale'][1] * (self.pixel_std**2)
            joints_center = np.array([joints_x, joints_y])
            bbox_center = np.array(rec['center'])
            diff_norm2 = np.linalg.norm((joints_center-bbox_center), 2)
            ks = np.exp(-1.0*(diff_norm2**2) / ((0.2)**2*2.0*area))

            metric = (0.2 / 16) * num_vis + 0.45 - 0.2 / 16
            if ks > metric:
                db_selected.append(rec)
        
        logger.info('=> num db: {}'.format(len(db)))
        logger.info('=> num selected db: {}'.format(len(db_selected)))
        return db_selected

    def generate_target(self, joints, joints_vis):
        '''
        :param joints:  [num_joints, 3]
        :param joints_vis: [num_joints, 3]
        :return: target, target_weight(1: visible, 0: invisible)
        '''
        target_weight = np.ones((self.num_joints, 1), dtype=np.float32)
        target_weight[:, 0] = joints_vis[:, 0]

        assert self.target_type == 'gaussian', \
            'Only support gaussian map now!'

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
                x0 = y0 = size // 2 #除，并且是向下取整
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
