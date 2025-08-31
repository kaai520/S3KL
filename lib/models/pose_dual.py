# ------------------------------------------------------------------------------
# Written by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging
import contextlib
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision
from torch.autograd import Function
from collections import OrderedDict
import numpy as np
import random
import matplotlib
import cv2
from utils.transforms import get_affine_transform, cvt_MToTheta
from core.inference import get_max_preds_tensor
from core.loss import JointsMSELoss

from .pose_hrnet import PoseHighResolutionNet
from .pose_vit import ViTPose
import torchvision.transforms as transforms
from torchvision.transforms import Resize
from pathlib import Path
from einops import rearrange
from core.loss import get_gaussian
from .edge_head import EdgeHead, EdgeHeadv2
BN_MOMENTUM = 0.1
logger = logging.getLogger(__name__)


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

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


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64):
        super(BasicBlock, self).__init__()
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1):
        super(Bottleneck, self).__init__()

        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = nn.Conv2d(inplanes, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride,
                               padding=1, bias=False, groups = groups, dilation = dilation)
        self.bn2 = nn.BatchNorm2d(width, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(width, planes * self.expansion, kernel_size=1,
                               bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion,
                                  momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck_CAFFE(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_CAFFE, self).__init__()
        # add stride to conv1x1
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                               bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion,
                                  momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class PoseResNet(nn.Module):

    def __init__(self, block, layers, cfg, groups=1, width_per_group=64, **kwargs):
        self.inplanes = 64
        extra = cfg.MODEL.EXTRA
        self.deconv_with_bias = extra.DECONV_WITH_BIAS
        self.cfg = cfg
        self.groups = groups
        self.base_width = width_per_group

        super(PoseResNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # used for deconv layers
        self.deconv_layers = self._make_deconv_layer(
            extra.NUM_DECONV_LAYERS,
            extra.NUM_DECONV_FILTERS,
            extra.NUM_DECONV_KERNELS,
        )
        self.deconv_layers_seg = self._make_deconv_layer(
            extra.NUM_DECONV_LAYERS,
            extra.NUM_DECONV_FILTERS,
            extra.NUM_DECONV_KERNELS,
        )
        # self.deconv_layers_seg = nn.Sequential(
        #     # 1x1卷积将通道从512降到256
        #     nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0, bias=False),
        #     # 上采样8倍
        #     nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        # )
        # self.deconv_layers_seg = self._make_deconv_dropout_layer(
        #     extra.NUM_DECONV_LAYERS,
        #     extra.NUM_DECONV_FILTERS,
        #     extra.NUM_DECONV_KERNELS,
        # )

        self.final_layer_1 = nn.Conv2d(
            in_channels=extra.NUM_DECONV_FILTERS[-1],
            out_channels=cfg.MODEL.NUM_JOINTS,
            kernel_size=extra.FINAL_CONV_KERNEL,
            stride=1,
            padding=1 if extra.FINAL_CONV_KERNEL == 3 else 0
        )
        
    
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups = self.groups,
                           base_width = self.base_width))

        return nn.Sequential(*layers)

    def _get_deconv_cfg(self, deconv_kernel, index):
        if deconv_kernel == 4: 
            padding = 1
            output_padding = 0
        elif deconv_kernel == 3:
            padding = 1
            output_padding = 1
        elif deconv_kernel == 2:
            padding = 0
            output_padding = 0

        return deconv_kernel, padding, output_padding

    def _make_deconv_layer(self, num_layers, num_filters, num_kernels):
        assert num_layers == len(num_filters), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'
        assert num_layers == len(num_kernels), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'

        layers = []
        for i in range(num_layers):
            kernel, padding, output_padding = \
                self._get_deconv_cfg(num_kernels[i], i)

            planes = num_filters[i]
            layers.append(
                nn.ConvTranspose2d(
                    in_channels=self.inplanes,
                    out_channels=planes,
                    kernel_size=kernel,
                    stride=2,
                    padding=padding,
                    output_padding=output_padding,
                    bias=self.deconv_with_bias))
            layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
            layers.append(nn.ReLU(inplace=True))
            self.inplanes = planes
        self.inplanes = self.cfg.MODEL.FEA_CHANNEL
        return nn.Sequential(*layers)
    
    def _make_deconv_dropout_layer(self, num_layers, num_filters, num_kernels):
        assert num_layers == len(num_filters), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'
        assert num_layers == len(num_kernels), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'

        layers = []
        for i in range(num_layers):
            kernel, padding, output_padding = \
                self._get_deconv_cfg(num_kernels[i], i)

            planes = num_filters[i]
            layers.append(
                nn.ConvTranspose2d(
                    in_channels=self.inplanes,
                    out_channels=planes,
                    kernel_size=kernel,
                    stride=2,
                    padding=padding,
                    output_padding=output_padding,
                    bias=self.deconv_with_bias))
            layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
            layers.append(nn.GELU())
            layers.append(nn.Dropout2d(0.1))
            self.inplanes = planes
        self.inplanes = self.cfg.MODEL.FEA_CHANNEL
        return nn.Sequential(*layers)
    

    def block_shuffle(self, image, block_size):
        """
        Divide an image into blocks and shuffle their positions.

        Args:
            image (torch.Tensor): Input tensor of shape [B, C, H, W].
            block_size (int): Size of the blocks.

        Returns:
            shuffled_image (torch.Tensor): Shuffled image.
            shuffle_indices (torch.Tensor): Indices to restore the original order.
        """
        B, C, H, W = image.shape
        assert H % block_size == 0 and W % block_size == 0, "Image dimensions must be divisible by block_size"
        
        # Step 1: Divide the image into blocks
        h_blocks = H // block_size
        w_blocks = W // block_size
        blocks = rearrange(image, 'b c (h_blocks bh) (w_blocks bw) -> b (h_blocks w_blocks) c bh bw',
                        h_blocks=h_blocks, w_blocks=w_blocks, bh=block_size, bw=block_size)
        
        # Step 2: Shuffle the blocks
        num_blocks = h_blocks * w_blocks
        shuffle_indices = torch.randperm(num_blocks)  # Random shuffle
        shuffled_blocks = blocks[:, shuffle_indices, :, :, :]
        
        # Step 3: Restore the blocks back to image
        shuffled_image = rearrange(shuffled_blocks, 'b (h_blocks w_blocks) c bh bw -> b c (h_blocks bh) (w_blocks bw)',
                                h_blocks=h_blocks, w_blocks=w_blocks, bh=block_size, bw=block_size)
        
        return shuffled_image, shuffle_indices

    def block_restore(self, feature_map, block_size, shuffle_indices, original_h, original_w):
        """
        Restore the original order of blocks on a downsampled feature map.

        Args:
            feature_map (torch.Tensor): Downsampled feature map of shape [B, C, H', W'].
            block_size (int): Original block size before downsampling.
            shuffle_indices (torch.Tensor): Indices to restore the original order.
            original_h (int): Height of the original image.
            original_w (int): Width of the original image.

        Returns:
            restored_feature_map (torch.Tensor): Feature map with blocks restored to their original order.
        """
        B, C, H, W = feature_map.shape

        # Calculate the corresponding block size on the feature map
        downscale_factor = original_h // H  # Assuming square downscaling
        feature_block_size = block_size // downscale_factor
        
        # Ensure divisibility
        assert H % feature_block_size == 0 and W % feature_block_size == 0, \
            "Feature map dimensions must be divisible by block size on feature map"

        h_blocks = H // feature_block_size
        w_blocks = W // feature_block_size
        
        # Divide the feature map into blocks
        blocks = rearrange(feature_map, 'b c (h_blocks bh) (w_blocks bw) -> b (h_blocks w_blocks) c bh bw',
                        h_blocks=h_blocks, w_blocks=w_blocks, bh=feature_block_size, bw=feature_block_size)
        
        # Reverse the shuffle
        reverse_indices = torch.argsort(shuffle_indices)  # Find the reverse mapping
        restored_blocks = blocks[:, reverse_indices, :, :, :]
        
        # Restore the feature map
        restored_feature_map = rearrange(restored_blocks, 'b (h_blocks w_blocks) c bh bw -> b c (h_blocks bh) (w_blocks bw)',
                                        h_blocks=h_blocks, w_blocks=w_blocks, bh=feature_block_size, bw=feature_block_size)
        
        return restored_feature_map

    def forward(self, x, shuffle=False):
        if shuffle:
            x, shuffle_indices = self.block_shuffle(x, block_size=self.cfg.SHUFFLE_SIZE)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x1 = self.layer1(x)   # 64 64 48
        x2 = self.layer2(x1)  # 128 32 24
        x3 = self.layer3(x2)  # 256 16 12
        x4 = self.layer4(x3)  # 512 8 6
        if shuffle and self.cfg.TRAIN.RESTORE_BEFORE: #先restore再进入decoder
            x4 = self.block_restore(x4, block_size=self.cfg.SHUFFLE_SIZE,shuffle_indices=shuffle_indices, 
                                    original_h=self.cfg.MODEL.IMAGE_SIZE[0], original_w=self.cfg.MODEL.IMAGE_SIZE[1])

        img_feat = self.deconv_layers(x4) # 256 64 48
        if shuffle and not self.cfg.TRAIN.RESTORE_BEFORE: #先decoder再restore
            img_feat = self.block_restore(img_feat, block_size=self.cfg.SHUFFLE_SIZE,shuffle_indices=shuffle_indices, 
                                    original_h=self.cfg.MODEL.IMAGE_SIZE[0], original_w=self.cfg.MODEL.IMAGE_SIZE[1])
        ht = self.final_layer_1(img_feat) # 25 64 48
        seg_feat = self.deconv_layers_seg(x4)
        
        #自上而下
        return seg_feat, ht  #返回最后一层之前的

    def init_weights(self, pretrained=''):
        if os.path.isfile(pretrained):
            logger.info('=> init deconv weights from normal distribution')
            for name, m in self.deconv_layers.named_modules():
                if isinstance(m, nn.ConvTranspose2d):
                    logger.info('=> init {}.weight as normal(0, 0.001)'.format(name))
                    logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.normal_(m.weight, std=0.001)
                    if self.deconv_with_bias:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    logger.info('=> init {}.weight as 1'.format(name))
                    logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

            logger.info('=> init final conv weights from normal distribution')
            for m in self.final_layer_1.modules():
                if isinstance(m, nn.Conv2d):
                    # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    logger.info('=> init {}.weight as normal(0, 0.001)'.format(name))
                    logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.normal_(m.weight, std=0.001)
                    nn.init.constant_(m.bias, 0)

            logger.info('=> loading pretrained model {}'.format(pretrained))
            checkpoint = torch.load(pretrained, map_location = 'cpu')
            if isinstance(checkpoint, OrderedDict):
                state_dict = checkpoint
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict_old = checkpoint['state_dict']
                state_dict = OrderedDict()
                # delete 'module.' because it is saved from DataParallel module
                for key in state_dict_old.keys():
                    if key.startswith('module.'):
                        state_dict[key[7:]] = state_dict_old[key]
                    else:
                        state_dict[key] = state_dict_old[key]
            else:
                raise RuntimeError(
                    'No state_dict found in checkpoint file {}'.format(pretrained))
                    
            # delete 'module.' 
            if list(state_dict.keys())[0].startswith('module.'):
                state_dict = {k[7:]:v for k,v in state_dict.items()}

            # if list(state_dict.keys())[0][:6] == 'resnet2':
            #     state_dict = {k[8:]:v for k,v in state_dict.items()}

            if list(state_dict.keys())[0][:6] == 'resnet':
                state_dict = {k[7:]:v for k,v in state_dict.items()}

            self.load_state_dict(state_dict, strict=False)
        else:
            logger.error('=> imagenet pretrained model dose not exist')
            logger.error('=> please download it first')
            raise ValueError('imagenet pretrained model does not exist')


resnet_spec = {18: (BasicBlock, [2, 2, 2, 2]),
               34: (BasicBlock, [3, 4, 6, 3]),
               50: (Bottleneck, [3, 4, 6, 3]),
               101: (Bottleneck, [3, 4, 23, 3]),
               152: (Bottleneck, [3, 8, 36, 3])}


class PoseCotrain(nn.Module):

    def __init__(self, resnet, resnet2, cfg, resnet_tch = None, resnet_seg = None, **kwargs):
        super(PoseCotrain, self).__init__()
        self.resnet = resnet
        self.resnet2 = resnet2
        self.scale_factor = cfg.DATASET.SCALE_FACTOR
        self.rotation_factor = cfg.DATASET.ROT_FACTOR
        self.image_size = cfg.MODEL.IMAGE_SIZE
        self.cfg = cfg

        self.scale_set = [0.7,0.9,1.1,1.3]

        class_num = 1
        if self.cfg.TRAIN.MT:
            classify_input_dim =  cfg.MODEL.CLASSIFY_INPUT_DIM
            self.classify1 = nn.Conv2d(
                classify_input_dim, class_num, kernel_size=1, stride=1, padding=0,
            )
            self.classify2 = nn.Conv2d(
                classify_input_dim, class_num, kernel_size=1, stride=1, padding=0,
            )
            if self.cfg.MODEL.EDGEHEAD_TYPE == 'v1':
                print(f"self.cfg.MODEL.EDGEHEAD_TYPE是{self.cfg.MODEL.EDGEHEAD_TYPE}")
                self.edgehead1 = EdgeHead()
                self.edgehead2 = EdgeHead()
            elif self.cfg.MODEL.EDGEHEAD_TYPE == 'v2':
                print(f"self.cfg.MODEL.EDGEHEAD_TYPE是{self.cfg.MODEL.EDGEHEAD_TYPE}")
                self.edgehead1 = EdgeHeadv2()
                self.edgehead2 = EdgeHeadv2()
        
        
        if self.cfg.TRAIN.DINO > 0:
            #32 32 -> 64 64 维度也变大了，所以是除以2
            
            self.dino_mlp1 = nn.Conv2d(
                cfg.MODEL.CLASSIFY_INPUT_DIM, self.cfg.TRAIN.DINO, kernel_size=1, stride=1, padding=0, bias=False
            )
            self.dino_mlp2 = nn.Conv2d(
                cfg.MODEL.CLASSIFY_INPUT_DIM, self.cfg.TRAIN.DINO, kernel_size=1, stride=1, padding=0, bias=False
            )
    def get_batch_affine_transform(self, batch_size):
        sf = self.scale_factor
        rf = self.rotation_factor

        batch_trans  = []
        for b in range(batch_size):
            r,s = 1,1
            s = s * np.clip(np.random.randn()*sf + 1, 1 - sf, 1 + sf)
            r = np.clip(np.random.randn()*rf, -rf*2, rf*2) \
                    if random.random() <= 0.8 else 0
            trans = cv2.getRotationMatrix2D((0,0), r, s)

            batch_trans.append(trans)
        batch_trans = np.stack(batch_trans, 0)
        batch_trans = torch.from_numpy(batch_trans).cuda()
        return batch_trans

    def forward(self, x, mask_weight=None):

        if type(x)==list:
            
            sup_x, unsup_x, unsup_labelmap = x
            batch_size = x[0].shape[0]
            # unsup_labelmap = torch.zeros((batch_size, 256, 192), device=sup_x.device)
            sup_feat1, sup_ht1 = self.resnet(sup_x)
            sup_feat2, sup_ht2 = self.resnet2(sup_x)
                # Teacher
                # Easy Augmentation
            
            with torch.no_grad():
                tea_feat1, unsup_ht1 = self.resnet(unsup_x)
                tea_feat2, unsup_ht2 = self.resnet2(unsup_x)

            unsup_x_trans = unsup_x.clone()
            unsup_x_trans_2 = unsup_x.clone()
            
            with torch.no_grad():
                # Joint Cutout
                # Masking joints
                if self.cfg.MASK_JOINT_NUM>0:
                    preds_1, _ = get_max_preds_tensor(unsup_ht1.detach())
                    preds_2, _ = get_max_preds_tensor(unsup_ht2.detach())
                    
                    unsup_x_trans = mask_joint(unsup_x_trans, preds_2*4, self.cfg.MASK_JOINT_NUM)
                    unsup_x_trans_2 = mask_joint(unsup_x_trans_2, preds_1*4, self.cfg.MASK_JOINT_NUM)

            # Transform
            # Apply Affine Transformation again for hard augmentation
            if self.cfg.UNSUP_TRANSFORM:
                with torch.no_grad():
                    theta = self.get_batch_affine_transform(batch_size)
                    grid = F.affine_grid(theta, sup_x.size()).float()
                    unsup_x_trans = F.grid_sample(unsup_x_trans, grid)
                    unsup_x_trans_2 = F.grid_sample(unsup_x_trans_2, grid)  #图片增强

                    # #将labelmap 与 stu的对齐  无监督部分 提高分辨率
                    # #将labelmap 与 stu的对齐  无监督部分 提高分辨率
                    if self.cfg.TRAIN.MT:
                        unsup_labelmap = torch.unsqueeze(unsup_labelmap, dim=1)
                        labelmap_grid = F.affine_grid(theta, unsup_labelmap.size()).float()
                        unsup_labelmap_tran = F.grid_sample(unsup_labelmap.detach(), labelmap_grid, mode='nearest')
                    else:
                        unsup_labelmap_tran = None
                    # 下采样
                    # unsup_labelmap_tran_for_mask = F.interpolate(unsup_labelmap_tran, scale_factor=0.25, mode='nearest')
                    
                    
                    ht_grid = F.affine_grid(theta, unsup_ht1.size()).float()
                    unsup_ht_trans1 = F.grid_sample(unsup_ht1.detach(), ht_grid)
                    unsup_ht_trans2 = F.grid_sample(unsup_ht2.detach(), ht_grid)  #teacher heatmap也做对应的变化
            else:
                unsup_ht_trans1 = unsup_ht1.detach().clone()
                unsup_ht_trans2 = unsup_ht2.detach().clone()
            
           
            # stu_fea1, cons_ht1 = self.resnet(unsup_x_trans, shuffle=False)
            # stu_fea2, cons_ht2 = self.resnet2(unsup_x_trans_2, shuffle=False)
            if self.cfg.NEED_FP and self.cfg.MODEL.BACKBONE == 'vit':
                stu_fea1, cons_ht1 = self.resnet(unsup_x_trans, shuffle=False, need_fp=True)
                stu_fea2, cons_ht2 = self.resnet2(unsup_x_trans_2, shuffle=False)
            else:
                stu_fea1, cons_ht1 = self.resnet(unsup_x_trans, shuffle=False)
                stu_fea2, cons_ht2 = self.resnet2(unsup_x_trans_2, shuffle=False)
            
            if self.cfg.SHUFFLE:
                stu_fea1_shuffle, cons_ht1_shuffle = self.resnet(unsup_x_trans, shuffle=True if self.cfg.SHUFFLE else False)
                stu_fea2_shuffle, cons_ht2_shuffle = self.resnet2(unsup_x_trans_2, shuffle=True if self.cfg.SHUFFLE else False)
            else:
                cons_ht1_shuffle, cons_ht2_shuffle = None, None
            
            if self.cfg.TRAIN.FREE_MATCH:
                ht_weight = torch.ones((unsup_ht_trans1.shape[0], unsup_ht_trans1.shape[1], 1), device=unsup_ht_trans1.device)
                response1, gaussian_ht1_valid = get_gaussian(unsup_ht_trans1, ht_weight, self.cfg.MODEL.NUM_JOINTS, target_type='gaussian', sigma=2, heatmap_size=self.cfg.MODEL.EXTRA.HEATMAP_SIZE)
                response2, gaussian_ht2_valid = get_gaussian(unsup_ht_trans2, ht_weight, self.cfg.MODEL.NUM_JOINTS, target_type='gaussian', sigma=2, heatmap_size=self.cfg.MODEL.EXTRA.HEATMAP_SIZE)
              
            else:
                response1, response2 = None, None
                gaussian_ht1_valid = None
                gaussian_ht2_valid = None
            if self.cfg.TRAIN.MT: #如果没有MT的话 就不需要classify
                if self.cfg.MODEL.EDGEHEAD_TYPE == 'v1' or self.cfg.MODEL.EDGEHEAD_TYPE == 'v2':
                    stu_fea1 = self.edgehead1(stu_fea1)
                    stu_fea2 = self.edgehead2(stu_fea2)
                
                stu_fea1_big = F.interpolate(stu_fea1, scale_factor=4, mode='bilinear')  # bs 256 64 48
                stu_fea2_big = F.interpolate(stu_fea2, scale_factor=4, mode='bilinear')
                stu_score1 = self.classify1(stu_fea1_big) # 20 64 48
                stu_score2 = self.classify2(stu_fea2_big) # 20 64 48
                if self.cfg.SHUFFLE:
                    stu_fea1_big_shuffle = F.interpolate(stu_fea1_shuffle, scale_factor=4, mode='bilinear')  # bs 256 64 48
                    stu_fea2_big_shuffle = F.interpolate(stu_fea2_shuffle, scale_factor=4, mode='bilinear')
                   
                    stu_score1_shuffle = self.classify1(stu_fea1_big_shuffle) # 20 64 48
                    stu_score2_shuffle = self.classify2(stu_fea2_big_shuffle) # 20 64 48
                
            else:
                stu_score1 = None
                stu_score2 = None
                stu_score1_shuffle = None
                stu_score2_shuffle = None

            align_unsup_stu_feat1_shuffle1, align_unsup_stu_feat2_shuffle2 = None, None
            if self.cfg.TRAIN.DINO > 0:
                # print('正常执行dino')
                align_unsup_stu_feat1 = self.dino_mlp1(stu_fea1)
                align_unsup_stu_feat2 = self.dino_mlp2(stu_fea2)
                if self.cfg.SHUFFLE:
                    align_unsup_stu_feat1_shuffle1 = self.dino_mlp1(stu_fea1_shuffle)
                    align_unsup_stu_feat2_shuffle2 = self.dino_mlp2(stu_fea2_shuffle)
                    
            else:
                align_unsup_stu_feat1, align_unsup_stu_feat2 = None, None
                
            return {'sup_ht1':sup_ht1, 'sup_ht2':sup_ht2, 'unsup_ht_trans1':unsup_ht_trans1, 'unsup_ht_trans2':unsup_ht_trans2,
                    'response1':response1, 'response2': response2,'gaussian_ht1_valid': gaussian_ht1_valid, 'gaussian_ht2_valid': gaussian_ht2_valid, #加阈值用的
                    'cons_ht1':cons_ht1, 'cons_ht2':cons_ht2, 'unsup_labelmap_tran':unsup_labelmap_tran, 
                    'cons_ht1_shuffle':cons_ht1_shuffle, 'cons_ht2_shuffle':cons_ht2_shuffle,
                    'stu_score1':stu_score1, 'stu_score2':stu_score2,'stu_score1_shuffle':stu_score1_shuffle, 'stu_score2_shuffle':stu_score2_shuffle,
                    "unsup_x_trans":unsup_x_trans, "unsup_x_trans_2":unsup_x_trans_2,
                    "align_unsup_stu_feat1":align_unsup_stu_feat1, "align_unsup_stu_feat2":align_unsup_stu_feat2,
                    "align_unsup_stu_feat1_shuffle1":align_unsup_stu_feat1_shuffle1, "align_unsup_stu_feat2_shuffle2":align_unsup_stu_feat2_shuffle2}
            
        # Inference     
        else:
            batch_size, _, height, width = x.shape
             
            fea1, ht1 = self.resnet(x)
            fea2, ht2 = self.resnet2(x)
            # fea1_big = F.interpolate(fea1, scale_factor=4, mode='bilinear')  # bs 256 64 48n
            return ht1, ht2 #, score1 #需要画图才有这个返回
    

def get_pose_net(cfg, is_train, **kwargs):
    
    if cfg.MODEL.BACKBONE == 'resnet':
        num_layers = cfg.MODEL.EXTRA.NUM_LAYERS
        style = cfg.MODEL.STYLE
        block_class, layers = resnet_spec[num_layers]
        if style == 'caffe':
            block_class = Bottleneck_CAFFE

        resnet = PoseResNet(block_class, layers, cfg, **kwargs)
        resnet2 = PoseResNet(block_class, layers, cfg, **kwargs)

    elif cfg.MODEL.BACKBONE == 'hrnet':
        resnet = PoseHighResolutionNet(cfg, **kwargs)
        resnet2 = PoseHighResolutionNet(cfg, **kwargs)
    elif cfg.MODEL.BACKBONE == 'vit':
        resnet = ViTPose(cfg, **kwargs)
        resnet2 = ViTPose(cfg, **kwargs)

    if is_train and cfg.MODEL.INIT_WEIGHTS:
        resnet.init_weights(cfg.MODEL.PRETRAINED)  #如果是单个网络的预训练，比如resnet来自imagenet之类的，就直接这样载入，所以就不会resnet2开头的

    if is_train and cfg.MODEL.INIT_WEIGHTS:

        logger.info('Model 2 => loading pretrained model {}'.format(cfg.MODEL.PRETRAINED))
        resnet2.init_weights(cfg.MODEL.PRETRAINED)
    model = PoseCotrain(resnet, resnet2, cfg)

    # 以下代码vit会有bug
    if is_train and cfg.MODEL.INIT_WEIGHTS:
        state_dict = torch.load(cfg.MODEL.PRETRAINED, map_location = 'cpu')
        if 'resnet2.conv1.weight' in state_dict:  #如果是双网络的，说明和本任务有关，可能训练训一半暂停了，那么就不调用model的init，而是直接载入
            print('pretrained')
            model.load_state_dict(state_dict, strict=False)


    return model