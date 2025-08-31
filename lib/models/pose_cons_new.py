# ------------------------------------------------------------------------------
# Written by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging

import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision
from collections import OrderedDict
import numpy as np
import cv2
import random
from utils.transforms import affine_transform
from .pose_hrnet import PoseHighResolutionNet
from core.inference import get_max_preds_tensor, generate_target
BN_MOMENTUM = 0.1
logger = logging.getLogger(__name__)


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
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

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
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

    def __init__(self, block, layers, cfg, **kwargs):
        self.inplanes = 64
        extra = cfg.MODEL.EXTRA
        self.deconv_with_bias = extra.DECONV_WITH_BIAS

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

        # self.final_layer = nn.Conv2d(
        #     in_channels=extra.NUM_DECONV_FILTERS[-1],
        #     out_channels=cfg.MODEL.NUM_JOINTS,
        #     kernel_size=extra.FINAL_CONV_KERNEL,
        #     stride=1,
        #     padding=1 if extra.FINAL_CONV_KERNEL == 3 else 0
        # )
        self.final_layer_rep = nn.Sequential(
                nn.Conv2d(in_channels=extra.NUM_DECONV_FILTERS[-1], out_channels=cfg.TRAIN.REP_CHANNELS,kernel_size=3,stride=1,padding=1,bias=True),
                # nn.Conv2d(in_channels=extra.NUM_DECONV_FILTERS[-1], out_channels=extra.NUM_DECONV_FILTERS[-1],
                #           kernel_size=3,stride=1,padding=1,bias=True, groups=extra.NUM_DECONV_FILTERS[-1]),
                # nn.BatchNorm2d(extra.NUM_DECONV_FILTERS[-1]),  #这个时候仍然是256
                # nn.ReLU(inplace=True),
                # nn.Conv2d(in_channels=extra.NUM_DECONV_FILTERS[-1], out_channels=cfg.TRAIN.REP_CHANNELS,kernel_size=1,stride=1,padding=0,bias=True),
                nn.BatchNorm2d(cfg.TRAIN.REP_CHANNELS),  #已经变成了128
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
                nn.Conv2d(cfg.TRAIN.REP_CHANNELS, cfg.TRAIN.REP_CHANNELS, kernel_size=3, stride=1, padding=1, bias=True),
                
                # nn.Conv2d(cfg.TRAIN.REP_CHANNELS, cfg.TRAIN.REP_CHANNELS, kernel_size=3, stride=1, padding=1, bias=True,groups=cfg.TRAIN.REP_CHANNELS),
                # nn.BatchNorm2d(cfg.TRAIN.REP_CHANNELS),
                # nn.ReLU(inplace=True),
                # nn.Conv2d(cfg.TRAIN.REP_CHANNELS, cfg.TRAIN.REP_CHANNELS, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(cfg.TRAIN.REP_CHANNELS),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
                nn.Conv2d(cfg.TRAIN.REP_CHANNELS, cfg.TRAIN.REP_CHANNELS, kernel_size=1, stride=1, padding=0, bias=True),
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
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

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

        return nn.Sequential(*layers)
    def keypoints_rep(self, rep, heatmap):
            # rep [batch_size * 256 * 64 *48]  heatmap [batchsize * num_keypoint * 64 * 48]
        rep = rep.reshape(rep.shape[0], rep.shape[1], -1)  # [batch_size * 256 * 3072]
        heatmap = heatmap.reshape(heatmap.shape[0], heatmap.shape[1], -1)   #[batch_size * num_keypoints * 3072]
        result = torch.einsum('b i k, b j k ->b i j', heatmap , rep)    # [batch_size * num_keypoints * 256]
        return result
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        fea = self.deconv_layers(x)
        rep = self.final_layer_rep(fea)
        # ht = self.final_layer(fea)    
        return rep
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
            # for m in self.final_layer.modules():
            #     if isinstance(m, nn.Conv2d):
            #         # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            #         logger.info('=> init {}.weight as normal(0, 0.001)'.format(name))
            #         logger.info('=> init {}.bias as 0'.format(name))
            #         nn.init.normal_(m.weight, std=0.001)
            #         nn.init.constant_(m.bias, 0)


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

class PoseCons(nn.Module):

    def __init__(self, resnet_k, resnet_q, cfg, resnet_tch=None, resnet_seg=None, **kwargs):
        super(PoseCons, self).__init__()
        self.resnet_k = resnet_k
        self.resnet_q = resnet_q
        for param_q, param_k in zip(self.resnet_q.parameters(), self.resnet_k.parameters()):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False  # not update by gradient
        self.scale_factor = cfg.DATASET.SCALE_FACTOR
        self.rotation_factor = cfg.DATASET.ROT_FACTOR
        self.flip = cfg.DATASET.FLIP
        self.image_size = cfg.MODEL.IMAGE_SIZE

        self.cfg = cfg
        self.m = 0.99
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        Momentum update of the key encoder
        """
        for param_q, param_k in zip(self.resnet_q.parameters(), self.resnet_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        
    def get_batch_affine_transform(self, batch_size):

        sf = self.scale_factor
        rf = self.rotation_factor
        batch_trans  = []
        for b in range(batch_size):
            r = 0
            s = 1
            c = self.image_size/2
            s = s * np.clip(np.random.randn()*sf + 1, 1 - sf, 1 + sf)
            r = np.clip(np.random.randn()*rf, -rf*2, rf*2) \
                    if random.random() <= 0.8 else 0

            trans = cv2.getRotationMatrix2D((0,0), r, s)
            batch_trans.append(trans)

        batch_trans = np.stack(batch_trans, 0)
        batch_trans = torch.from_numpy(batch_trans).cuda()

        return batch_trans

    def forward(self, x, target_weight, meta=None):

        if type(x) != list:
            return self.resnet_q(x)[1]

        sup_x = x[0]  #因为x是一个list 保持和原代码一致的写法，没有特意改掉
        sup_weight = target_weight[0]
        batch_size = sup_x.shape[0]

        # Teacher
        with torch.no_grad():
            self._momentum_update_key_encoder()  #先更新tea的参数
            tea_fea = self.resnet_k(sup_x)  # easy数据增强得到tea_fea
        
        # Transform  再做一个数据增强 得到hard
        # Apply Affine Transformation again for hard augmentation
        theta = self.get_batch_affine_transform(sup_x.shape[0])
        grid = F.affine_grid(theta, sup_x.size()).float()
        sup_x = F.grid_sample(sup_x, grid)
        grid_fea = F.affine_grid(theta, tea_fea.size()).float()
        fea_trans = F.grid_sample(tea_fea, grid_fea)
        # Student
        stu_fea = self.resnet_q(sup_x)
        joints = meta[0]['joints'].cpu().numpy()
        # print(sup_weight.shape)
        for j in range(batch_size):
            for i in range(24):
                if sup_weight[j, i, 0] > 0.0:
                    # print('之前:{},{}'.format(joints[j,i,0], joints[j,i,1]))
                    joints[j, i, 0:2] = affine_transform(joints[j, i, 0:2], theta[j].cpu().numpy())  #把关键点也转化到现在的变换坐标上
                    # print('之后:{},{}'.format(joints[j,i,0], joints[j,i,1]))

        gt_trans, sup_weight= generate_target(24, 'gaussian', self.cfg.MODEL.EXTRA.SIGMA, self.cfg.MODEL.EXTRA.HEATMAP_SIZE, joints/4, sup_weight, batch_size)
        
        gt_trans = torch.from_numpy(gt_trans).cuda()

        return [fea_trans, stu_fea, gt_trans, sup_weight]
        


def get_pose_net(cfg, is_train, **kwargs):

    if cfg.MODEL.BACKBONE == 'resnet':
        num_layers = cfg.MODEL.EXTRA.NUM_LAYERS
        style = cfg.MODEL.STYLE
        block_class, layers = resnet_spec[num_layers]

        if style == 'caffe':
            block_class = Bottleneck_CAFFE
        resnet_q = PoseResNet(block_class, layers, cfg, **kwargs)
        resnet_k = PoseResNet(block_class, layers, cfg, **kwargs)
    elif cfg.MODEL.BACKBONE == 'hrnet':
        resnet = PoseHighResolutionNet(cfg, **kwargs)

    if is_train and cfg.MODEL.INIT_WEIGHTS:
        resnet_q.init_weights(cfg.MODEL.PRETRAINED)
        resnet_k.init_weights(cfg.MODEL.PRETRAINED)

    # model = PoseCons(resnet_q, resnet_k, cfg)
    model = PoseCons(resnet_k,resnet_q, cfg)

    return model
