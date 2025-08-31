# ------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# Modified by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from curses.ascii import BS
import random
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
import cv2
import copy
from utils.utils import dequeue_and_enqueue
from core.inference import get_max_preds, get_max_preds_tensor, only_get_max_preds_tensor, generate_target
from einops import rearrange, repeat
import torch.distributed as dist

from torch.cuda.amp import autocast

class MyFeatUp(nn.Module):
    def __init__(self, input_resize=112):
        super(MyFeatUp, self).__init__()
        self.input_resize = input_resize
        # self.model = torch.hub.load("/mnt/cephfs/home/zhoukai/.cache/torch/hub/mhamilton723_FeatUp_main/", 'dinov2', use_norm=True, source='local')
        self.model = torch.hub.load("mhamilton723/FeatUp", 'dinov2', use_norm=True)
        self.model.eval()
    
    def forward(self, x):
        with torch.no_grad():
            with autocast():
                x = F.interpolate(x, size=(self.input_resize, self.input_resize), mode='bilinear', align_corners=True)
                return self.model(x) # 112->128

class MyFeatUpBilinear(nn.Module):
    def __init__(self, input_resize=112):
        super(MyFeatUpBilinear, self).__init__()
        self.input_resize = input_resize
        # self.model = torch.hub.load("/mnt/cephfs/home/zhoukai/.cache/torch/hub/mhamilton723_FeatUp_main/", 'dinov2', use_norm=True, source='local')
        self.model = torch.hub.load("mhamilton723/FeatUp", 'dinov2', use_norm=True)
        self.model.eval()
    
    def forward(self, x):
        with torch.no_grad():
            with autocast():
                x = F.interpolate(x, size=(self.input_resize, self.input_resize), mode='bilinear', align_corners=True)
                x_out = self.model.model(x)
                return F.interpolate(x_out, size=(128, 128), mode='bilinear', align_corners=True)# 8->128

class MyFeatUpCLIP(nn.Module):
    def __init__(self, input_resize=128):
        super(MyFeatUpCLIP, self).__init__()
        self.input_resize = input_resize
        # self.model = torch.hub.load("/mnt/cephfs/home/zhoukai/.cache/torch/hub/mhamilton723_FeatUp_main/", 'clip', use_norm=True, source='local')
        self.model = torch.hub.load("mhamilton723/FeatUp", 'clip', use_norm=True)
        self.model.eval()
    
    def forward(self, x):
        with torch.no_grad():
            with autocast():
                x = F.interpolate(x, size=(self.input_resize, self.input_resize), mode='bilinear', align_corners=True)
                return self.model(x)

class MyFeatUpViT(nn.Module):
    def __init__(self, input_resize=128):
        super(MyFeatUpViT, self).__init__()
        self.input_resize = input_resize
        # self.model = torch.hub.load("/mnt/cephfs/home/zhoukai/.cache/torch/hub/mhamilton723_FeatUp_main/", 'clip', use_norm=True, source='local')
        self.model = torch.hub.load("mhamilton723/FeatUp", 'vit', use_norm=True)
        self.model.eval()
    
    def forward(self, x):
        with torch.no_grad():
            with autocast():
                x = F.interpolate(x, size=(self.input_resize, self.input_resize), mode='bilinear', align_corners=True)
                return self.model(x)

def hed_loss(pred, label):
    """Calculate the binary CrossEntropy loss with weights.
    Args:
        pred (torch.Tensor): The prediction with shape (N, 1).
        label (torch.Tensor): The learning label of the prediction.

    Returns:
        torch.Tensor: The calculated loss
    """

    total_loss = 0
    label = label.unsqueeze(1) # B,H,W -> B,1,H,W
    batch = pred.shape[0]
    for b_i in range(batch):
        p = pred[b_i, :, :, :].unsqueeze(1) # 1,1,H,W
        t = label[b_i, :, :, :].unsqueeze(1) # 1,1,H,W
        mask = (t > 0.5).float()
        b, c, h, w = mask.shape
        num_pos = torch.sum(mask, dim=[1, 2, 3]).float()  # Shape: [b,].
        num_neg = c * h * w - num_pos  # Shape: [b,].
        class_weight = torch.zeros_like(mask)
        class_weight[t > 0.5] = num_neg / (num_pos + num_neg)
        class_weight[t <= 0.5] = num_pos / (num_pos + num_neg)
        # weighted element-wise losses
        loss = F.binary_cross_entropy(torch.sigmoid(p), t.float(), weight=class_weight, reduction='mean')
        total_loss += loss
    
    return total_loss / batch

def class_loss(inputs, y):
    loss_func = torch.nn.CrossEntropyLoss(reduction='mean')
    class_loss = loss_func(inputs, y.type(torch.LongTensor).cuda())
    return class_loss

def get_gaussian(unsup_ht_trans, unsup_target_weight, num_joints, target_type, sigma, heatmap_size):
    unsup_ht_trans_keypoints, res = get_max_preds_tensor(unsup_ht_trans)
    b, n = res.shape
    res = res.reshape(b, n, 1)
    res = res * unsup_target_weight
    unsup_ht_trans_gaussian, target_weight = generate_target(num_joints, target_type, sigma, heatmap_size, unsup_ht_trans_keypoints, unsup_target_weight,len(unsup_target_weight))
    unsup_ht_trans_gaussian = torch.from_numpy(unsup_ht_trans_gaussian).cuda()
    return res, unsup_ht_trans_gaussian

class JointsMSELoss(nn.Module):
    def __init__(self, use_target_weight, cfg):
        super(JointsMSELoss, self).__init__()
        self.criterion = nn.MSELoss(size_average=True)
        self.use_target_weight = use_target_weight
        self.cfg = cfg
        

    def forward(self, output, target, target_weight=None , meta=None):
        batch_size = output.size(0)
        num_joints = output.size(1)
        height = output.size(2)
        width = output.size(3)

        heatmaps_pred = output.reshape((batch_size, num_joints, -1)).split(1, 1)
        heatmaps_gt = target.reshape((batch_size, num_joints, -1)).split(1, 1)
        loss = 0
        if target_weight is not None:
            target_weight = target_weight.cuda()
        for idx in range(num_joints):
            heatmap_pred = heatmaps_pred[idx].squeeze()
            heatmap_gt = heatmaps_gt[idx].squeeze()
            if target_weight is not None:
                # print(f"heatmap_pred.shape:{heatmap_pred.shape}")
                # print(f"target_weight.shape:{target_weight[:, idx].shape}")
                cha = len(heatmap_pred.shape) - len(target_weight[:, idx].shape)
                # print(f"cha是:{cha}")
                if cha == 0:
                    loss += 0.5 * self.criterion(
                        heatmap_pred.mul(target_weight[:, idx]),
                        heatmap_gt.mul(target_weight[:, idx])
                    )
                elif cha == 1:
                    loss += 0.5 * self.criterion(
                        heatmap_pred.mul(target_weight[:, idx].unsqueeze(-1)),
                        heatmap_gt.mul(target_weight[:, idx].unsqueeze(-1))
                    )
                    
            else:
                loss += 0.5 * self.criterion(heatmap_pred, heatmap_gt)
        return loss / num_joints

@torch.no_grad()
def gather_together(tau_p1, tau_p2, p1, p2, RANK_NUM=4):
    dist.barrier()
    dist.all_reduce(tau_p1, op=dist.reduce_op.AVG)
    dist.all_reduce(tau_p2, op=dist.reduce_op.AVG)
    dist.all_reduce(p1, op=dist.reduce_op.AVG)
    dist.all_reduce(p2, op=dist.reduce_op.AVG)
    return tau_p1, tau_p2, p1, p2

def feature_loss_with_threshold(f, f_prime, threshold=0.85):
    """
    计算公式中描述的特征损失 L_feat，并加入阈值限制条件：
    如果相似度大于 threshold，则该位置的损失不被计算。

    参数:
        f: 原始特征张量，形状为 (B, C, H, W)
        f_prime: 对比特征张量，形状为 (B, C, H, W)
        threshold: 相似度阈值，大于此值时不计算损失 (默认值 0.85)

    返回:
        损失值 (标量)
    """
    # 确保两个张量的形状一致
    assert f.shape == f_prime.shape, "f and f_prime must have the same shape"
    
    
    # 获取形状信息
    B, C, H, W = f.shape  # Batch, Channels, Height, Width
    
    # 展平空间维度 (H, W) 到 (HW)，从 (B, C, H, W) -> (B, C, HW)
    f = f.view(B, C, -1)  # (B, C, HW)
    f_prime = f_prime.view(B, C, -1)  # (B, C, HW)
    
    # 计算余弦相似度，每个位置计算一次
    cos_sim = F.cosine_similarity(f, f_prime, dim=1)  # (B, HW)
    
    # 根据阈值设置权重，大于 threshold 的位置权重为 0，否则为 1
    weight = (cos_sim <= threshold).float()  # (B, HW)，符合条件的位置为 1，不符合为 0
    
    # 将余弦相似度乘以权重
    weighted_cos_sim = cos_sim * weight  # 只保留符合条件的相似度值
    
    # 计算有效位置（非零权重位置）的数量，防止除零
    valid_count = weight.sum(dim=1)  # (B,)
    valid_count[valid_count == 0] = 1  # 避免分母为 0
    
    # 计算平均余弦相似度
    mean_cos_sim = (weighted_cos_sim.sum(dim=1) / valid_count)  # (B,)
    
    # 根据公式计算 L_feat
    loss = 1 - mean_cos_sim.mean()  # 标量
    
    return loss

class PoseCoLoss_new(nn.Module):
    def __init__(self, use_target_weight, cfg, tau=None, p=None):
        super(PoseCoLoss_new, self).__init__()
        self.mse_criterion = JointsMSELoss(use_target_weight, cfg)
        self.use_target_weight = use_target_weight
        
        self.unsup_weight = cfg.TRAIN.UNSUP_WEIGHT
        self.cfg = cfg
        self.LAMBDA = cfg.TRAIN.LAMBDA
        if tau==None and p==None:
            self.tau_p1 = torch.zeros((1)).cuda()
            self.tau_p2 = torch.zeros((1)).cuda()
            self.p1 = torch.zeros((cfg.MODEL.NUM_JOINTS,1)).cuda()
            self.p2 = torch.zeros((cfg.MODEL.NUM_JOINTS,1)).cuda()
        else:
            self.tau_p1 = torch.from_numpy(tau[0]).cuda()
            self.tau_p2 = torch.from_numpy(tau[1]).cuda()
            self.p1 = torch.from_numpy(p[0]).cuda()
            self.p2 = torch.from_numpy(p[1]).cuda()
        
        if self.cfg.TRAIN.DINO > 0:
            if self.cfg.TRAIN.DINO == 512:
                self.dino_net = MyFeatUpCLIP(input_resize=int(cfg.MODEL.IMAGE_SIZE[0]*0.5))
            else:
                if self.cfg.TRAIN.BILI_AFTER:
                    self.dino_net = MyFeatUpBilinear(input_resize=int(cfg.MODEL.IMAGE_SIZE[0]*0.4375))
                else:
                    self.dino_net = MyFeatUp(input_resize=int(cfg.MODEL.IMAGE_SIZE[0]*0.4375))
            #   
            self.dino_net.eval()
            
    def forward(self, output, target, target_weight, dino_feat=None, joints_vis=None):
        if type(target)==list:
            sup_target, unsup_target = target
            sup_target_weight, unsup_target_weight = target_weight
        else:
            sup_target = target
            sup_target_weight = target_weight

        batch_size, joint_num, ht_height, ht_width = sup_target.shape
        # sup_ht1, sup_ht2, unsup_ht_trans1, unsup_ht_trans2, cons_ht1, cons_ht2, unsup_labelmap_tran, stu_score1, stu_score2 = output
        sup_ht1, sup_ht2, unsup_ht_trans1, unsup_ht_trans2, response1, response2, gaussian_ht1_valid, gaussian_ht2_valid, \
        cons_ht1, cons_ht2, unsup_labelmap_tran, cons_ht1_shuffle, cons_ht2_shuffle, \
        stu_score1, stu_score2, stu_score1_shuffle, stu_score2_shuffle,\
        unsup_x_trans, unsup_x_trans_2, align_unsup_stu_feat1, align_unsup_stu_feat2,\
        align_unsup_stu_feat1_shuffle, align_unsup_stu_feat2_shuffle= output.values()

        if align_unsup_stu_feat1 is not None and align_unsup_stu_feat2 is not None:
            # dino_resize_input = F.interpolate(unsup_x, size=(224, 224), mode='bilinear', align_corners=True)
            dino_heatmap1 = self.dino_net(unsup_x_trans)
            dino_heatmap2 = self.dino_net(unsup_x_trans_2)
            # down_dino_heatmap1 = F.interpolate(dino_heatmap1, size=(self.cfg.MODEL.EXTRA.HEATMAP_SIZE[0], self.cfg.MODEL.EXTRA.HEATMAP_SIZE[1]), mode='bilinear', align_corners=True)
            # down_dino_heatmap2 = F.interpolate(dino_heatmap2, size=(self.cfg.MODEL.EXTRA.HEATMAP_SIZE[0], self.cfg.MODEL.EXTRA.HEATMAP_SIZE[1]), mode='bilinear', align_corners=True)
            # sim_loss = self.cfg.TRAIN.DINO_WEIGHT * (feature_loss_with_threshold(align_unsup_stu_feat1, down_dino_heatmap1) + feature_loss_with_threshold(align_unsup_stu_feat2, down_dino_heatmap2))
            align_unsup_stu_feat1 = F.interpolate(align_unsup_stu_feat1, scale_factor=2, mode='bilinear',align_corners=True)
            align_unsup_stu_feat2 = F.interpolate(align_unsup_stu_feat2, scale_factor=2, mode='bilinear',align_corners=True)
            sim_loss = self.cfg.TRAIN.DINO_WEIGHT * (feature_loss_with_threshold(align_unsup_stu_feat1, dino_heatmap1,threshold=self.cfg.TRAIN.ALPHA) + feature_loss_with_threshold(align_unsup_stu_feat2, dino_heatmap2,threshold=self.cfg.TRAIN.ALPHA))
            # print(sim_loss)
            if self.cfg.SHUFFLE and align_unsup_stu_feat1_shuffle is not None and align_unsup_stu_feat2_shuffle is not None:
                align_unsup_stu_feat1_shuffle = F.interpolate(align_unsup_stu_feat1_shuffle, scale_factor=2, mode='bilinear',align_corners=True)
                align_unsup_stu_feat2_shuffle = F.interpolate(align_unsup_stu_feat2_shuffle, scale_factor=2, mode='bilinear',align_corners=True)
                sim_loss += self.cfg.TRAIN.DINO_WEIGHT * (feature_loss_with_threshold(align_unsup_stu_feat1_shuffle, dino_heatmap1, threshold=self.cfg.TRAIN.ALPHA) + feature_loss_with_threshold(align_unsup_stu_feat2_shuffle, dino_heatmap2, threshold=self.cfg.TRAIN.ALPHA))
        else:
            sim_loss = 0.0
        if self.cfg.TRAIN.FREE_MATCH:
            self.tau_p1 = self.LAMBDA * self.tau_p1 + (1.0 - self.LAMBDA) * torch.mean(response1)
            self.tau_p2 = self.LAMBDA * self.tau_p2 + (1.0 - self.LAMBDA) * torch.mean(response2)
            self.p1 = self.LAMBDA * self.p1 + (1.0 - self.LAMBDA) * torch.mean(response1, 0)    
            self.p2 = self.LAMBDA * self.p2 + (1.0 - self.LAMBDA) * torch.mean(response2, 0)    
            #################这个时候同步各个GPU的tau和p 从而保证下面的正式阈值都是相同的
            if self.cfg.TRAIN.RANK_NUM>0: #说明用的是分布式
                self.tau_p1, self.tau_p2, self.p1, self.p2 = gather_together(self.tau_p1, self.tau_p2, self.p1, self.p2)
            if self.cfg.TRAIN.thresh_type=='global_local':
                tau_p_c1 = self.p1 / torch.max(self.p1) * self.tau_p1  
                tau_p_c2 = self.p2 / torch.max(self.p2) * self.tau_p2
            elif self.cfg.TRAIN.thresh_type=='local':
                # 纯 local
                tau_p_c1 = self.p1
                tau_p_c2 = self.p2
            elif self.cfg.TRAIN.thresh_type=='global':
            #纯 global
                tau_p_c1 = self.tau_p1
                tau_p_c2 = self.tau_p2
            pos_mask1 = response1 > tau_p_c1   #重新算是否大于新的阈值
            pos_mask2 = response2 > tau_p_c2   #重新算是否大于新的阈值
            unsup_target_weight1 = pos_mask1 # bs NUM_JOINTS 1
            unsup_target_weight2 = pos_mask2 # bs NUM_JOINTS 1
            
            unsup_target_weight1 = torch.unsqueeze(unsup_target_weight1, dim=3) #加一个维度，为了下面两行的运算
            unsup_target_weight2 = torch.unsqueeze(unsup_target_weight2, dim=3)
            if self.cfg.TRAIN.LOW_THROW: #低于阈值的丢弃， 高于阈值的用原始的heatmap
                # print('低于阈值的丢弃掉！')
                tea_heatmap1 = unsup_ht_trans1
                tea_heatmap2 = unsup_ht_trans2
            else:
                tea_heatmap1 = unsup_target_weight1 * gaussian_ht1_valid + torch.logical_not(unsup_target_weight1) * unsup_ht_trans1
                tea_heatmap2 = unsup_target_weight2 * gaussian_ht2_valid + torch.logical_not(unsup_target_weight2) * unsup_ht_trans2
            
            #做fail尝试 全部使用高斯heatmap，没有其他的选择
            if 0:
                tea_heatmap1 = gaussian_ht1_valid
                tea_heatmap2 = gaussian_ht2_valid
        else:
            tea_heatmap1 = unsup_ht_trans1
            tea_heatmap2 = unsup_ht_trans2
            

        if self.cfg.TRAIN.G2LCPS:
            unsup_target_weight = torch.ones_like(sup_target_weight)
            unsup_target_weight1 = unsup_target_weight.clone()
            unsup_target_weight2 = unsup_target_weight.clone()
            unsup_target_weight1_mask = unsup_ht_trans2.max(dim=-1)[0].max(dim=-1)[0] < 0.3
            unsup_target_weight2_mask = unsup_ht_trans1.max(dim=-1)[0].max(dim=-1)[0] < 0.3
            # print(f"unsup_target_weight1_mask.shape:{unsup_target_weight1_mask.shape}" )
            unsup_target_weight1[unsup_target_weight1_mask.unsqueeze(-1)] = 0
            unsup_target_weight2[unsup_target_weight2_mask.unsqueeze(-1)] = 0
        else:
            unsup_target_weight1 = None
            unsup_target_weight2 = None

        loss_cons = self.mse_criterion(cons_ht1, tea_heatmap2.detach(), target_weight=unsup_target_weight1)
        loss_cons += self.mse_criterion(cons_ht2, tea_heatmap1.detach(), target_weight=unsup_target_weight2)
                
        
        if cons_ht1_shuffle is not None:
            loss_cons += self.mse_criterion(cons_ht1_shuffle, tea_heatmap2.detach())
            loss_cons += self.mse_criterion(cons_ht2_shuffle, tea_heatmap1.detach())

        # loss_pose = 0.5*self.mse_criterion(sup_ht1, sup_target, sup_target_weight)
        # loss_pose += 0.5*self.mse_criterion(sup_ht2, sup_target, sup_target_weight)
        loss_pose = 0.5*self.mse_criterion(sup_ht1, sup_target, target_weight=joints_vis)
        loss_pose += 0.5*self.mse_criterion(sup_ht2, sup_target, target_weight=joints_vis)

                
        if self.cfg.TRAIN.MT:
            unsup_labelmap_tran = torch.squeeze(unsup_labelmap_tran, dim=1)
            # loss_seg_unsup = self.unsup_weight * class_loss(stu_score1, unsup_labelmap_tran.detach())
            # loss_seg_unsup += self.unsup_weight * class_loss(stu_score2, unsup_labelmap_tran.detach())
            loss_seg_unsup = self.unsup_weight * hed_loss(stu_score1, unsup_labelmap_tran.detach())
            loss_seg_unsup += self.unsup_weight * hed_loss(stu_score2, unsup_labelmap_tran.detach())
            if stu_score1_shuffle is not None:
                loss_seg_unsup = self.unsup_weight * hed_loss(stu_score1_shuffle, unsup_labelmap_tran.detach())
                loss_seg_unsup += self.unsup_weight * hed_loss(stu_score2_shuffle, unsup_labelmap_tran.detach())
        else:
            loss_seg_unsup = 0.0
        
        loss = loss_pose + loss_cons + loss_seg_unsup + sim_loss
        if self.cfg.TRAIN.SUP_ONLY:
            loss = loss_pose
        loss_dic = {
            'loss_pose': loss_pose,
            'loss_cons': loss_cons,
            'loss_seg_unsup': loss_seg_unsup,
            'sim_loss': sim_loss
        }
        # print(loss_dic)
        return loss, loss_dic , loss_pose, loss_cons, loss_seg_unsup, sim_loss










