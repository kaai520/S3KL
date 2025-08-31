# ------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# Modified by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from distutils.dep_util import newer
import torchvision.transforms as transforms
import logging
import time
import copy
import os
import math
import numpy as np
import torch
from einops import rearrange
from core.config import get_model_name
from core.evaluate import accuracy
from core.inference import get_final_preds, get_final_preds_clipseg
from core.color_list_make import cubehelix
from utils.transforms import flip_back, transform_logits
from utils.vis import save_debug_images
from core.loss import JointsMSELoss
# from PIL import Image
import cv2
import torch.nn.functional as F
# from tqdm import tqdm
# from joblib import Parallel, delayed
# from PIL import Image
# import sparse
import sys
from core.inference import get_max_preds
import matplotlib.pyplot as plt
sys.path.append(".")
logger = logging.getLogger(__name__)
def train(config, train_loader, model, criterion, optimizer, epoch,
          output_dir):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_sup = AverageMeter()
    losses_unsup = AverageMeter()
    loss_seg_unsup = AverageMeter()
    sim_loss = AverageMeter()
    acc = AverageMeter()
   
        # switch to train mode
    model.train()

    end = time.time()
    for i, (input, unsup_input, unsup_labelmap, target, target_weight, joints, dino_feat, joints_vis) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)
        
        # compute output
        input = input.cuda()
        outputs = model([input, unsup_input, unsup_labelmap])  
        target = target.cuda(non_blocking=True) 
        target_weight = target_weight.cuda(non_blocking=True)   #关键点的权重
        # if isinstance(outputs, list):
        #     loss_total = criterion(outputs[0], target, target_weight) 
        #     for output in outputs[1:]:
        #         loss_total += criterion(output, target, target_weight)  #output第一个维度就是batchsize 第二个维度就是17张热图  通过热图里面最大的点来作为关键点的预测
        # else:
        loss_total = criterion(outputs, target, target_weight, dino_feat=dino_feat, joints_vis=joints_vis)
        loss = loss_total[0]
        # compute gradient and do update step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure accuracy and record loss
        losses.update(loss.item(), input.size(0))
        losses_sup.update(loss_total[2].item(), input.size(0))
        losses_unsup.update(loss_total[3].item(), input.size(0))
        if config.TRAIN.MT:
            loss_seg_unsup.update(loss_total[4].item(), input.size(0))
        if config.TRAIN.DINO > 0:
            sim_loss.update(loss_total[-1].item(), input.size(0))
        #需要修改PCK中的尺度因子
        if config.TEST.PCK_THRE != 0.2:#是MPII
            dataset_name = 'not_vfss'
            # print(f'使用的config.TEST.PCK_THRE:{config.TEST.PCK_THRE},请注意lab dataset应该是0.2，mpii应该是0.5') 
        else:
            dataset_name = 'vfss'
        _, avg_acc, cnt, pred, _ = accuracy(outputs['sup_ht1'].detach().cpu().numpy(),
                                         target.detach().cpu().numpy(), thr=config.TRAIN.PCK_THRE, dataset=dataset_name)
        acc.update(avg_acc, cnt)

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        #输出信息 logger
        if i % config.PRINT_FREQ == 0 and config.LOCAL_RANK==0:
            msg = 'Epoch: [{0}][{1}/{2}]\t' \
                  'Time {batch_time.val:.3f}s ({batch_time.avg:.3f}s)\t' \
                  'Speed {speed:.1f} samples/s\t' \
                  'Data {data_time.val:.3f}s ({data_time.avg:.3f}s)\t' \
                  'Loss {loss.val:.5f} ({loss.avg:.5f})\t' \
                  'losses_sup {losses_sup.val:.5f} ({losses_sup.avg:.5f})\t' \
                  'losses_unsup {losses_unsup.val:.5f} ({losses_unsup.avg:.5f})\t' \
                  'loss_seg_unsup {loss_seg_unsup.val:.5f} ({loss_seg_unsup.avg:.5f})\t' \
                  'sim_loss {sim_loss.val:.5f} ({sim_loss.avg:.5f})\t' \
                  'Accuracy {acc.val:.3f} ({acc.avg:.3f})'.format(
                      epoch, i, len(train_loader), batch_time=batch_time,
                      speed=input.size(0)/batch_time.val,
                      data_time=data_time, loss=losses, losses_sup=losses_sup, losses_unsup=losses_unsup, loss_seg_unsup=loss_seg_unsup, sim_loss=sim_loss,
                      acc=acc)
            logger.info(msg)


            prefix = '{}_{}'.format(os.path.join(output_dir, 'train'), i)
            save_debug_images(config, input, joints, target, pred*4, outputs,
                              prefix)
    return acc.avg


def denormalize(image, mean, std):
    """
    将标准化的图像反归一化到原始值范围。
    """
    for c in range(3):  # 假设图像是RGB通道
        image[c] = image[c] * std[c] + mean[c]
    return image

def visualize_keypoints_single(raw_img, keypoints, save_path, index):
    """
    可视化关键点，并将图像保存。

    Parameters:
    - raw_img: 原始图像 (H, W, C)
    - keypoints: 关键点坐标 (N, 2)，N为关键点数量
    - save_path: 保存图像的路径
    - index: 当前图像的索引，决定保存的文件名
    """
    # 创建图像
    plt.imshow(raw_img)
    
    # 绘制关键点
    for (x, y) in keypoints:
        # 将关键点坐标从 [0, 1] 转换为图像坐标
        plt.scatter(x, y, c='blue', s=10, marker='o')  # 蓝色实心圆点
    
    # 创建保存路径，如果不存在则创建
    os.makedirs(save_path, exist_ok=True)
    
    # 保存图像
    plt.axis('off')  # 不显示坐标轴
    plt.savefig(os.path.join(save_path, f'{index}.png'), bbox_inches='tight', pad_inches=0)
    plt.close()

def visualize_keypoints(raw_img, gt_keypoints, pred_keypoints, save_path, index):
    """
    可视化关键点，并将图像保存。
    
    Parameters:
    - raw_img: 原始图像 (H, W, C)
    - gt_keypoints: ground truth关键点坐标 (N, 2)
    - pred_keypoints: 模型预测的关键点坐标 (N, 2)
    - save_path: 保存图像的路径
    - index: 当前图像的索引，决定保存的文件名
    """
    # 创建图像
    plt.imshow(raw_img)
    
    # 绘制ground truth关键点（绿色）
    for (x, y) in gt_keypoints:
        plt.scatter(x, y, c='green', s=50, marker='o')  # 绿色实心圆点
    
    # 绘制模型预测的关键点（蓝色）
    for (x, y) in pred_keypoints:
        plt.scatter(x, y, c='blue', s=50, marker='o')  # 蓝色实心圆点
    
    # 创建保存路径，如果不存在则创建
    os.makedirs(save_path, exist_ok=True)
    
    # 保存图像
    plt.axis('off')  # 不显示坐标轴
    plt.savefig(os.path.join(save_path, f'{index}.png'), bbox_inches='tight', pad_inches=0)
    plt.close()
    

    
def validate(config, val_loader, val_dataset, model, criterion, output_dir,
             ):
    batch_time = AverageMeter()
    losses = AverageMeter()
    acc = AverageMeter()
    acc2 = AverageMeter()
    acc3 = AverageMeter()
    distance1 = AverageMeter()
    distance2 = AverageMeter()
    distance = AverageMeter()
    criterion = JointsMSELoss(config.LOSS.USE_TARGET_WEIGHT,config)

    # switch to evaluate mode
    model.eval()


    with torch.no_grad():
        end = time.time()
        pred_keypoints_result = []
        gt_keypoints_result = []
        save_path = './purea_pred_50'
        save_visual = False
        for i, (input, target, target_weight, meta, raw_img, joints_vis) in enumerate(val_loader):
            # compute output

            if config.MODEL.NAME in ['pose_dual']:
                output_list = model(input)
                output = output_list[0]
                output_2 = output_list[1]
            else:
                output = model(input)

            target = target.cuda(non_blocking=True)
            target_weight = target_weight.cuda(non_blocking=True)

            loss = criterion(output, target, target_weight)

            hm_type='gaussian'

            num_images = input.size(0)
            # measure accuracy and record loss
            losses.update(loss.item(), num_images)
            if config.TEST.PCK_THRE != 0.2:#是MPII
                dataset_name = 'not_vfss'
                # print(f'使用的config.TEST.PCK_THRE:{config.TEST.PCK_THRE},请注意lab dataset应该是0.2，mpii应该是0.5') 
            else:
                dataset_name = 'vfss'
            _, avg_acc, cnt, pred, maxvals = accuracy(output.cpu().numpy(),
                                             target.cpu().numpy(), thr=config.TEST.PCK_THRE, dataset=dataset_name)
            _, avg_acc2, cnt2, pred2, maxvals2 = accuracy(output_2.cpu().numpy(),
                                             target.cpu().numpy(), thr=config.TEST.PCK_THRE, dataset=dataset_name)
            _, avg_acc3, cnt3, pred3, maxvals3 = accuracy((0.5*output+0.5*output_2).cpu().numpy(),
                                             target.cpu().numpy(), thr=config.TEST.PCK_THRE, dataset=dataset_name)
            
            if dataset_name == 'vfss':
                avg_distance1, cnt_distance1 = euclidean_distance(output.cpu().numpy(),
                                             target.cpu().numpy())
                avg_distance2, cnt_distance2 = euclidean_distance(output_2.cpu().numpy(),
                                             target.cpu().numpy())
                avg_distance, cnt_distance = euclidean_distance((0.5*output+0.5*output_2).cpu().numpy(),
                                             target.cpu().numpy())
                distance.update(avg_distance, cnt_distance)
                distance1.update(avg_distance1, cnt_distance1)
                distance2.update(avg_distance2, cnt_distance2)
                

            # acc.update(avg_acc, cnt)
            acc.update(avg_acc, cnt)
            acc2.update(avg_acc2, cnt2)
            acc3.update(avg_acc3, cnt3)
            pred_keypoints_result.append(pred3 * 4)
            gt_keypoints_result.append(meta)
            if save_visual:
                # save_path = './可视化_ground_truth'
                # for k in range(len(output)):
                #     visualize_keypoints(raw_img[k], meta[k], save_path, index=i* config.TEST.BATCH_SIZE + k)

                for k in range(len(output)):
                    visualize_keypoints(raw_img[k], meta[k], pred3[k] * 4, save_path, index=i* config.TEST.BATCH_SIZE + k)
            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if (i % config.PRINT_FREQ == 0 or i == len(val_loader) - 1 ) and config.LOCAL_RANK==0:
                msg = 'Test: [{0}/{1}]\t' \
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t' \
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t' \
                      'Accuracy {acc.val:.3f} ({acc.avg:.3f})'.format(
                          i, len(val_loader), batch_time=batch_time,
                          loss=losses, acc=acc3)
                logger.info(msg)
                if i == len(val_loader) - 1:
                    final_acc = acc3
                    logger.info(f'Final PCK:{final_acc.avg: 6f}')
                    if dataset_name == 'vfss':
                        logger.info(f'net1 Mean Eudlidean distance:{distance1.avg: 6f}')
                        logger.info(f'net2 Mean Eudlidean distance:{distance2.avg: 6f}')
                        logger.info(f'fusion Mean Eudlidean distance:{distance.avg: 6f}')

                if config.DEBUG.DEBUG:
                    dirs = os.path.join(output_dir,'heatmap')
                    checkdir(dirs)
                    prefix = '{}_{}'.format(os.path.join(dirs, 'val'), i)
                    save_debug_images(config, input, meta, target, pred*4, output, prefix)

        pred_keypoints_result = np.concatenate(pred_keypoints_result, axis=0)
        gt_keypoints_result = np.concatenate(gt_keypoints_result, axis=0)
        if save_visual:
            np.save(save_path+"_npy", pred_keypoints_result)
            np.save("gt_npy", gt_keypoints_result)
        if config.LOCAL_RANK!=0:
            return 0,0,0
    return acc.avg, acc2.avg, acc3.avg

# markdown format output
def _print_name_value(name_value, full_arch_name):
    names = name_value.keys()
    values = name_value.values()
    num_values = len(name_value)
    logger.info(
        '| Arch ' +
        ' '.join(['| {}'.format(name) for name in names]) +
        ' |'
    )
    logger.info('|---' * (num_values+1) + '|')
    logger.info(
        '| ' + full_arch_name + ' ' +
        ' '.join(['| {:.4f}'.format(value) for value in values]) +
         ' |'
    )


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

def checkdir(dirs):
    if not os.path.exists(dirs):
        os.makedirs(dirs)
        

def accuracy(output, target, hm_type='gaussian', thr=0.5, dataset='vfss'):
    
    '''
    Calculate accuracy according to PCK,
    but uses ground truth heatmap rather than x,y locations  使用的不是人工标注点，而是使用热图来计算
    First value to be returned is average accuracy across 'idxs',
    followed by individual accuracies
    '''
    idx = list(range(output.shape[1]))
    norm = 1.0
    if hm_type == 'gaussian':
        pred, maxvals = get_max_preds(output)   
        target, _ = get_max_preds(target) 
        h = output.shape[2]
        w = output.shape[3]
        if dataset != 'vfss':
            norm = np.ones((pred.shape[0], 2)) * np.array([h, w]) / 10   #尺度因子
        else:
            norm = np.ones((pred.shape[0], 2)) * np.sqrt(h**2+w**2) / 10
    dists = calc_dists(pred, target, norm)

    acc = np.zeros((len(idx) + 1))
    avg_acc = 0
    cnt = 0
    # print(f"dists:{dists.shape}")
    # print(f"acc:{acc.shape}")
    # print(f"output:{output.shape}")
    # print(f"idx:{idx}")
    for i in range(len(idx)):
        acc[i + 1] = dist_acc(dists[idx[i]], thr=thr)  #多少
        if acc[i + 1] >= 0:
            avg_acc = avg_acc + acc[i + 1]
            cnt += 1
    # print(f"acc:{acc}")
    avg_acc = avg_acc / cnt if cnt != 0 else 0  #平均准确率
    if cnt != 0:
        acc[0] = avg_acc
    return acc, avg_acc, cnt, pred, maxvals

def calc_dists(preds, target, normalize):
    preds = preds.astype(np.float32)
    target = target.astype(np.float32)
    dists = np.zeros((preds.shape[1], preds.shape[0]))
    for n in range(preds.shape[0]):
        for c in range(preds.shape[1]):
            if target[n, c, 0] > 1 and target[n, c, 1] > 1:
                normed_preds = preds[n, c, :] / normalize[n]
                normed_targets = target[n, c, :] / normalize[n]
                dists[c, n] = np.linalg.norm(normed_preds - normed_targets)
            else:
                dists[c, n] = -1
    return dists

def euclidean_distance(output, target, hm_type='gaussian', dataset='vfss'):
    
    '''
    Calculate accuracy according to PCK,
    but uses ground truth heatmap rather than x,y locations  使用的不是人工标注点，而是使用热图来计算
    First value to be returned is average accuracy across 'idxs',
    followed by individual accuracies
    '''
    assert dataset == 'vfss'
    idx = list(range(output.shape[1]))
    norm = 1.0
    if hm_type == 'gaussian':
        pred, maxvals = get_max_preds(output)   
        target, _ = get_max_preds(target) 
        h = output.shape[2]
        w = output.shape[3]
        
    dists = calc_dists_no_norm(pred, target)

    cnt = output.shape[0] * output.shape[1]
    avg_distance = dists.sum() * 612/(4*h)
    return avg_distance/cnt, cnt

def calc_dists_no_norm(preds, target):
    preds = preds.astype(np.float32)
    target = target.astype(np.float32)
    dists = np.zeros((preds.shape[1], preds.shape[0]))
    for n in range(preds.shape[0]):
        for c in range(preds.shape[1]):
            dists[c, n] = np.linalg.norm(preds[n, c, :] - target[n, c, :])
            
    return dists

def dist_acc(dists, thr=0.5):
    ''' Return percentage below threshold while ignoring values with a -1 '''
   
    dist_cal = np.not_equal(dists, -1)
    num_dist_cal = dist_cal.sum()
    # print(f"dists:{dists.shape}")
    # print(f"dists:{dists}")
    # print(f"dist_cal:{dist_cal.shape}")
    # print(f"dist_cal:{dist_cal}")
    # print("................")
    
    
    if num_dist_cal > 0:
        return np.less(dists[dist_cal], thr).sum() * 1.0 / num_dist_cal   #小于阈值的有多少
    else:
        return -1
    