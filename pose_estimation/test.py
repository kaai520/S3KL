# ------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# Modified by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import argparse
from distutils.log import error
import os
import pprint
import shutil
import math
from pathlib import Path
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.optim as optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision
import numpy as np
import random
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
import _init_paths
from core.config import config
from core.config import update_config
from core.config import update_dir
from core.config import get_model_name
from core.loss import JointsMSELoss, PoseCoLoss_new
from core.function import train
from core.function import validate
from utils.utils import get_optimizer
from utils.utils import save_checkpoint
from utils.utils import create_logger
# import dataset
from dataset import lab_dataset, lab_dataset_mpii
# from dataset import mix_coco_coco, coco 
import models
from torch.utils.data.distributed import DistributedSampler
# import networks
def setup_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def get_palette(num_cls):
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
def parse_args():
    parser = argparse.ArgumentParser(description='Train keypoints network')
    # general
    parser.add_argument('--cfg',
                        help='experiment configure file name',
                        required=True,
                        type=str)

    args, rest = parser.parse_known_args()
    # update config
    update_config(args.cfg)

    # training
    parser.add_argument('--frequent',
                        help='frequency of logging',
                        default=config.PRINT_FREQ,
                        type=int)
                        
    parser.add_argument('--gpus',
                        help='gpus',
                        type=str)

    parser.add_argument('--num_gpus',
                        help='num_gpus for DDP',
                        type=str)

    parser.add_argument('--workers',
                        help='num of dataloader workers',
                        type=int)
    parser.add_argument('--local_rank',
                        help='num of dataloader workers',
                        type=int)

    parser.add_argument(
        '--modelDir', help='model directory', type=str, default='')
    parser.add_argument('--logDir', help='log directory', type=str, default='')
    parser.add_argument(
        '--dataDir', help='data directory', type=str, default='')
    parser.add_argument(
        '--data-format', help='data format', type=str, default='')

    parser.add_argument('--NoDebug', type=str, default='', 
                       help='create model without Debug')
    parser.add_argument('--pretrained_model', type=str, default='', 
                       help='The path of pretrained model')

    parser.add_argument(
        '--distributed',
        action='store_true',
        help='whether using distributed training')
    args = parser.parse_args()
    update_dir(args.modelDir, args.logDir, args.dataDir)

    return args

def reset_config(config, args):
    if args.gpus:
        config.GPUS = args.gpus
    if args.workers:
        config.WORKERS = args.workers
    if args.data_format:
        config.DATASET.DATA_FORMAT = args.data_format
    if args.NoDebug:
        config.DEBUG.DEBUG = False
        config.TEST.SAVE_RESULT = False
    if args.pretrained_model:
        config.MODEL.PRETRAINED = args.pretrained_model
        


def main():
    args = parse_args()
    reset_config(config, args)
    # torch.set_num_threads(1)

    gpus = [int(i) for i in config.GPUS.split(',')]
    if args.distributed:
        # 1) 初始化
        torch.distributed.init_process_group(backend="nccl")
        # 2） 配置每个进程的gpu
        local_rank = args.local_rank
        config.LOCAL_RANK = local_rank
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        torch.cuda.set_device(gpus[0])
    

    logger, final_output_dir, tb_log_dir = create_logger(
        config, args.cfg, 'train')

    if config.LOCAL_RANK==0:
        logger.info('torch version: '+torch.__version__)
        logger.info('torchvision version: '+torchvision.__version__)

        logger.info(pprint.pformat(args))
        logger.info(pprint.pformat(config))

    torch.backends.cudnn.enabled = config.CUDNN.ENABLED

    this_dir = os.path.dirname(__file__)
    #备份重要文件
    shutil.copy2(
        os.path.join(this_dir, '../lib/models', config.MODEL.NAME + '.py'),
        final_output_dir)
    shutil.copy2(
        os.path.join(this_dir, '../lib/core/loss.py'),
        final_output_dir)
 
    shutil.copy2(
        os.path.join(this_dir, '../lib/dataset/lab_dataset_mpii.py'),
        final_output_dir)
    shutil.copy2(
        os.path.join(this_dir, '../lib/dataset/lab_dataset.py'),
        final_output_dir)

    setup_seed(config.TRAIN.SEED)
    if config.DATASET.DATASET_NAME == 'mpii':
        train_data = lab_dataset_mpii.trainset(config)
        test_data = lab_dataset_mpii.testset(config)
    elif config.DATASET.DATASET_NAME == 'vfss':
        train_data = lab_dataset.trainset(config)
        test_data = lab_dataset.testset(config)

    if args.distributed:
        train_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=config.TRAIN.BATCH_SIZE,
            pin_memory=True,
            num_workers = config.WORKERS,
            sampler=DistributedSampler(train_data)
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=config.TRAIN.BATCH_SIZE*len(config.GPUS),
            shuffle=config.TRAIN.SHUFFLE,
            num_workers = config.WORKERS
        )

    
    valid_loader = torch.utils.data.DataLoader(
        test_data,
        batch_size=config.TEST.BATCH_SIZE*len(config.GPUS),
        shuffle=False,
        num_workers=config.WORKERS,
        pin_memory=True
    )
    model = eval('models.'+config.MODEL.NAME+'.get_pose_net')(
        config, is_train=True
    )

    para = list(model.parameters())

    if args.distributed:
        # 4) 封装之前要把模型移到对应的gpu
        model.to(device)
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = torch.nn.parallel.DistributedDataParallel(model,device_ids=[local_rank],
                    output_device=local_rank, find_unused_parameters=True)
    else:
        model = torch.nn.DataParallel(model, device_ids=gpus).cuda()
   

    optimizer = get_optimizer(config, para)

    best_mean = 0.0
    best_model = False
    begin_epoch = config.TRAIN.BEGIN_EPOCH
    last_epoch = -1

    # if config.TRAIN.RESUME and os.path.exists(checkpoint_file):
    #     logger.info("=> loading checkpoint '{}'".format(checkpoint_file))
    #     checkpoint = torch.load(checkpoint_file, map_location='cpu')
    #     begin_epoch = checkpoint['epoch']
    #     last_epoch = checkpoint['epoch']
    #     best_perf = checkpoint['perf']
    #     best_mean = checkpoint['best_mean']
    #     tau = checkpoint['tau']
    #     p = checkpoint['p']
    #     logger.info("tau是{}".format(tau))
    #     logger.info("p是{}".format(p))
    #     logger.info("last_epoch是{}".format(last_epoch))
    #     model.module.load_state_dict(checkpoint['state_dict'])

    #     optimizer.load_state_dict(checkpoint['optimizer'])
    #     logger.info("=> loaded checkpoint '{}' (epoch {})".format(
    #         checkpoint_file, checkpoint['epoch']))
    
    logger.info('=> loading model from {}'.format(config.TEST.MODEL_FILE))
    model_state = torch.load(config.TEST.MODEL_FILE, map_location='cpu')
    if isinstance(model_state, dict) and 'state_dict' in model_state:
        print('checkpoint')
        model_state = model_state['state_dict']
    model.module.load_state_dict(model_state, strict=False)

    if config.TRAIN.LR_MODE == 'multistep':
        logger.info("本次选择的是multistep")
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, config.TRAIN.LR_STEP, config.TRAIN.LR_FACTOR,last_epoch=last_epoch)
    elif config.TRAIN.LR_MODE == 'cos':
        logger.info("本次选择的是cos")
        lr_scheduler =  torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = config.TRAIN.END_EPOCH, last_epoch=last_epoch) #  * iters 
    elif config.TRAIN.LR_MODE == 'exp':
        logger.info("本次选择的是exp")
        lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95, last_epoch=last_epoch)
    else:
        raise ValueError('Please use the right mode name')

    if config.MODEL.NAME in ['pose_resnet','pose_hrnet']:
        criterion = JointsMSELoss(
            use_target_weight=config.LOSS.USE_TARGET_WEIGHT, cfg = config,
        ).cuda()
    elif config.MODEL.NAME in ['pose_dual']:
      
        criterion = PoseCoLoss_new(
            use_target_weight=config.LOSS.USE_TARGET_WEIGHT, cfg = config
        ).cuda()
    elif config.MODEL.NAME in ['pose_cons']:
        criterion = PoseDisLoss(
            use_target_weight=config.LOSS.USE_TARGET_WEIGHT, cfg = config,
        ).cuda()

    # for epoch in range(begin_epoch, config.TRAIN.END_EPOCH):
    #     if 1:
    #         train(config, train_loader, model, criterion, optimizer, epoch,
    #                     final_output_dir)
        
    #         lr_scheduler.step()

    #         if hasattr(train_loader.dataset, 'shuffle_ind'):
    #             train_loader.dataset.shuffle_ind()
        
    # if ((epoch+1) % config.TEST.INTERVAL == 0) or ((epoch+1)==config.TRAIN.END_EPOCH):  
    #     # evaluate on validation set
    acc, acc_2, acc_3 = validate(config, valid_loader, test_data, model, criterion, 
                final_output_dir)
        
    if config.LOCAL_RANK!=0:
        exit()
    if acc_3 > best_mean:
        #求的是双网络均值的最大值
        
        logger.info('出现了双网络均值的最大值')
        logger.info('until now best-mean mAP:{}'.format(acc_3))
        logger.info('net1是:{}'.format(acc))
        logger.info('net2是:{}'.format(acc_2))
        best_mean = acc_3
        best_model = True
    else:
        
        logger.info('目前net1是:{}'.format(acc))
        logger.info('目前net2是:{}'.format(acc_2))
        logger.info('目前fusion结果是:{}'.format(acc_3))
        best_model = False
    
    logger.info('=> saving checkpoint to {}'.format(final_output_dir))
    logger.info('until now best mAP:{}'.format(best_mean))
    
    # save_checkpoint({
    #     'epoch': epoch + 1,
    #     'model': get_model_name(config),
    #     'state_dict': model.module.state_dict(),
    #     'best_mean': best_mean, 
    #     'optimizer': optimizer.state_dict(),
    # }, best_model, final_output_dir)

    # if config.SAVE_INTER>0 and epoch % config.SAVE_INTER == 0:
    #     filename = os.path.join(final_output_dir, 'State_epoch{}.pth.tar'.format(epoch))
    #     logger.info('=> saving checkpoint to {}'.format(filename))
    #     torch.save(model.module.state_dict(), filename)
    # if config.LOCAL_RANK==0:
    #     final_model_state_file = os.path.join(final_output_dir,
    #                                         'final_state.pth.tar')
    #     logger.info('saving final model state to {}'.format(
    #         final_model_state_file))
    #     torch.save(model.module.state_dict(), final_model_state_file)
    

if __name__ == '__main__':
    main()
