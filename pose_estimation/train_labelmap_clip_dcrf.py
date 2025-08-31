# -*- coding: UTF-8 -*-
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
from core.function import train, train_labelmap, train_labelmap_rsepm, train_labelmap_clip_dcrf
from core.function import validate
from utils.utils import get_optimizer
from utils.utils import save_checkpoint
from utils.utils import create_logger
import dataset
import models
from torch.utils.data.distributed import DistributedSampler
import networks
import sys
import clip
sys.path.append("/mnt/ssd/zhoukai/RG-Pose")
from pytorch_grad_cam import GradCAM
# sys.path.append('/home/zhoukai/human_seg_simple/core')
# from networks import RSEPM
# from human_seg_simple.core.networks import RSEPM
# sys.path.append('../../')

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
    parser.add_argument("--dataset", type=str, default='lip', choices=['lip', 'atr', 'pascal'])
    parser.add_argument("--model-restore", type=str, default='', help="restore pretrained model parameters.")
    parser.add_argument("--logits", action='store_true', default=False, help="whether to save the logits.")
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
        
def zeroshot_classifier(classnames, templates, model, device='cuda'):
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates] #format with class
            texts = clip.tokenize(texts).to(device) #tokenize
            class_embeddings = model.encode_text(texts) #embed with text encoder
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)
    return zeroshot_weights.t()

def reshape_transform(tensor, height=28, width=28):
    tensor = tensor.permute(1, 0, 2)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result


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

    # Data loading code
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_transforms = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

    this_dir = os.path.dirname(__file__)

    setup_seed(config.TRAIN.SEED)
    train_dataset = eval('dataset.'+config.DATASET.TRAIN_DATASET)(
        config,
        config.DATASET.ROOT,
        config.DATASET.TRAIN_SET,
        True,
        train_transforms,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.TRAIN.BATCH_SIZE*len(gpus),
        shuffle=True,
        num_workers=config.WORKERS,
        pin_memory=True
    )

    # num_classes_seg = dataset_settings[args.dataset]['num_classes']
    # input_size_seg = dataset_settings[args.dataset]['input_size']
    # label_seg = dataset_settings[args.dataset]['label']
    # model_seg = networks.init_model('resnet101', num_classes=num_classes_seg, pretrained=None)
    # state_dict_seg = torch.load(args.model_restore)['state_dict']
    # from collections import OrderedDict
    # new_state_dict = OrderedDict()
    # for k, v in state_dict_seg.items():
    #     name = k[7:]  # remove `module.`
    #     new_state_dict[name] = v
    # model_seg.load_state_dict(new_state_dict)
    
    palette = get_palette(2)

    if args.distributed:
        # 4) 封装之前要把模型移到对应的gpu
        model.to(device)
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = torch.nn.parallel.DistributedDataParallel(model,device_ids=[local_rank],
                    output_device=local_rank, find_unused_parameters=True)
    else:
        device='cuda'
        model, _ = clip.load('/mnt/ssd/zhoukai/human_seg_simple/ViT-B-16.pt', device=device)
        if torch.cuda.is_available():
            model.cuda()
        if config.DATASET.GENERATE_LABELMAP == 'human_mask': 
            fg_labels = ['person','apparel','background']
        else:
            fg_labels = ['head', 'torso', 'upper arms',
                'forearms', 'thighs', 'calves']
        fg_text_features = zeroshot_classifier(fg_labels, ['a clean origami {}.'], model)
        target_layers = [model.visual.transformer.resblocks[-1].ln_1]
        cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)
        fg_text_features = fg_text_features.to(device) #得到prompt的text feature
  
    begin_epoch = config.TRAIN.BEGIN_EPOCH

    for epoch in range(begin_epoch, 1): #就一个epoch
        
        train_labelmap_clip_dcrf(config, fg_labels, train_loader, model, palette, fg_text_features, cam)

        if hasattr(train_loader.dataset, 'shuffle_ind'):
            train_loader.dataset.shuffle_ind()


if __name__ == '__main__':
    main()
