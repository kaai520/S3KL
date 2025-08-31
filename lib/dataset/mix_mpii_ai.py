# ------------------------------------------------------------------------------
# Written by Rongchang Xie (rongchangxie@pku.edu.cn) 
# ------------------------------------------------------------------------------
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import random
import copy
from core.config import config
from dataset.JointsDataset import JointsDataset, JointsDataset_labelmap
from dataset.mpii import MPIIDataset, MPIIDataset_labelmap
from dataset.ai_challenger import AIDataset, AIDataset_labelmap
from utils.rand_augment import RandAugment

class Mixed_MPII_AI_Dataset(JointsDataset):

    def __init__(self, cfg, root, image_set, is_train, transform=None):
        super().__init__(cfg, root, image_set, is_train, transform)
        # Labeled set
        self.mpii = MPIIDataset(cfg, root, image_set, is_train, transform, rand_subset=True)
        cfg.DATASET.TRAIN_LEN = 10000
        if cfg.RAW_INPUT:
            # self.ai = AIDataset(cfg, root, image_set, is_train, transform)
            self.ai = MPIIDataset(cfg, root, image_set, is_train, transform)
        else:
            # self.ai = AIDataset(cfg, root, image_set, is_train, transform)
            self.ai = MPIIDataset(cfg, root, image_set, is_train, transform)
        np.random.seed(1314)

        self.mpii_size = len(self.mpii.db)
        self.ai_size = len(self.ai.db)
        
        self.sets = [self.mpii, self.ai]
        self.sizes = [self.mpii_size, self.ai_size]

        self.group_size = max(self.sizes)
        self.cfg = cfg
        if cfg.CONS_RAND_AUG:
            N,M = 2,cfg.RAND_MAGNITUDE
            transform_aug = copy.deepcopy(transform)
            transform_aug.transforms.insert(0, RandAugment(N, M))
            self.aug_ai = AIDataset(cfg, root, image_set, is_train, transform_aug)
            self.sets.append(self.aug_ai)
            self.set_dic={1:2}

    def __len__(self):
        return self.group_size

    def __getitem__(self, idx):

        # Set the MPII joints as joint_vis of AI
        ai_joint_ind = [] 
        mapping = self.sets[0].u2a_mapping
        for i in range(len(mapping)):
            if mapping[i] != '*':
                ai_joint_ind.append(int(i))

        # Pre define the rotation angle and scale
        rf = self.sets[0].rotation_factor
        rot = np.clip(np.random.randn()*rf, -rf*2, rf*2) \
            if random.random() <= 0.6 else 0

        sf = self.sets[0].scale_factor
        scale = np.clip(np.random.randn()*sf + 1, 1 - sf, 1 + sf)
        flip = random.random() <= 0.5

        input, labelmap, target, weight, meta = [], [], [], [], []
        for k, data in enumerate(self.sets[:2]):   
            # loop the small dataset to construct pair
            # Assume that labeled set is smaller
            if k==0:
                t_idx = np.random.choice(self.sizes[k], 1)[0]
            else:
                t_idx = idx

            # Get the same transform for unsup and unsup_aug
            if k==0:
                i, l_map, t, w, m = data.__getitem__(t_idx, name='mpii')
            else:
                i, l_map, t, w, m = data.__getitem__(t_idx, rot_angle = rot, scale = scale, flip=flip, name='aic')

            input.append(i)
            labelmap.append(l_map)
            if self.cfg.CONS_RAND_AUG and k in self.set_dic:
                ind = self.set_dic[k]
                aug_i, _, _, _  = self.sets[ind].__getitem__(t_idx, rot_angle = rot, scale = scale, flip=flip)
                input.append(aug_i)

            # Set all joint of labeled set are visible in unlabel set
            if k == 1 :
                w.zero_()
                w[ai_joint_ind, :] = 1
                m['joints_vis'] = meta[0]['joints_vis'].copy()
                m['joints_vis'][ai_joint_ind, :] = 1

            target.append(t)
            weight.append(w)
            meta.append(m)

        return input, labelmap, target, weight, meta
    
class Mixed_MPII_AI_Dataset_labelmap(JointsDataset_labelmap):
    
    def __init__(self, cfg, root, image_set, is_train, transform=None):
        super().__init__(cfg, root, image_set, is_train, transform)
        # Labeled set
        self.mpii = MPIIDataset_labelmap(cfg, root, image_set, is_train, transform) 
        cfg.DATASET.TRAIN_LEN = 0
        if cfg.RAW_INPUT:
            # self.ai = AIDataset_labelmap(cfg, root, image_set, False, transform)
            self.ai = MPIIDataset_labelmap(cfg, root, image_set, False, transform)
        else:
            # self.ai = AIDataset_labelmap(cfg, root, image_set, False, transform) 
            self.ai = MPIIDataset_labelmap(cfg, root, image_set, False, transform)
        np.random.seed(1314)

        self.mpii_size = len(self.mpii.db)
        self.ai_size = len(self.ai.db)
        
        self.sets = [self.mpii, self.ai]
        self.sizes = [self.mpii_size, self.ai_size]

        self.group_size = max(self.sizes)
        self.cfg = cfg
        if cfg.CONS_RAND_AUG:
            N,M = 2,cfg.RAND_MAGNITUDE
            transform_aug = copy.deepcopy(transform)
            transform_aug.transforms.insert(0, RandAugment(N, M))
            self.aug_ai = AIDataset(cfg, root, image_set, is_train, transform_aug)
            self.sets.append(self.aug_ai)
            self.set_dic={1:2}

    def __len__(self):
        return self.group_size

    def __getitem__(self, idx):

        # Set the MPII joints as joint_vis of AI
        ai_joint_ind = [] 
        mapping = self.sets[0].u2a_mapping
        for i in range(len(mapping)):
            if mapping[i] != '*':
                ai_joint_ind.append(int(i))

        # Pre define the rotation angle and scale
        rf = self.sets[0].rotation_factor
        rot = np.clip(np.random.randn()*rf, -rf*2, rf*2) \
            if random.random() <= 0.6 else 0

        sf = self.sets[0].scale_factor
        scale = np.clip(np.random.randn()*sf + 1, 1 - sf, 1 + sf)
        flip = random.random() <= 0.5

        input_seg, meta = [], []
        labelmap_list, labelmap2_list = [], []
        for k, data in enumerate(self.sets[:2]):   
            # loop the small dataset to construct pair
            # Assume that labeled set is smaller
            if k==0:
                t_idx = np.random.choice(self.sizes[k], 1)[0]
            else:
                t_idx = idx

            # Get the same transform for unsup and unsup_aug
            if k==0:
                i_s, labelmap, labelmap2, m = data.__getitem__(t_idx)
            else:
                i_s, labelmap, labelmap2, m = data.__getitem__(t_idx, rot_angle = rot, scale = scale, flip=flip)

            input_seg.append(i_s)
            labelmap_list.append(labelmap)
            labelmap2_list.append(labelmap2)
            if self.cfg.CONS_RAND_AUG and k in self.set_dic:
                ind = self.set_dic[k]
                aug_i, _, _, _  = self.sets[ind].__getitem__(t_idx, rot_angle = rot, scale = scale, flip=flip)
                input.append(aug_i)

            # Set all joint of labeled set are visible in unlabel set
            # if k == 1 :
            meta.append(m)

        return input_seg, labelmap_list, labelmap2_list, meta
