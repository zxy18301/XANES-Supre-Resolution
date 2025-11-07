# -*- coding: utf-8 -*-
"""
Created on Tue Aug  2 01:11:41 2022

@author: 93969
"""

import random
import h5py
import numpy as np
from torch.utils.data import Dataset


class TrainDataset(Dataset):
    def __init__(self, h5_file, patch_size, scale, transform):
        super(TrainDataset, self).__init__()
        self.h5_file = h5_file
        self.patch_size = patch_size
        self.scale = scale
        self.transform = transform

    @staticmethod
    def random_crop(lr, hr, size, scale):
        lr_left = random.randint(0, lr.shape[1] - size - 1)
        # print(lr.shape)
        # lr_left = 0
        lr_right = lr_left + size
        lr_top = random.randint(0, lr.shape[0] - size - 1)
        # lr_top = 0
        lr_bottom = lr_top + size
        hr_left = lr_left * scale
        hr_right = lr_right * scale
        hr_top = lr_top * scale
        hr_bottom = lr_bottom * scale
        lr = lr[lr_top:lr_bottom, lr_left:lr_right]
        hr = hr[hr_top:hr_bottom, hr_left:hr_right]
        return lr, hr

    @staticmethod
    def random_horizontal_flip(lr, hr):
        if random.random() < 0.5:
            lr = lr[:, ::-1, :].copy()
            hr = hr[:, ::-1, :].copy()
        return lr, hr

    @staticmethod
    def random_vertical_flip(lr, hr):
        if random.random() < 0.5:
            lr = lr[::-1, :, :].copy()
            hr = hr[::-1, :, :].copy()
        return lr, hr

    @staticmethod
    def random_rotate_90(lr, hr):
        if random.random() < 0.5:
            lr = np.rot90(lr, axes=(1, 0)).copy()
            hr = np.rot90(hr, axes=(1, 0)).copy()
        return lr, hr

    def __getitem__(self, idx):
        with h5py.File(self.h5_file, 'r') as f:
            lr = np.array(f['lr'][str(idx)][::])
            hr = np.array(f['hr'][str(idx)][::])
            # lr -= 0.437
            # hr -= 0.437
            # lr, hr = self.random_crop(lr, hr, self.patch_size, self.scale)
            # lr, hr = self.random_horizontal_flip(lr, hr)
            # lr, hr = self.random_vertical_flip(lr, hr)
            # lr, hr = self.random_rotate_90(lr, hr)
            # lr = (lr-0.437) / 0.225
            # hr = (hr-0.437) / 0.225

            lr = lr.astype(np.float32).transpose([0, 3, 1, 2])
            # lr = lr.astype(np.float32).transpose([2,0,1])
            hr = hr.astype(np.float32).transpose([2, 0, 1])
            # lr = lr / np.max(lr)
            # hr = hr / np.max(hr)
            return lr, hr

    def __len__(self):
        with h5py.File(self.h5_file, 'r') as f:
            return len(f['lr'])


class EvalDataset(Dataset):
    def __init__(self, h5_file, transform):
        super(EvalDataset, self).__init__()
        self.h5_file = h5_file
        self.transform = transform

    def __getitem__(self, idx):
        with h5py.File(self.h5_file, 'r') as f:
            lr = np.array(f['lr'][str(idx)][::])
            hr = np.array(f['hr'][str(idx)][::])
            
            # lr -= 0.437
            # hr -= 0.437

            # lr = lr.astype(np.float32).transpose([0, 3, 1, 2])
            lr = lr.astype(np.float32).transpose([2, 0, 1])
            hr = hr.astype(np.float32).transpose([2, 0, 1])
            # lr = lr / np.max(lr)
            
            # hr = hr / np.max(hr)
            return lr, hr

    def __len__(self):
        with h5py.File(self.h5_file, 'r') as f:
            return len(f['lr'])