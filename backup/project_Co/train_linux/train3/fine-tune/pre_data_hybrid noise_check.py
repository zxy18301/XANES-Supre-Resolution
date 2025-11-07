# -*- coding: utf-8 -*-
"""
Created on Tue Aug  9 13:09:42 2022

@author: 93969
"""

import argparse
import glob
import h5py
import numpy as np
from PIL import Image
# from torchvision.transforms import transforms
from skimage import io

import os
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train3/train/')
import sys
# sys.path.append(os.getcwd())
# from utils import step_scan_gray

import glob
import matplotlib.pyplot as plt
import random
from fly_scan_new import fly_scan_new
# from fly_scan import fly_scan
from skimage.transform import resize
from tqdm import tqdm
from pystackreg import StackReg
from create_image_list import create_image_list
import random
# from prepare_fly_scan0_4_hybridnoise_consis import hybrid_noise



    
if __name__=='__main__':

    
    import h5py
    import random
    h5_fn = r'train_consis_2.h5'
    f = h5py.File(h5_fn, 'r')
    # idx_list = [68,520,301] #350
    idx = random.randint(0, len(f['hr'])-1)
    # for idx in idx_list:
    #     hr = np.array(f['hr'][str(idx)])
    #     lr = np.array(f['lr'][str(idx)])
    #     plt.figure()
    #     # plt.subplot(121)
    #     plt.imshow(hr)
    #     plt.title('hr')
    #     plt.axis('off')
    #     # plt.subplot(122)
    #     plt.figure()
    #     plt.imshow(lr)
    #     plt.title('lr')
    #     plt.axis('off')
    hr = np.array(f['hr'][str(idx)])
    lr = np.array(f['lr'][str(idx)])
    plt.figure()
    # plt.subplot(121)
    plt.imshow(hr)
    plt.title('hr')
    plt.axis('off')
    # plt.subplot(122)
    plt.figure()
    plt.imshow(lr)
    plt.title('lr')
    plt.axis('off')
    print(len(f['hr']))
    plt.show()
    print(hr.shape, lr.shape)
    f.close()
    print('done')

    # img = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/PolySphere_86_0.95_800_proj/PolySphere_86_0.95_800_proj_0003.tiff')
    # img = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_2_proj/cylinders_2_proj_0008.tiff')
    # prbs_int = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Autoencoder/compressed_data.tif')
    # prb = prbs_int[0]
    # lr_2, lr_8 = fly_scan_new(img, prb, 4)
    # lr_2 = NormalizeData(lr_2)
    # lr_8 = NormalizeData(lr_8)
    # plt.figure()
    # plt.imshow(lr_2)
    # # plt.axis('off')

    # lr_8 = add_poisson_noise_random_intensity(lr_8, lb=1000, hb=1500)
    # plt.figure()
    # plt.imshow(lr_8)
    # # plt.axis('off')
    # plt.show()

    # print(np.mean(lr_8))
    # print(np.std(lr_8))

