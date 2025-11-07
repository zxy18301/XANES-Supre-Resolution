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
print(os.getcwd())
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train')
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train4/fine-tune/')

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



    
if __name__=='__main__':
    
    

    import h5py

    h5_fn = r'train_consis_new.h5'
    # h5_fn = r'train_consis_2_1000.h5'
    if 'train' in h5_fn:
        consis = True
    else:
        consis = False
        
    f = h5py.File(h5_fn, 'r')
    idx = np.random.choice(len(f['hr']), 1)[0]
    # idx_list = [1,2,3] #350
    # idx = 10

    hr = np.array(f['hr'][str(idx)])
    lr = np.array(f['lr'][str(idx)])
    plt.figure()
    # plt.subplot(121)
    plt.imshow(hr)
    plt.title('hr')
    plt.axis('off')
    
    if not consis:
        plt.figure()
        plt.imshow(lr)
        plt.title('lr')
        plt.axis('off')
    else:
        for lr_ in lr:
            plt.figure()
            plt.imshow(lr_)
            plt.title('lr')
            plt.axis('off')
    print(len(f['hr']))
    f.close()
    plt.show()
