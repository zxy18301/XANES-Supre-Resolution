# -*- coding: utf-8 -*-
"""
Created on Wed Jan 17 10:30:15 2024

@author: 93969
"""

import numpy as np
import matplotlib.pyplot as plt
# import simulate_zp as szp
from skimage import io
import sys
import os
import pathlib
from PIL import Image
# from fly_scan import fly_scan
# import cv2
# from pystackreg import StackReg
import random
import glob
from pathlib import Path
import os
from skimage import io


def create_image_list(path_d1, path_d2, n1=4000, n2=30000):


    # path_d1 = r'D:\Research_data\Image'
    # path_d2 = r'E:\Research_Data\256_ObjectCategories'
    image_list = []
    temp1 = glob.glob(f'{path_d1}\*')
    image_list1 = random.choices(temp1, k=np.int32(n1))
    temp2 = glob.glob(f'{path_d2}\*\*.jpg')
    image_list2 = random.choices(temp2, k=np.int32(n2))
    image_list = image_list1 + image_list2
    
    return image_list



def create_image_list2(list_path, num):
    '''
    path is the list of the folders containing images
    n is the number of images chose for each folder correspondingly
    '''

    # path_d1 = r'D:\Research_data\Image'
    # path_d2 = r'E:\Research_Data\256_ObjectCategories'
    image_list = []
    
    for p, n in zip(list_path, num):
        temp1 = glob.glob(f'{p}\*')
        image_list1 = random.choices(temp1, k=np.int32(n))
        image_list.append(image_list1)
    
    # temp2 = glob.glob(f'{path_d2}\*\*.jpg')
    # image_list2 = random.choices(temp2, k=np.int32(n2))
    # image_list = image_list1 + image_list2
    
    return image_list


def save_tiff_to_folder(fn):
    fn = Path(fn)
    
    img = io.imread(fn)
    folder2save = os.path.join(fn.parent, fn.stem)
    if not os.path.exists(folder2save):
        os.mkdir(folder2save)
    for i in range(img.shape[0]):
        temp = img[i]
        fn2save = os.path.join(folder2save, rf'{fn.stem}_{str(i).zfill(4)}.tiff')
        io.imsave(fn2save, np.float32(temp))
        
        
        
        
if __name__=='__main__':
    # from glob import glob
    # fn_list = glob(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/*.tiff')
    # for fn in fn_list:
    #     save_tiff_to_folder(fn)
    # path = '/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_2_proj.tiff'
    # path = Path(path)
    # print(path.parent)
    # print(path.stem)
    # folder2save = os.path.join(path.parent, path.stem)
    # print(folder2save)

    fn = 'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/fine-tune2/aligned_pha_crop2_bkgcorr_sub.tiff'
    save_tiff_to_folder(fn)