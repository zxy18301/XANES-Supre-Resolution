#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 10 19:46:16 2022

@author: xiaoyin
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
from skimage.transform import resize
from pystackreg import StackReg




# fly scan

def fly_scan_new(img, prb_int, step):
    
    nx, ny = np.shape(img)
    nx_prb,ny_prb = np.shape(prb_int)
    
    len_nx = nx - nx_prb - (step - 1) # calculate the total length that can be scanned
    len_ny = ny - (nx_prb - 1)
    xrf_nx = len_nx // step
    xrf_ny = len_ny // step

    lx = nx - ((xrf_nx * step) + (step - 1) + nx_prb) # length to crop 
    ly = ny - (xrf_ny - 1) * step  - nx_prb # length to crop
    
    img_r = img[0:nx-lx, 0:ny-ly] # crop the region that hasn't been scanned
    
    # sx, sy = 33 - 2, 32 - 2 # for 64x64 probe
    # sx, sy = np.int32((prb_int.shape[0] + step - 1) // 2) - 2, np.int32(prb_int.shape[0] // 2) - 2 # for 64x64 probe
    sx, sy = np.int32((prb_int.shape[0] + step - 1) // 2) - 2, np.int32(prb_int.shape[0] // 2) - 2 # for 32x32 probe
    xrf_crop = img[0+sx: xrf_nx*step+sx, 0+sy: xrf_ny*step+sy]
    
    # xrf_nx = np.int32(np.floor((nx - nx_prb) / step))
    # xrf_ny = np.int32(np.floor((ny - ny_prb) / step))
    xrf_fly_r = np.zeros((xrf_nx,xrf_ny))
    
    
    for ii in range(xrf_nx):
        for jj in range(xrf_ny):
            
            ix_s = np.int32(step * ii) 
            iy_s = np.int32(step * jj)
            for kk in range(step):
                if kk == 0:
                    tmp_r = img_r[ix_s+kk:ix_s+kk+nx_prb,iy_s:iy_s+ny_prb] * prb_int
                    
                else:
                    tmp_r += img_r[ix_s+kk:ix_s+kk+nx_prb,iy_s:iy_s+ny_prb] * prb_int
        
            xrf_fly_r[ii,jj] = np.sum(tmp_r) / step
        
    
    # xrf_fly = ((np.fliplr(xrf_fly_r)/np.max(xrf_fly_r)) * 256)
    return xrf_crop, xrf_fly_r


    
    
# def align_hr_lr(hr, lr):
#     lr_reg = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
#     sr = StackReg(StackReg.TRANSLATION)
#     hr = sr.register_transform(lr_reg, hr)    
#     return hr, lr

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

'''
Begin
'''
# Get prb function -- prb_int
if __name__=='__main__':
    prb_int = io.imread(r'E:/Research_Data/XANES_ptycho/recon_prb_2x_crop_norm_left90.tif')[0]
    c = prb_int.shape[0] // 2
    x = 16
    prb_int = prb_int[c-x: c+x, c-x: c+x]
    io.imsave(r'E:/Research_Data/XANES_ptycho/recon_prb_2x_crop_norm_left90_p0_32x32.tif', np.float32(prb_int))
    plt.figure()
    plt.imshow(prb_int)
    
    # hr = Image.open(r'D:/Research_data/RCAN_HXN/Natural_images_norm_scale2_8/Image_eval/3722.png').convert('L') # 2880 800
    hr = Image.open(r'D:/Research_data/DIV2K_train_HR/0100.png').convert('L')
    hr = np.array(hr)
    # prb_int = io.imread(r'D:/Research_data/RCAN_parallel_addition/natural_image/recon_202978_t1_mode_probe_ave_int_21x21_7dot5nm_norm.tiff')
    scale = 4
    
    lr, hr_crop = fly_scan_new(hr, prb_int, scale)
    
    plt.figure()
    plt.imshow(lr)
    plt.axis('off')
    
    plt.figure()
    plt.imshow(hr_crop)
    plt.axis('off')
    
    
    # plt.figure()
    # plt.imshow(xrf_fly_r)
    # plt.axis('off')
    
    # plt.figure()
    # plt.imshow(img_crop)
    # plt.axis('off')
    
    img = io.imread(r'E:/Research_Data/256_ObjectCategories/154.palm-tree/154_0024.jpg', as_gray=True)
    lr, hr_crop = fly_scan_new(img, prb_int, 4)
    

    
    

    
    
            
    
