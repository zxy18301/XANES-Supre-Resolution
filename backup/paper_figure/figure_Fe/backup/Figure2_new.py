# -*- coding: utf-8 -*-
"""
Created on Tue Sep  3 02:51:31 2024

@author: 93969
"""

import os
from skimage import io
import numpy as np
import matplotlib.pyplot as plt
import h5py
import time
from scipy.ndimage import shift
import pandas as pd
from tqdm import tqdm
import time
from scipy.signal import savgol_filter
import cv2
import tomopy
from scipy import ndimage as nd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.signal import savgol_filter
from scipy.signal import medfilt2d
from copy import deepcopy
from numpy.polynomial.polynomial import polyfit, polyval


    
def get_slice(path_folder, slice_num, patch_corr=None):
    # path_folder = r'/media/karenchen-wiegart/One Touch1/pass_309703_3D_XANES/Mn/3DXANES_recon_Mn_folder'
    # slice_num = 500
    # patch_corr = [(291, 994), (275, 812), (252, 824)]
    # patch_corr = [10, 20, 30, 40]
    if patch_corr:
        # x10, x20, y10, y20 = [275, 812, 291, 994]
        x10, x20, y10, y20 = [0, 0, 0, 0]
        x1, x2, y1, y2 = patch_corr
        x1 += x10
        x2 += x10
        y1 += y10
        y2 += y10
    fn_list = os.listdir(path_folder)
    slice_3dxanes = []
    for fn in fn_list:
        temp = os.path.join(path_folder, fn)
        path_ = os.path.join(temp, f'{str(slice_num).zfill(4)}.tiff')
        # print(path_)
        img = io.imread(path_)
        # img_patch = img[275: 812, 291: 994]
        if patch_corr is None:
            img_patch = img[: , : ]
        else:
            img_patch = img[x1: x2, y1: y2]
        slice_3dxanes.append(img_patch)
    slice_3dxanes = np.array(slice_3dxanes)
    return slice_3dxanes
    
def avg_spec(xanes_3d, bs, x):
    idx = np.where(bs==x)
    spec_s = xanes_3d[:, idx[0], idx[1]]
    spec_avg = np.mean(spec_s, axis=1)

    return spec_avg

def avg_spec_4d(xanes4d, seg, x):
    idx = np.where(seg==x)
    spec_s = xanes4d[:, idx[0], idx[1], idx[2]]
    spec_avg = np.mean(spec_s, axis=1)
    return spec_avg

def filter_slice(slice_3dxanes, cut1=0.004, cut2=0.0015):
    filter_ = np.zeros(slice_3dxanes.shape[1:])
    for i in range(slice_3dxanes.shape[1]):
        for j in range(slice_3dxanes.shape[2]):
            
            # i, j = 359, 511
            
            
            spec = slice_3dxanes[:, i, j]
            spec_smoothed = savgol_filter(spec, 15, 1)
            
            # criterion1: max
            if np.max(spec) < cut1:
                continue
            
            # criterion1: peak
            s1 = np.mean(spec_smoothed[: 5])
            s2 = np.mean(spec_smoothed[70: 80])
            if s2 - s1 > cut2:
                filter_[i, j] = 1
            else:
                continue
    return filter_

def pp(img):
    plt.figure()
    plt.imshow(img)

def label_big_small(filter_, ratio=0.1):
    labeled_array, num_features = nd.label(filter_)
    # find max area and its label
    for i in range(1, num_features):
        if i==1:
            area_max = np.sum(labeled_array==i)
            idx_max = 0
        area1 = np.sum(labeled_array==i)
        if area1 > area_max:
            area_max = area1
            idx_max = i
        
    thre_area = np.sum(labeled_array==idx_max) * ratio
    big_small_mask = np.zeros(labeled_array.shape)
    for i in range(1, num_features):
        s = np.sum(labeled_array==i)
        if s < thre_area:
            big_small_mask[labeled_array==i] = 1
        else:
            big_small_mask[labeled_array==i] = 2
            
    return big_small_mask

def kmeans_big_small(img, filter_, n_clusters=3):
    # img = slice_3dxanes.copy()
    data = img.copy()
    # idx_filter = np.where(filter_==0)
    # data[:, idx_filter[0], idx_filter[1]] = 0
    # data[:, 400:, :] = 0
    
    # Reshape the data to be 2D where each row is a pixel and each column is a spectral measurement
    data_reshaped = np.reshape(data, (data.shape[0], -1)).T
    
    # It can be beneficial to normalize your data before clustering
    scaler = StandardScaler()
    data_reshaped = scaler.fit_transform(data_reshaped)
    
    # Select the number of clusters you want - in this case, we want three clusters
    # n_clusters = 3
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(data_reshaped)
    
    # Assign each pixel to a cluster
    cluster_assignments = kmeans.predict(data_reshaped)
    
    # Reshape the cluster assignments back to the original image shape
    cluster_assignments = np.reshape(cluster_assignments, (img.shape[1], img.shape[2]))
    
    return cluster_assignments

def kmeans_4d(img, filter_=None, n_clusters=3, prenorm=False):
    # img = slice_3dxanes.copy()
    data = img.copy()
    # if filter_ is not None:
    #     idx_filter = np.where(filter_==0)
    #     data[:, idx_filter[0], idx_filter[1], idx_filter[2]] = 0
        # data[:, 400:, :] = 0
    
    # Reshape the data to be 2D where each row is a pixel and each column is a spectral measurement
    data_reshaped = np.reshape(data, (data.shape[0], -1)).T
    
    # It can be beneficial to normalize your data before clustering
    if prenorm==False:
        scaler = StandardScaler()
        data_reshaped = scaler.fit_transform(data_reshaped)
        print('scaled')
    else:
        print('use pre normed data')
    
    
    # Select the number of clusters you want - in this case, we want three clusters
    # n_clusters = 3
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(data_reshaped)
    
    # Assign each pixel to a cluster
    cluster_assignments = kmeans.predict(data_reshaped)
    
    # Reshape the cluster assignments back to the original image shape
    cluster_assignments = np.reshape(cluster_assignments, (img.shape[1], img.shape[2], img.shape[3]))
    
    return cluster_assignments

def rm_abnormal(img):
    tmp = img.copy()
    tmp[np.isnan(tmp)] = 0
    tmp[np.isinf(tmp)] = 0
    tmp[tmp < 0] = 0

    return tmp

def img_smooth(img, kernal_size, axis=0):
    s = img.shape
    if len(s) == 2:
        img_stack = img.reshape(1, s[0], s[1])
    else:
        img_stack = img.copy()

    if axis == 0:
        for i in range(img_stack.shape[0]):
            img_stack[i] = medfilt2d(img_stack[i], kernal_size)
    elif axis == 1:
        for i in range(img_stack.shape[1]):
            img_stack[:, i] = medfilt2d(img_stack[:,i], kernal_size)
    elif axis == 2:
        for i in range(img_stack.shape[2]):
            img_stack[:, :, i] = medfilt2d(img_stack[:,:, i], kernal_size)
    return img_stack

def find_nearest(data, value):
    data = np.array(data)
    return np.abs(data - value).argmin()

def normalize_2D_xanes2(img_stack, xanes_eng, pre_edge, post_edge, pre_edge_only_flag=0):
    pre_s, pre_e = pre_edge
    post_s, post_e = post_edge
    s = img_stack.shape
    xs_pre, xe_pre = find_nearest(xanes_eng, pre_s), find_nearest(xanes_eng, pre_e)
    xs_post, xe_post = find_nearest(xanes_eng, post_s), find_nearest(xanes_eng, post_e)

    xe_pre = max(xs_pre+1, xe_pre)
    xe_post = max(xs_post+1, xe_post)
    img_pre_mean = np.mean(img_stack[xs_pre:xe_pre], axis=0)

    img_post_mean = np.mean(img_stack[xs_post:xe_post], axis=0)
    # img_post_mean = np.squeeze(img_smooth(img_post_mean, 5))
    img_post_flat = np.sort(img_post_mean.flatten())
    img_post_flat = img_post_flat[img_post_flat > 0]
    n_post = len(img_post_flat)
    thresh_post = img_post_flat[int(n_post * 0.8)]
    index_zero = img_post_mean < thresh_post
    num_non_zero = np.sum(np.sum(1 - np.array(index_zero, dtype=int), axis=0), axis=0)
    index_zero = np.repeat(index_zero.reshape([1, s[1], s[2]]), s[0], axis=0)

    img = deepcopy(img_stack)
    img[index_zero] = 0

    x = xanes_eng
    y = np.sum(np.sum(img, axis=1), axis=1)/num_non_zero
    x1 = x[xs_pre: xe_pre]
    y1 = y[xs_pre: xe_pre]
    coef1 = polyfit(x1, y1, 1)
    x1_mean = np.mean(x1)

    x2 = x[xs_post: xe_post]
    y2 = y[xs_post: xe_post]
    coef2 = polyfit(x2, y2, 1)
    coef2 = coef2 - coef1
    x2_mean = np.mean(x2)

    img_norm = deepcopy(img_stack)
    for i in range(s[0]):
        img_norm[i] = img_norm[i] - (coef1[1] * (x[i]-x1_mean) + img_pre_mean)
    img_pre_mean = np.mean(img_norm[xs_pre:xe_pre], axis=0)
    img_post_mean = np.mean(img_norm[xs_post:xe_post], axis=0)
    # img_post_mean = np.squeeze(img_smooth(img_post_mean, 5))
    if not pre_edge_only_flag: # normalizing pre-edge only
        for i in range(s[0]):
            tmp  = coef2[1] * (x[i]-x2_mean) + img_post_mean - img_pre_mean
            tmp[tmp <= 0] = 1e6
            img_norm[i] = img_norm[i] / tmp

    img_thickness = img_post_mean - img_pre_mean
    img_thickness[img_thickness<0] = 0
    img_norm = rm_abnormal(img_norm)
    return img_norm, img_thickness

from scipy.signal import medfilt
import numpy as np
import matplotlib.pyplot as plt
# import scipy
# from pyxas.lsq_fit import *
from scipy.interpolate import InterpolatedUnivariateSpline, interp1d, UnivariateSpline
from copy import deepcopy
from numpy.polynomial.polynomial import polyfit, polyval
# from pyxas.image_util import rm_abnormal, bin_ndarray, img_smooth
from scipy.optimize import nnls, lsq_linear
# from tqdm import trange, tqdm
# from multiprocessing import Pool, cpu_count
from functools import partial
# import xraylib



def find_nearest(data, value):
    data = np.array(data)
    return np.abs(data - value).argmin()

def fit_curve(x_raw, y_raw, x_fit, deg=0):
    coef1 = polyfit(x_raw, y_raw, deg)
    y_fit = polyval(x_fit, coef1)
    return y_fit

def normalize_1D_xanes(xanes_spec, xanes_eng, pre_edge, post_edge, deg=0):
    
    #
    # xanes_spec = xanes_70[:, 68, 120]
    # xaens_eng = xanes_eng
    # pre_edge = [9.4, 9.64]
    # post_edge = [9.7, 9.8]
    
    #
    pre_s, pre_e = pre_edge
    post_s, post_e = post_edge
    x_eng = xanes_eng
    xanes_spec_fit = deepcopy(xanes_spec)
    xs, xe = find_nearest(x_eng, pre_s), find_nearest(x_eng, pre_e)
    pre_eng = x_eng[xs:xe]
    pre_spec = xanes_spec[xs:xe]
    # print(f'{pre_spec.shape}')
    if len(pre_eng) > 1:
        y_pre_fit = fit_curve(pre_eng, pre_spec, x_eng, deg=deg)
        xanes_spec_tmp = xanes_spec - y_pre_fit
        pre_fit_flag = True
    elif len(pre_eng) <= 1:
        y_pre_fit = np.ones(x_eng.shape) * xanes_spec[xs]
        xanes_spec_tmp = xanes_spec - y_pre_fit
        pre_fit_flag = True
    else:
        print('invalid pre-edge assignment')

    # fit post-edge
    xs, xe = find_nearest(x_eng, post_s), find_nearest(x_eng, post_e)
    post_eng = x_eng[xs:xe]
    post_spec = xanes_spec_tmp[xs:xe]
    if len(post_eng) > 1:
        y_post_fit = fit_curve(post_eng, post_spec, x_eng, deg=deg)
        post_fit_flag = True
    elif len(post_eng) <= 1:
        y_post_fit = np.ones(x_eng.shape) * xanes_spec_tmp[xs]
        post_fit_flag = True
    else:
        print('invalid pre-edge assignment')

    if pre_fit_flag and post_fit_flag:
        xanes_spec_fit = xanes_spec_tmp * 1.0 / y_post_fit
        xanes_spec_fit[np.isnan(xanes_spec_fit)] = 0
        xanes_spec_fit[np.isinf(xanes_spec_fit)] = 0

    return xanes_spec_fit, y_pre_fit, y_post_fit

def xanes_norm(spec):
    spec = spec[1:]
    spec = [np.float32(x) for x in spec]
    spec = np.array(spec)
    spec = savgol_filter(spec, 5, 1)
    spec = np.resize(spec, (spec.shape[0], 1, 1))

    
    # img_stack = io.imread(r'/media/karenchen-wiegart/One Touch/pass_309703_3D_XANES/Zn/400_slice_align.tiff')
    img_stack = spec.copy()
    xanes_eng = pd.read_csv('/media/karenchen-wiegart/One Touch/pass_309703_3D_XANES/Zn/Zn_eng_list_3.txt', header=None)
    xanes_eng = np.array(np.squeeze(xanes_eng))
    pre_edge = [9.53, 9.63]
    post_edge = [9.72, 9.8]
    pre_edge_only_flag = 0
    
    img_norm, _ = normalize_2D_xanes2(img_stack, xanes_eng, pre_edge, post_edge, pre_edge_only_flag=0)
    return img_norm

def norm_2spec(HNP_lr, HNP):
    HNP_lr_norm, _, __ = normalize_1D_xanes(HNP_lr, xanes_eng, [7.093, 7.102], [7.150, 7.173])
    HNP_norm, _, __ = normalize_1D_xanes(HNP, xanes_eng, [7.093, 7.102], [7.150, 7.173])
    
    return HNP_lr_norm, HNP_norm

def norm_spec(HNP):
    HNP_norm, _, __ = normalize_1D_xanes(HNP, xanes_eng, [7.093, 7.102], [7.150, 7.173])
    return HNP_norm

if __name__=='__main__':
    d = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/hr_SNP_flat.csv', sep=',', index_col=None)
    eng = d['Data_x']
    eng = np.array(eng)
    spec1 = d['StainlessSteelNP_y']; spec1 = np.array(spec1)
    
    
    d = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/hr_HNP.csv', sep=',', index_col=None)
    eng = d['Data_x']
    eng = np.array(eng)
    spec2 = d['Hematite_NP_y']; spec2 = np.array(spec2)
    spec1_norm, spec2_norm = norm_2spec(spec1, spec2)
    
    plt.figure(figsize=(8, 6))
    plt.plot(eng, spec1_norm, color='m', linewidth=4, linestyle='-')
    plt.plot(eng, spec2_norm, color='c', linewidth=4, linestyle='-')
    # plt.title('XANES Spectrum', fontsize=16, fontweight='bold')
    plt.xlabel('Energy', fontsize=20, fontweight='bold')
    plt.ylabel('Normed Fluorescence Intensity', fontsize=20, fontweight='bold')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.xticks(fontweight='bold', fontsize=16)
    plt.yticks([], fontweight='bold')
    
    # plt.figure()
    # plt.plot(eng, spec1_norm)
    # plt.plot(eng, spec2_norm)