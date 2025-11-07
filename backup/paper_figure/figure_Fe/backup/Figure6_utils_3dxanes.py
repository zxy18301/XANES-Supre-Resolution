#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun  2 18:20:23 2023

@author: karenchen-wiegart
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

    
    
    
    
    
    
    
    # xanes_eng
    x20, y20 = 220, 360
    x10, y10 = x20//4, y20//4
    
    plt.figure()
    plt.plot(xanes_eng, img1[:, y10, x10], color='b')
    # plt.figure()
    plt.plot(xanes_eng, img2[:, y20, x20], color='r')
    
    spec1 = img1[:, y10, x10]
    spec2 = img2[:, y20, x20]
    
    spec1_norm, _, __ = normalize_1D_xanes(spec1, xanes_eng, [7.093, 7.102], [7.160, 7.173])
    # spec1_norm, _, __ = normalize_1D_xanes(spec1, xanes_eng, [7.0, 7.1], [7.15, 7.2])
    spec2_norm, _, __ = normalize_1D_xanes(spec2, xanes_eng, [7.093, 7.102], [7.160, 7.173])
    
    plt.figure()
    plt.plot(xanes_eng, spec1_norm)
    plt.plot(xanes_eng, spec2_norm)
    
    # region
    
    stop = 65
    x10, y10 = 45, 90
    x11, y11 = 58, 98
    
    x20, y20 = x10*4, y10*4
    x21, y21 = x11*4, y11*4
    

    spec1 = np.mean(img1[:stop, y10: y11, x10: x11], axis=1)
    spec1 = np.mean(spec1, axis=1)

    spec2 = img2[:stop, y20: y21, x20: x21]
    spec2 = np.mean(spec2, axis=1)
    spec2 = np.mean(spec2, axis=1)
    
    
    plt.figure()
    plt.plot(xanes_eng[:stop], spec1, color='b')
    # plt.figure()
    plt.plot(xanes_eng[:stop], spec2, color='r')
    

    
    spec1_norm, _, __ = normalize_1D_xanes(spec1, xanes_eng, [7.093, 7.102], [7.150, 7.173])
    # spec1_norm, _, __ = normalize_1D_xanes(spec1, xanes_eng, [7.0, 7.1], [7.15, 7.2])
    spec2_norm, _, __ = normalize_1D_xanes(spec2, xanes_eng, [7.093, 7.102], [7.150, 7.173])
    
    plt.figure()
    plt.plot(xanes_eng, spec1_norm)
    plt.plot(xanes_eng, spec2_norm)
    

# In[2]

# Read the CSV file with adjusted headers
d = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/hr_HNP.csv', sep=',', index_col=None)

# Now you can access 'Data_x' correctly
eng = d['Data_x']
eng = np.array(eng)
HNP = d['Hematite_NP_y']; HNP = np.array(HNP)
Data_y = d['Data_y']; Data_y = np.array(Data_y)
Fit_y = d['Fit_y']; Fit_y = np.array(Fit_y)

xanes_eng = eng.copy() / 1000

# plt.figure()
# plt.plot(eng, HNP)
# plt.plot(eng, Data_y)
# plt.plot(eng, Fit_y)

# LR
d_lr = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/lr_HNP.csv', sep=',', index_col=None)

eng_lr = d_lr['Data_x']
eng_lr = np.array(eng_lr)
HNP_lr = d_lr['Hematite_NP_y']; HNP_lr = np.array(HNP_lr)
Data_y_lr = d_lr['Data_y']; Data_y_lr = np.array(Data_y_lr)
Fit_y_lr = d_lr['Fit_y']; Fit_y_lr = np.array(Fit_y_lr)



# plt.figure()
# plt.plot(eng_lr, HNP_lr)
# plt.plot(eng_lr, Data_y_lr)
# plt.plot(eng_lr, Fit_y_lr)

# Compare the ref

# HNP_lr_norm, _, __ = normalize_1D_xanes(HNP_lr, xanes_eng, [7.093, 7.102], [7.150, 7.173])
HNP_norm, _, __ = normalize_1D_xanes(HNP, xanes_eng, [7.093, 7.102], [7.150, 7.173])

# plt.figure()
# plt.plot(eng, HNP_norm)
# plt.plot(eng, HNP_lr_norm)


# Data
x = 0.4
Data_y_lr_norm, Data_y_norm = norm_2spec(Data_y_lr, Data_y)
plt.figure()
plt.plot(eng, Data_y_norm-2*x)
plt.plot(eng, Data_y_lr_norm-x)
plt.plot(eng, HNP_norm)


# Assuming eng, Data_y_norm, Data_y_lr_norm, HNP_norm, and x are already defined
plt.figure(figsize=(4, 6))  # Increase the figure size for better clarity

# Plot the data with different colors and line styles
plt.plot(eng, Data_y_norm - 2 * x, label='enhanced XRF', color='blue', linestyle='-', linewidth=2)
plt.plot(eng, Data_y_lr_norm - x, label='XRF', color='green', linestyle='-', linewidth=2)
plt.plot(eng, HNP_norm, label='Ref', color='red', linestyle='-', linewidth=2)

# Add axis labels and a title
plt.xlabel('Energy (eV)', fontsize=18, fontweight='bold')
plt.ylabel('Normalized Fluorescence Intensity', fontsize=18, fontweight='bold')
# plt.title('Comparison of Normalized XANES Spectra', fontsize=16, fontweight='bold')

# Add a legend to distinguish between the plots
# plt.legend(fontsize=12)
plt.yticks([])
plt.xticks(fontsize=12, fontweight='bold')

# Add a grid to the plot
plt.grid(True, which='both', linestyle='--', linewidth=0.5)

# Save the figure with high resolution
# plt.savefig('XANES_Spectra_Comparison.png', dpi=300, bbox_inches='tight')

# Display the plot
plt.show()
    
    
# In[2]

d = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/hr_SNP_flat.csv', sep=',', index_col=None)

# Now you can access 'Data_x' correctly
eng = d['Data_x']
eng = np.array(eng)
HNP = d['StainlessSteelNP_y']; HNP = np.array(HNP)
Data_y = d['Data_y']; Data_y = np.array(Data_y)
Fit_y = d['Fit_y']; Fit_y = np.array(Fit_y)

xanes_eng = eng / 1000
# plt.figure()
# plt.plot(eng, HNP)
# plt.plot(eng, Data_y)
# plt.plot(eng, Fit_y)


# LR
d_lr = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/lr_SNP_flat.csv', sep=',', index_col=None)

eng_lr = d_lr['Data_x']
eng_lr = np.array(eng_lr)
HNP_lr = d_lr['Hematite_NP_y']; HNP_lr = np.array(HNP_lr)
Data_y_lr = d_lr['Data_y']; Data_y_lr = np.array(Data_y_lr)
Fit_y_lr = d_lr['Fit_y']; Fit_y_lr = np.array(Fit_y_lr)



# plt.figure()
# plt.plot(eng_lr, HNP_lr)
# plt.plot(eng_lr, Data_y_lr)
# plt.plot(eng_lr, Fit_y_lr)
    
# Compare

HNP_lr_norm, _, __ = normalize_1D_xanes(HNP_lr, xanes_eng, [7.093, 7.102], [7.150, 7.173])
HNP_norm, _, __ = normalize_1D_xanes(HNP, xanes_eng, [7.093, 7.102], [7.150, 7.173])

# plt.figure()
# plt.plot(eng, HNP_norm)
# plt.plot(eng, HNP_lr_norm)


# Data
x = 0.4
Data_y_lr_norm, Data_y_norm = norm_2spec(Data_y_lr, Data_y)
# Data_y_lr_norm, Data_y_norm = norm_2spec(HNP_lr, Data_y)
# plt.figure()
# plt.plot(eng, Data_y_norm-2*x)
# plt.plot(eng, Data_y_lr_norm-x)
# plt.plot(eng, HNP_norm)


# Assuming eng, Data_y_norm, Data_y_lr_norm, HNP_norm, and x are already defined
plt.figure(figsize=(4, 6))  # Increase the figure size for better clarity

# Plot the data with different colors and line styles
plt.plot(eng, Data_y_norm - 2 * x, label='enhanced XRF', color='blue', linestyle='-', linewidth=2)
plt.plot(eng, Data_y_lr_norm - x, label='XRF', color='green', linestyle='-', linewidth=2)
plt.plot(eng, HNP_norm, label='Ref', color='red', linestyle='-', linewidth=2)

# Add axis labels and a title
plt.xlabel('Energy (eV)', fontsize=18, fontweight='bold')
plt.ylabel('Normalized Fluorescence Intensity', fontsize=18, fontweight='bold')
# plt.title('Comparison of Normalized XANES Spectra', fontsize=16, fontweight='bold')

# Add a legend to distinguish between the plots
# plt.legend(fontsize=12)
plt.yticks([])
plt.xticks(fontsize=12, fontweight='bold')

# Add a grid to the plot
plt.grid(True, which='both', linestyle='--', linewidth=0.5)

# Save the figure with high resolution
# plt.savefig('XANES_Spectra_Comparison.png', dpi=300, bbox_inches='tight')

# Display the plot
plt.show()

# In[4]

'''
PCC for similarity between two spectra
'''
import numpy as np

def pearson_correlation(spec1, spec2):
    # Ensure the inputs are numpy arrays
    spec1 = np.array(spec1)
    spec2 = np.array(spec2)
    
    # Check if the spectra have the same length
    if spec1.shape != spec2.shape:
        raise ValueError("Spectra must have the same length to compute Pearson correlation.")
    
    # Compute Pearson correlation coefficient
    spec1_mean = np.mean(spec1)
    spec2_mean = np.mean(spec2)
    
    numerator = np.sum((spec1 - spec1_mean) * (spec2 - spec2_mean))
    denominator = np.sqrt(np.sum((spec1 - spec1_mean) ** 2) * np.sum((spec2 - spec2_mean) ** 2))
    
    if denominator == 0:
        raise ValueError("Division by zero in correlation calculation. Check if one or both spectra have no variation.")
    
    return numerator / denominator

# Example usage (spec1 and spec2 should be 1D arrays with the same length)
# Example spectra
spec1 = [1, 2, 3, 4, 5]
spec2 = [5, 4, 3, 2, 1]

q = pearson_correlation(Data_y_lr_norm, Data_y_norm)
q = pearson_correlation(Data_y_lr_norm, Data_y_norm)


# In[5]
'''
2 channle image
'''
from fly_scan_new import fly_scan_new
image = io.imread(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/chemical_map_hr.tiff')
image = image.transpose([1, 2, 0])
image = image / np.max(image)
rgb_image = np.zeros((image.shape[0], image.shape[1], 3))
rgb_image[:, :, 1] = image[:, :, 0]  # Red channel
rgb_image[:, :, 2] = image[:, :, 1]*15  # Green channel

plt.figure(figsize=(5, 5))
plt.imshow(rgb_image)
# plt.title('Combined Channels as RGB')
plt.axis('off')
plt.show()

ch1 = image[0]
ch2 = image[1]

prbs_int = io.imread(r'E:/Research_Data/XANES_ptycho/recon_prb_2x_crop_norm_left90_32x32.tif')
prb = prbs_int[62]
hr, ch1_lr = fly_scan_new(ch1, prb, 4)
hr, ch2_lr = fly_scan_new(ch2, prb, 4)
plt.figure()
plt.imshow(ch1_lr)
plt.figure()
plt.imshow(ch2_lr)

image = np.stack((ch1_lr, ch2_lr))
q = io.imread(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/chemical_map_lr.tiff')
plt.imshow(q[1])
plt.imshow(image[1])

# In[6]
import matplotlib.patches as patches
lr = io.imread(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/Fe_2DXANES_Model.tiff')
hr = io.imread(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/Fe_2DXANES_Model_enhanced_hybrid_noise_reNorm_49.tiff')


# LR
fig, ax1 = plt.subplots()
ax1.imshow(lr[70], cmap='gray')
ax1.axis('off')

x0, y0 = 24, 42
x1, y1 = 56, 74
rect_lr1 = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2, edgecolor='r', facecolor='none', linestyle='--')
ax1.add_patch(rect_lr1)

x0, y0 = 14, 54
x1, y1 = 36, 76
rect_lr2 = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2, edgecolor='b', facecolor='none', linestyle='--')
ax1.add_patch(rect_lr2)

# HR
plt.figure()
plt.imshow(hr[70], cmap='gray')
plt.axis('off')

# center
x0, y0 = 24, 42
x1, y1 = 56, 74

scale = 4
xx0, yy0 = x0*scale, y0*scale
xx1, yy1 = x1*scale, y1*scale

plt.figure()
plt.imshow(lr[70, y0: y1, x0: x1], cmap='gray')
plt.axis('off')

plt.figure()
plt.imshow(hr[70, yy0: yy1, xx0: xx1], cmap='gray')
plt.axis('off')

# wing
x0, y0 = 14, 54
x1, y1 = 36, 76

scale = 4
xx0, yy0 = x0*scale, y0*scale
xx1, yy1 = x1*scale, y1*scale

plt.figure()
plt.imshow(lr[70, y0: y1, x0: x1], cmap='gray')
plt.axis('off')

plt.figure()
plt.imshow(hr[70, yy0: yy1, xx0: xx1], cmap='gray')
plt.axis('off')


