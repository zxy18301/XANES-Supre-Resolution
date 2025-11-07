# -*- coding: utf-8 -*-
"""
Created on Sun Apr 28 21:11:06 2024

@author: 93969
"""

import numpy as np
import pywt
import cv2
from skimage import io, filters
import matplotlib.pyplot as plt
import random

def add_poisson_noise_random_intensity(image):
    # Compute the mean of the input image
    # mean = np.mean(image)
    intensity = random.randint(3500, 5600)
    # Add Poisson noise to the image
    noisy_image = np.random.poisson(image * intensity) / intensity
    
    # Scale the image to have the same mean as the input image
    # noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

def add_Gaussian_random_intensity(image):
    import random
    sigma = random.uniform(0.03, 0.045)
    # sigma = 0.045
    noise = np.random.normal(0, sigma, image.shape)
    return noise

def hybrid_noise(image):
    Xp = add_poisson_noise_random_intensity(image)
    n_gaussian = add_Gaussian_random_intensity(image)
    # Y = Xp
    # Y = Xp + n_gaussian
    Y = Xp + Xp * n_gaussian
    # Y = np.clip(Y, 0, 1)
    return NormalizeData(Y)

def pp(img):
    plt.figure()
    plt.imshow(img)
    
def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')  # Prevents division by zero
    max_pixel = 1
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr




if __name__=='__main__':
    img = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model.tiff')
    img_ = img[60]
    img_ = NormalizeData(img_)
    gt = filters.gaussian(img_, sigma=0.8)
    gt = NormalizeData(gt)
    img_n = hybrid_noise(gt)
    
    x0, y0 = 43, 5
    x1, y1 = 69, 21
    
    # img_nsp = salt_and_pepper_noise(gt*255)
    
    pp(img_)
    pp(img_n)
    pp(gt)
    # pp(img_nsp)
    # pp(img_[y0: y1, x0: x1])
    # pp(img_n[y0: y1, x0: x1])
    # pp(gt[y0: y1, x0: x1])
    
    print(psnr(img_, gt))
    print(psnr(img_n, gt))
    
    # ic = io.imread(r'E:/Research_Data/XANES_ptycho/IC_normFe_tiffs_Steel_Hem_P2_stack.tiff')
    # maxx = [np.max(x) for x in ic]
    # plt.figure()
    # plt.plot(maxx)
