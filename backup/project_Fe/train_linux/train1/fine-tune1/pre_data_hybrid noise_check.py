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

'''
functions
'''
def pystack_align(lr_8, lr_2):
    '''
    ref, mov
    '''
    lr_8_up = resize(lr_8, (lr_2.shape[0], lr_2.shape[1]), mode='reflect', anti_aliasing=True)
    sr = StackReg(StackReg.TRANSLATION)
    # sr = StackReg(StackReg.RIGID_BODY)
    out_aff = sr.register_transform(lr_8_up, lr_2)
    
    return out_aff
    
def calculate_gray_mean_std(folder_path):
    # Initialize accumulators
    num_images = 0
    mean_acc = 0
    std_acc = 0

    # Iterate over images in the folder
    for filename in os.listdir(folder_path):
        image_path = os.path.join(folder_path, filename)
        # Load the RGB image
        # rgb_image = cv2.imread(image_path)
        # Convert to grayscale
        gray_image = Image.open(image_path).convert('L')
        gray_image = NormalizeData(gray_image)

        # Accumulate sum of pixel values for mean calculation
        mean_acc += np.mean(gray_image)
        # Accumulate sum of squared differences for std calculation
        std_acc += np.mean((gray_image - np.mean(gray_image)) ** 2)

        num_images += 1

    # Calculate mean and standard deviation
    mean = mean_acc / num_images
    std = np.sqrt(std_acc / num_images)

    return mean, std

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

# Check the image pairs in h5 file
def random_crop(lr, hr, size, scale):
    lr_left = random.randint(0, lr.shape[1] - size - 1)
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

def random_crop_list(lr_list, hr, size, scale):
    lr_list = np.array(lr_list)
    lr = lr_list[0]
    lr_left = random.randint(0, lr.shape[1] - size - 1)
    # lr_left = 0
    lr_right = lr_left + size
    lr_top = random.randint(0, lr.shape[0] - size - 1)
    # lr_top = 0
    lr_bottom = lr_top + size
    hr_left = lr_left * scale
    hr_right = lr_right * scale
    hr_top = lr_top * scale
    hr_bottom = lr_bottom * scale
    lr_list = lr_list[:, lr_top:lr_bottom, lr_left:lr_right]
    hr = hr[hr_top:hr_bottom, hr_left:hr_right]
    return lr_list, hr

def add_poisson_noise(image, intensity):
    # Compute the mean of the input image
    mean = np.mean(image)
    noisy_image = np.random.poisson(image * intensity) / intensity
    noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

def add_poisson_noise_random_intensity(image, lb=1000, hb=1500):
    # Compute the mean of the input image
    # mean = np.mean(image)
    # intensity = random.randint(3500, 5600)
    # lb = np.int32(np.sqrt(lb))
    # hb = np.int32(np.sqrt(hb))
    intensity = random.randint(lb, hb)
    # intensity = random.randint(100, 200)
    # Add Poisson noise to the image
    noisy_image = np.random.poisson(image * intensity) / intensity
    
    # Scale the image to have the same mean as the input image
    # noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

def add_Gaussian_random_intensity(image):
    import random
    sigma = np.round(random.uniform(0.02, 0.04), 4)
    # sigma = 0.04
    noise = np.random.normal(0, sigma, image.shape)
    return noise

def hybrid_noise(image):
    Xp = add_poisson_noise_random_intensity(image)
    n_gaussian = add_Gaussian_random_intensity(image)
    Y = Xp + n_gaussian
    Y = np.clip(Y, 0, 1)
    return Y

def crop_images_to_multiples(lr_img, hr_img, up_scale=4, size_multi=16):
    # Calculate the LR image's new dimensions
    lr_height, lr_width = lr_img.shape[-2], lr_img.shape[-1]
    new_lr_height = (lr_height // size_multi) * size_multi
    new_lr_width = (lr_width // size_multi) * size_multi

    # Calculate the corresponding HR image's new dimensions
    new_hr_height = new_lr_height * up_scale
    new_hr_width = new_lr_width * up_scale

    # Crop the LR image
    cropped_lr_img = lr_img[..., :new_lr_height, :new_lr_width]

    # Crop the HR image
    cropped_hr_img = hr_img[..., :new_hr_height, :new_hr_width]

    return cropped_lr_img, cropped_hr_img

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

def create_image_list_all(list_path):
    '''
    path is the list of the folders containing images
    n is the number of images chose for each folder correspondingly
    '''

    # path_d1 = r'D:\Research_data\Image'
    # path_d2 = r'E:\Research_Data\256_ObjectCategories'
    image_list = []
    
    for p in list_path:
        # temp1 = glob.glob(f'{p}\*')
        image_list1 = glob.glob(f'{p}/*')
        image_list.append(image_list1)
    
    # temp2 = glob.glob(f'{path_d2}\*\*.jpg')
    # image_list2 = random.choices(temp2, k=np.int32(n2))
    # image_list = image_list1 + image_list2
    
    image_list = [n for x in image_list for n in x]
    
    
    return image_list

def create_image_list_all_split(list_path, ratio=0.9, cutoff=0.5, weights=None):
    '''
    list_path is the list of the folders containing images
    ratio is the ratio to split the image list into two lists

    ratio = 0.9 means 90% of the images are used for training and 10% for evaluation
    cutoff is the ratio to rescale the whole lens of the image list
    weights is the ratio to rescale the number of images in each folder
    '''
    image_list = []
    
    for i, p in enumerate(list_path):
        
        image_list1 = glob.glob(f'{p}/*')
        if weights is not None:
            k=int(weights[i] * len(image_list1))
            image_list1 = random.choices(image_list1, k=k)
            print(i, k)
        image_list.extend(image_list1)
    
    
    split_index = int(len(image_list) * ratio)
    random.shuffle(image_list)
    image_list_train = image_list[:split_index]
    image_list_eval = image_list[split_index:]
    
    if cutoff:
        image_list_train = image_list_train[:int(len(image_list_train)*cutoff)]
        image_list_eval = image_list_eval[:int(len(image_list_eval)*cutoff)]

    print(len(image_list_train), len(image_list_eval))
    return image_list_train, image_list_eval

def determin_random_num(image, patch_size=64, stride=32):
    a0 = (image.shape[0] - patch_size) // stride + 1
    a1 = (image.shape[1] - patch_size) // stride + 2
    
    res = a0*a1
    if res > 40:
        res = 10
    # print(image.shape[0], patch_size, stride)
    
    return res

def random_horizontal_flip_list(lr_list, hr):
    if random.random() < 0.5:
        lr_list = lr_list[:, :, ::-1].copy()
        hr = hr[:, ::-1].copy()
    return lr_list, hr


def random_vertical_flip_list(lr_list, hr):
    if random.random() < 0.5:
        lr_list = lr_list[:, ::-1, :].copy()
        hr = hr[::-1, :].copy()
    return lr_list, hr


def random_rotate_90_list(lr_list, hr):
    lr_list_output = []
    if random.random() < 0.5:
        for i, lr in enumerate(lr_list):
            lr_ = np.rot90(lr, k=-1).copy()
            lr_list_output.append(lr_)
        hr = np.rot90(hr, k=-1).copy()
        
        return np.array(lr_list_output), hr
    else:
        return lr_list, hr
    
# image = io.imread(r'E:/Research_Data/xrf_data/membrane-highsnr2/membrane-highsnr_0011.tiff')
def central_crop(image, size):
    h, w = image.shape
    h_start = (h - size) // 2
    w_start = (w - size) // 2
    return image[h_start:h_start + size, w_start:w_start + size]


    
if __name__=='__main__':

    
    import h5py
    import random
    # h5_fn = r'train_consis_gaussian.h5'
    h5_fn = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/train_linux/train1/fine-tune1/eval_consis.h5'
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
    plt.subplot(121)
    plt.imshow(hr)
    plt.title('hr')
    # plt.axis('off')
    plt.subplot(122)
    # plt.figure()
    plt.imshow(lr)
    plt.title('lr')
    # plt.axis('off')
    print(len(f['hr']))
    plt.show()
    print(hr.shape, lr.shape)
    f.close()
    print('done')
    print(idx)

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

