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
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train')
os.chdir(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\train\train3\fine-tune3_2')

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
    '''
    lb: lower bound
    hb: higher bound
    '''
    # Compute the mean of the input image
    # mean = np.mean(image)
    # intensity = random.randint(3500, 5600)
    intensity = random.randint(lb, hb)
    # intensity = random.randint(100, 200)
    # Add Poisson noise to the image
    noisy_image = np.random.poisson(image * intensity) / intensity
    
    # Scale the image to have the same mean as the input image
    # noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

def add_Gaussian_random_intensity(image):
    import random
    sigma = np.round(random.uniform(0.01, 0.02), 4)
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

def create_image_list_all_split(list_path, ratio=0.9, cutoff=0.5):
    '''
    list_path is the list of the folders containing images
    ratio is the ratio to split the image list into two lists
    '''
    image_list = []
    
    for p in list_path:
        image_list1 = glob.glob(f'{p}/*')
        image_list.extend(image_list1)
    
    split_index = int(len(image_list) * ratio)
    random.shuffle(image_list)
    image_list1 = image_list[:split_index]
    image_list2 = image_list[split_index:]
    
    if cutoff:
        image_list1 = image_list1[:int(len(image_list1)*cutoff)]
        image_list2 = image_list2[:int(len(image_list2)*cutoff)]

    
    return image_list1, image_list2

def determin_random_num(image, patch_size=64, stride=32):
    a0 = (image.shape[0] - patch_size) // stride + 2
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

def pad_to_nearest_multiple_of_4(image, sx=0, sy=0, padtop=True):
    """
    Pads a 2D image (NumPy array) with zeros so that its dimensions
    are the nearest multiple of 4 for each dimension.

    Parameters:
        image (numpy.ndarray): Input 2D image (H, W).
        s: additonal padding

    Returns:
        numpy.ndarray: Padded image with dimensions as multiples of 4.
    """
    if len(image.shape) != 2:
        raise ValueError("Input image must be a 2D array.")

    # Get the current dimensions of the image
    height, width = image.shape
    
    # Calculate the target dimensions (nearest multiple of 4)
    target_height = ((height + 3) // 4) * 4 + sx
    target_width = ((width + 3) // 4) * 4 + sy

    # Calculate the padding for each side
    pad_top = (target_height - height) // 2
    pad_bottom = target_height - height - pad_top
    pad_left = (target_width - width) // 2
    pad_right = target_width - width - pad_left

    # Pad the image with zeros
    # padded_image = np.pad(image, 
    #                       pad_width=((pad_top, pad_bottom), (pad_left, pad_right)), 
    #                       mode='constant', 
    #                       constant_values=0)
    if pad_top==True:
        padded_image = np.pad(image, 
                              pad_width=((pad_top, pad_bottom), (pad_left, pad_right)), 
                              mode='minimum')
    else:
        padded_image = np.pad(image, 
                              pad_width=((0, pad_bottom+pad_top), (pad_left, pad_right)), 
                              mode='minimum')
    
    return padded_image

def poisson_test(image, intensity=1000):
    '''
    lb: lower bound
    hb: higher bound
    '''
    # Compute the mean of the input image
    # mean = np.mean(image)
    # intensity = random.randint(3500, 5600)
    # intensity = random.randint(lb, hb)
    # intensity = random.randint(100, 200)
    # Add Poisson noise to the image
    noisy_image = np.random.poisson(image * intensity) / intensity
    
    # Scale the image to have the same mean as the input image
    # noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

    
if __name__=='__main__':

    parser = argparse.ArgumentParser()
    # parser.add_argument('--image-path1', type=str, default=r'D:\Research_data\Image')
    # parser.add_argument('--image-path2', type=str, default=r'E:\Research_Data\256_ObjectCategories')
    # parser.add_argument('--eval-path', type=str, default=r'E:/Research_Data/XANES_XRFdataset/finetune/data/eval3')
    parser.add_argument('--output_path', type=str, default=r'./train_consis_2.h5')
    parser.add_argument('--output-path-eval', type=str, default=r'./eval_consis_2.h5')
    parser.add_argument('--check-flag', type=int, default=0)
    # parser.add_argument('--step-size', type=int, default=4)
    # parser.add_argument('--probe-path', type=str, default=r'/home/karen/xiaoyinzheng/20241108_HXN/aligned_probes_crop_left90.tiff')
    # parser.add_argument('--num-prb', type=int, default=1)
    # parser.add_argument('--random-num', type=int, default=1)
    parser.add_argument('--scale', type=int, default=4)
    parser.add_argument('--num-probe-eval', type=int, default=10)
    parser.add_argument('--patch_size', type=int, default=32)
    parser.add_argument('--num_consis_prb', type=int, default=2)
    parser.add_argument('--num_iter', type=int, default=1000)
    args = parser.parse_args()
    
    

    # prbs_int = io.imread(r'/home/karen/xiaoyinzheng/20241108_HXN/aligned_probes_crop_left90.tiff')
    prbs_int = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Autoencoder/aligned_probes_crop_left90.tiff')
    # prbs_int = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Autoencoder/compressed_data.tif')
    # prbs_int[1] = prbs_int[0]

    # prb_int = io.imread(args.probe_path)
    for i, p in enumerate(prbs_int):
        p = p / np.sum(p)
        prbs_int[i] = p

    # prb_int = prb_int / np.sum(prb_int)
    

    
    # path_list = [r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/blob',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_0_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_1_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_2_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/fractional_noise_freq_0.01_iter_value',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/fractional_noise_freq_0.02_iter_value',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/fractional_noise_freq_0.005_iter_value',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/PolySphere_86_0.95_800_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/PolySphere_90_0.9_800_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/PolySphere_91_0.99_800_proj']
    
    # path_list = [r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/blob',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_0_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/cylinders_2_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/fractional_noise_freq_0.01_iter_value',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/PolySphere_86_0.95_800_proj',
    #              r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Data/dataset/PolySphere_91_0.99_800_proj']
    
    path_list = [r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Data/fine-tune_dataset/aligned_pha_crop2_bkgcorr_sub_part']
    
    # path_list = [
    #             r'E:\Research_Data\XANES_XRFdataset\finetune\data\eval_3images']
    
    image_list_train = create_image_list_all(path_list)
    image_list_eval = image_list_train.copy()

    if len(image_list_train) == 0 or len(image_list_eval) == 0:
        print('No image found')
        exit()
    
    
    h5_file = h5py.File(args.output_path, 'w')
    lr_group = h5_file.create_group('lr')
    hr_group = h5_file.create_group('hr')
    
    patch_idx = 0
    test = 0
    
    '''
    loop for each image
    '''
    
    pha_count = 0
    for i, image_path in enumerate(tqdm(image_list_train)):
    # for i, image_path in enumerate(image_list):
        # break
        # image_path = r'D:\\Research_data\\Image\\84.png'
        hr_ref = io.imread(image_path)
        hr_ref = np.array(hr_ref)
        hr_ref = pad_to_nearest_multiple_of_4(hr_ref, sx=0, sy=64)
        # hr_ref = central_crop(hr_ref, 512)
        # hr_ref = NormalizeData(hr_ref)
        
        '''
        loop for probe
        '''
        for k in range(args.num_iter):
            
            random_k = np.random.choice(prbs_int.shape[0], args.num_consis_prb) # random_k = [10, 12]
            
            lr_list = []
            
            for j in random_k:
                prb_int = prbs_int[j]
                hr, lr = fly_scan_new(hr_ref, prb_int, args.scale)
                lr = NormalizeData(lr)
                hr = NormalizeData(hr)
                # lr = hybrid_noise(lr)
                lr = add_poisson_noise_random_intensity(lr, lb=1000, hb=2000)
                lr_list.append(lr)
            
            lr_list = np.array(lr_list)
            
            # data Aug
            LR_list, HR = random_crop_list(lr_list, hr, args.patch_size, args.scale)
            
            LR_list, HR = random_horizontal_flip_list(LR_list, HR)
            LR_list, HR = random_vertical_flip_list(LR_list, HR)
            LR_list, HR = random_rotate_90_list(LR_list, HR)
                
                
                
            if test:
                
                for m in range(len(lr_list)):
                    plt.figure()
                    plt.imshow(lr_list[m])
                    plt.axis('off')
    
                for m in range(len(LR_list)):
                    plt.figure()
                    plt.imshow(LR_list[m])
                    plt.axis('off')
                
                plt.figure()
                plt.imshow(lr_2)
                plt.axis('off')
                 
                plt.figure()
                plt.imshow(lr_8)
                plt.axis('off')
                
                plt.figure()
                plt.imshow(hr_ref)
                plt.axis('off')
                
                plt.figure()
                plt.imshow(lr)
                plt.axis('off')
                
                plt.figure()
                plt.imshow(HR)
                plt.axis('off')
                

    
            lr_2_ = np.expand_dims(HR, 2)
            lr_8_ = np.array(LR_list)
            # lr_8_ = NormalizeData(lr_8_)
            lr_8_ = np.expand_dims(lr_8_, 3)
        
            lr_group.create_dataset(str(patch_idx), data=lr_8_)
            hr_group.create_dataset(str(patch_idx), data=lr_2_)
            if 'pha' in image_path:
                
                pha_count += 1
            patch_idx += 1
                # tqdm.set_postfix({"Patch Index": patch_idx}, refresh=True)
                
                
    
    h5_file.close()
    
    # eval
    
    # image_list = sorted(glob.glob(f'{args.eval_path}/*'))
    h5_file = h5py.File(args.output_path_eval, 'w')
    lr_group = h5_file.create_group('lr')
    hr_group = h5_file.create_group('hr')
    patch_idx = 0
    
    for i, image_path in enumerate(tqdm(image_list_eval)):

        hr = io.imread(image_path)
        hr = np.array(hr)
        hr = pad_to_nearest_multiple_of_4(hr, sx=0, sy=64)
        '''
        loop for num probe
        '''
        for k in range(args.num_probe_eval):
            random_k = random.randint(0, prbs_int.shape[0]-1)
            prb_int = prbs_int[random_k]
            lr_2, lr_8 = fly_scan_new(hr, prb_int, args.scale)
    
            lr_8, lr_2 = crop_images_to_multiples(lr_8, lr_2)
            # break
            lr_2_ = lr_2.copy()
            lr_8_ = lr_8.copy()
            
            lr_2_ = NormalizeData(lr_2_)
            lr_2_ = np.expand_dims(lr_2_, 2)
            
            lr_8_ = NormalizeData(lr_8_)
            # lr_8_ = hybrid_noise(lr_8_)
            lr_8_ = add_poisson_noise_random_intensity(lr_8_, lb=1000, hb=2000)
            lr_8_ = np.expand_dims(lr_8_, 2)
                
            lr_group.create_dataset(str(patch_idx), data=lr_8_)
            hr_group.create_dataset(str(patch_idx), data=lr_2_)
            
            patch_idx+=1
        if i > 20:
            break
        # print(i, patch_idx, lr_2_.shape, lr_8_.shape)
        
    h5_file.close()
    
    
    
    if args.check_flag:
        import h5py
        h5_fn = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train3/fine-tune3_2/train_consis_2.h5'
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
        
        # plt.figure()
        # plt.imshow(lr)
        # plt.title('lr')
        # plt.axis('off')
        # plt.subplot(122)
        for lr_ in lr:
            plt.figure()
            plt.imshow(lr_)
            plt.title('lr')
            plt.axis('off')
        print(len(f['hr']))
        f.close()
