import argparse
import os
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/')
# os.chdir(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\train\train3\train3')
import copy

import torch
from torch import nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

# from model2_parallel_addition import RCAN
# from datasets import TrainDataset, EvalDataset
# from utils import AverageMeter, calc_psnr, convert_rgb_to_y, denormalize, dataset_visualization
import matplotlib.pyplot as plt

import numpy as np
# from fly_scan import fly_scan
from skimage import io
# import cv2
# from utils import PSNR
# from option_train import args
from fly_scan_new import fly_scan_new
from tqdm import tqdm
import random
# from prepare_fly_scan0_4_hybridnoise_consis import hybrid_noise
# from basicsr.models.archs.NAFNet_SR_arch import NAFNet



def tensor2numpy(inputs):
    
    inputs = inputs.squeeze(0).cpu().numpy()
    inputs = inputs[0, ...]
    
    return inputs

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

def NormalizeData_para(data, return_para=True):
    
    if return_para:
        return (data - np.min(data)) / (np.max(data) - np.min(data)), [np.min(data), np.max(data)]
    else:
        return (data - np.min(data)) / (np.max(data) - np.min(data))
    
def reNorm(norm_data, para):
    '''
    para[0]: np.min(ori_data)
    para[1]: np.max(ori_data)
    '''
    min_ = para[0]
    max_ = para[1]
    ori_data = norm_data * (max_ - min_) + min_
    return ori_data

def predict_single_img(lr_2, model, device, return_hr=True):  
    lr_2, para = NormalizeData_para(lr_2)
    lr_2 = np.expand_dims(lr_2, 2)

    lr_2 = np.expand_dims(np.array(lr_2).astype(np.float32).transpose([2, 0, 1]), 0)
    lr_2 = torch.from_numpy(lr_2).to(device)
    
    
    with torch.no_grad():
        preds = model(lr_2)
        
    # preds += lr_mean
    preds = tensor2numpy(preds)
    lr_2 = tensor2numpy(lr_2)
    
    # hr = NormalizeData(hr)
    # lr_2 = NormalizeData(lr_2)
    lr_2 = reNorm(lr_2, para)
    preds = reNorm(preds, para)
    
    if return_hr:
        return preds, lr_2
    else:
        return preds
    
def add_poisson_noise_random_intensity(image, lb=700, hb=1100):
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
    sigma = np.round(random.uniform(0.005, 0.015), 4)
    # sigma = 0.04
    noise = np.random.normal(0, sigma, image.shape)
    return noise

def hybrid_noise(image):
    Xp = add_poisson_noise_random_intensity(image)
    n_gaussian = add_Gaussian_random_intensity(image)
    Y = Xp + n_gaussian
    Y = np.clip(Y, 0, 1)
    return Y

def pad_to_nearest_multiple_of_4(image, sx=0, sy=0):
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
    
    padded_image = np.pad(image, 
                          pad_width=((pad_top, pad_bottom), (pad_left, pad_right)), 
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

def replace_zeros_with_min(image):
    # Ensure image is a numpy array
    image = np.array(image)
    min_value = np.min(image[image > 0])
    image[image == 0] = min_value
    
    return image

def NormalizeData_v(data, v_min=-0.04, v_max=1.09):
    return (data - data.min())*(v_max-v_min) / (data.max() - data.min()) + v_min

def pad_to_size(image, pad_height, pad_width):
    """
    Pads a 2D image (NumPy array) with the minimum value so that its dimensions
    are increased by pad_height and pad_width.

    Parameters:
        image (numpy.ndarray): Input 2D image (H, W).
        pad_height (int): Number of pixels to pad on the height dimension.
        pad_width (int): Number of pixels to pad on the width dimension.

    Returns:
        numpy.ndarray: Padded image with increased dimensions.
    """
    if len(image.shape) != 2:
        raise ValueError("Input image must be a 2D array.")

    # Get the current dimensions of the image
    height, width = image.shape

    # Calculate the target dimensions
    target_height = height + pad_height
    target_width = width + pad_width

    # Calculate the padding for each side
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left

    # Pad the image with the minimum value
    padded_image = np.pad(image, 
                            pad_width=((pad_top, pad_bottom), (pad_left, pad_right)), 
                            mode='minimum')
    
    return padded_image

if __name__ == '__main__':



    path_hr = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/Fe_2DXANES_Model_enhanced_reNorm_ft5_ep12.tiff'
    # path_probe = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/recon_prb_2x_crop_norm_left90_32x32.tif'
    path_probe = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/recon_prb_2x_crop_norm_left90.tif'
    path_raw_xrf = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/Fe_2DXANES_Model.tiff' # for renorm the degraded images
    mask_path = None
    # mask_path = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/Fe_2DXANES_Model_32bit_mask_4x.tiff'
    case1 = False
    scale = 4
    add_noise = True


    raw_xrf = io.imread(path_raw_xrf)
    prbs_int = io.imread(path_probe)
    enhanced_xrf = io.imread(path_hr)

    for i in tqdm(range(enhanced_xrf.shape[0])):
        # i = 50
        hr_ref = enhanced_xrf[i].copy()
        hr_ref = pad_to_size(hr_ref, prbs_int.shape[1], prbs_int.shape[2])
        hr, lr = fly_scan_new(hr_ref, prbs_int[i], scale)
        lr = NormalizeData(lr)
        if add_noise:
            lr = hybrid_noise(lr)
            lr = np.clip(lr, 0, 1)
        # norm
        _ , para= NormalizeData_para(raw_xrf[i])
        lr = reNorm(lr, para)        
        # enhance
        if i==0:
            lr_stack = np.zeros((enhanced_xrf.shape[0], lr.shape[0], lr.shape[1]))
        lr_stack[i] = lr
    io.imsave(rf'{path_hr[:-5]}_flyscanPadNoise_reNorm2.tiff', np.float32(lr_stack))

