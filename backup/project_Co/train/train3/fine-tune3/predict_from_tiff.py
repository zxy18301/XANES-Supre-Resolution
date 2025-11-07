import argparse
import os
os.chdir(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\train\train3\fine-tune3')
import copy

import torch
from torch import nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

from model2_parallel_addition import RCAN
# from datasets import TrainDataset, EvalDataset
from utils import AverageMeter, calc_psnr, convert_rgb_to_y, denormalize, dataset_visualization
import matplotlib.pyplot as plt

import numpy as np
# from fly_scan import fly_scan
from skimage import io
# import cv2
from utils import PSNR
from option_train import args
from fly_scan_new import fly_scan_new
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt


def tensor2numpy(inputs):
    
    inputs = inputs.squeeze(0).cpu().numpy()
    inputs = inputs[0, ...]
    
    return inputs

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

def NormalizeData_para(data, return_para=True):
    
    # data = img.copy()
    # data[data==0] = 10000
    # data[data==10000] = np.min(data)
    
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


def find_second_minimum(image):
    """
    Find the second minimum value in a 2D image array.

    Parameters:
        image (numpy.ndarray): 2D array representing the image.

    Returns:
        float: The second minimum value in the image.
    """
    # Flatten the image to a 1D array
    flat_image = image.flatten()

    # Find unique values and sort them
    unique_values = np.unique(flat_image)

    if len(unique_values) < 2:
        raise ValueError("The image does not have enough distinct values to find a second minimum.")

    # Return the second smallest value
    return unique_values[1]
    
def replace_zeros_with_nearest_min(image_stack):
    """
    Replace all pixels with a value of 0 in each 2D slice of a 3D image stack 
    with the nearest nonzero minimum value.

    Args:
        image_stack (np.ndarray): Input 3D image stack (shape: [slices, height, width]).

    Returns:
        np.ndarray: Processed 3D image stack with zeros replaced in each 2D slice.
    """
    # Ensure the input is a numpy array
    image_stack = np.asarray(image_stack)
    
    # Validate that input is a 3D array
    if image_stack.ndim != 3:
        raise ValueError("Input must be a 3D image stack with shape (slices, height, width).")
    
    # Create a copy of the stack to modify
    processed_stack = np.zeros_like(image_stack)

    # Process each 2D slice independently
    for i in range(image_stack.shape[0]):
        slice_ = image_stack[i]
        
        # Mask of zero pixels
        zero_mask = (slice_ == 0)

        # If no zeros are present, keep the slice as is
        if not np.any(zero_mask):
            processed_stack[i] = slice_
            continue

        # Compute distance transform
        distances, indices = distance_transform_edt(zero_mask, return_indices=True)
        
        # Use indices from distance transform to map nonzero values to zero locations
        nearest_values = slice_[tuple(indices)]
        
        # Replace zero pixels with the nearest nonzero value
        processed_slice = slice_.copy()
        processed_slice[zero_mask] = nearest_values[zero_mask]
        
        # Save the processed slice
        processed_stack[i] = processed_slice

    return processed_stack
    

if __name__ == '__main__':


    path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_remove0.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/hr_Co_XANES.tiff'

    model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/fine-tune2/result/x4/best.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train2/result/x4/best.pth'
    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    model = RCAN(args).to(device)
    
    if 'checkpoint' not in model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        checkpoint = torch.load(model_path, map_location=device)
        weights = checkpoint['model_state_dict']
        model.load_state_dict(weights)

    img_stack = io.imread(path)
    # img_stack = replace_zeros_with_nearest_min(img_stack)
    # io.imsave(rf'{path[:-5]}_remove0.tiff', np.float32(img_stack))
    prediction_stack = np.zeros((img_stack.shape[0], img_stack.shape[1]*args.scale, img_stack.shape[2]*args.scale))
    for i in tqdm(range(img_stack.shape[0])):
    # for i in range(145, 147):

        img = img_stack[i]
        lr_2 = img.copy()
        lr_2, para = NormalizeData_para(lr_2)
    
    
        # hr = np.expand_dims(hr, 2)
        lr_2 = np.expand_dims(lr_2, 2)
    
        lr_2 = np.expand_dims(np.array(lr_2).astype(np.float32).transpose([2, 0, 1]), 0)
        # hr = np.expand_dims(np.array(hr).astype(np.float32).transpose([2, 0, 1]), 0)
        lr_2 = torch.from_numpy(lr_2).to(device)
        # hr = torch.from_numpy(hr).to(device)
        
        
        with torch.no_grad():
            preds = model(lr_2)
            
        # preds += lr_mean
        preds = tensor2numpy(preds)
        lr_2 = tensor2numpy(lr_2)
        
        # hr = NormalizeData(hr)
        # lr_2 = NormalizeData(lr_2)
        lr_2 = reNorm(lr_2, para)
        preds = reNorm(preds, para)
        
        prediction_stack[i] = preds

    io.imsave(rf'{path[:-5]}_enhanced_ft2.tiff', np.float32(prediction_stack))
    plt.figure()
    # plt.imshow(lr_2, cmap='inferno')
    plt.imshow(lr_2, cmap='gray')
    plt.axis('off')
    
    plt.figure()
    # plt.imshow(preds, cmap='inferno')
    plt.imshow(preds, cmap='gray')
    plt.axis('off')
    plt.show()

    

