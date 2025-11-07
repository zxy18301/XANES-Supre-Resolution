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
import random
from prepare_fly_scan0_4_hybridnoise_consis import hybrid_noise
from basicsr.models.archs.NAFNet_arch import NAFNet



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

if __name__ == '__main__':


    # path = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/PolySphere_86_0.95_800_proj.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Data/fine-tune_dataset/aligned_pha_crop2_bkgcorr_sub_part/aligned_pha_crop2_bkgcorr_sub_0045.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_median.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_gray25.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_aligned.tiff'
    path = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr.tiff'
    # path = r'/home/karen/xiaoyinzheng/XANES_SR/svd_Co/maps_XRF_Co_K_hr.tiff'
    case1 = False
    # model_path = '/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/result/x4/best.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train3/train3/result/x4/x4/checkpoint_epoch_196_psnr29.77.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train2/result/x4/best.pth'
    # model_path = r'result/x1/best.pth'
    # model_path = r'result/x1/checkpoint_epoch_299_psnr31.130529589421105.pth'
    model_path = r'result/x1/checkpoint_epoch_29_psnr33.74055478840357.pth' # used for the final result
    # model_path = r'/home/karen/xiaoyinzheng/XANES_SR/svd_Co/prb1/finetune1/result/x1/checkpoint_epoch_99_psnr43.29434482146524.pth'
    
    prbs_int = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Autoencoder/aligned_probes_crop_left90.tiff')
    prb_int = prbs_int[40]


    cudnn.benchmark = True
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    enc_blks = [1, 1, 1, 28]
    middle_blk_num = 1
    dec_blks = [1, 1, 1, 1]
    img_channel = 1
    width = 32
    model = NAFNet(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
                      enc_blk_nums=enc_blks, dec_blk_nums=dec_blks).to(device)
    

    
    model.eval()
    # load model
    if 'checkpoint' not in model_path:
        model.load_state_dict(torch.load(model_path), weights_only=True)
    else:
        # checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        checkpoint = torch.load(model_path, map_location=device)
        weights = checkpoint['model_state_dict']
        model.load_state_dict(weights)


    # case 2
    hr = io.imread(path)
    for i in tqdm(range(hr.shape[0])):
        # i = 50
        img = hr[i]
        img = replace_zeros_with_min(img)

        lr_8_ = img.copy()
        lr_8_ , para= NormalizeData_para(lr_8_)
        # lr_8_ = NormalizeData_v(lr_8_, v_min=0, v_max=1.09)
        # lr_8_ = np.clip(0, 1, lr_8_)
        # end
        
        # enhance
        preds, _ = predict_single_img(lr_8_, model, device)
        # preds = reNorm(preds, para)
        if i==0:
            prediction_stack = np.zeros((hr.shape[0], preds.shape[0], preds.shape[1]))
        prediction_stack[i] = preds

        if i==32:
            continue


    io.imsave(rf'{path[:-5]}_enhanced_reNorm_temp33.tiff', np.float32(prediction_stack))
    # else:
    # hr = hr[50]
    # hr = NormalizeData(hr)
    # preds, lr_2 = predict_single_img(hr, model, device)
    #     prediction_stack = np.zeros((img_stack.shape[0], img_stack.shape[1]*args.scale, img_stack.shape[2]*args.scale))
    #     for i in tqdm(range(img_stack.shape[0])):
    #     # for i in range(145, 147):
    
    #         img = img_stack[i]
    #         preds, lr_2 = predict_single_img(img, model, device)
    #         prediction_stack[i] = preds

    
    '''
    save results
    '''
    # io.imsave(rf'{path[:-5]}_enhanced_reNorm.tiff', np.float32(prediction_stack))
    # plt.figure()
    # # plt.imshow(lr_2, cmap='inferno')
    # plt.imshow(lr_2, cmap='gray')
    # plt.axis('off')
    
    plt.figure()
    # plt.imshow(preds, cmap='inferno')
    plt.imshow(preds, cmap='gray')
    plt.axis('off')
    
    # plt.figure()
    # # plt.imshow(lr_2, cmap='gray')
    # plt.imshow(hr, cmap='gray')
    # plt.axis('off')
    
    plt.figure()
    # plt.imshow(lr_2, cmap='inferno')
    plt.imshow(lr_8_, cmap='gray')
    plt.axis('off')
    plt.show()
