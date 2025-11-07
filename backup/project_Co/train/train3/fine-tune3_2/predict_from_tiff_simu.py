import argparse
import os
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/')
os.chdir(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\train\train3\fine-tune3_2')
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
from skimage.transform import resize



def tensor2numpy(inputs):
    
    inputs = inputs.squeeze(0).cpu().numpy()
    inputs = inputs[0, ...]
    
    return inputs

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

def NormalizeData_v(data, v_min=-0.04, v_max=1.09):
    return (data - data.min())*(v_max-v_min) / (data.max() - data.min()) + v_min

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

def add_Gaussian_random_intensity(image, lb=0.02, hb=0.04):
    import random
    sigma = np.round(random.uniform(lb, hb), 4)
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

def NormalizeData_para2_percen(data, lb=0, hb=93.87, return_para=True):
    
    # option 1
    
    # maxx = np.max(img_median)
    # minn = np.min(img_median)
    
    # option 2
    maxx = np.percentile(data.flatten(), hb)
    # maxx = np.percentile(img_stack.flatten(), 99.5)
    # minn = 0
    minn = np.percentile(data.flatten(), lb)
    # minn = np.percentile(img_stack.flatten(), 0.5)
    
    
    if return_para:
        return data / maxx, [minn, maxx]
        # return (data - minn) / (maxx - minn), [minn, maxx]
    else:
        return (data - minn) / (maxx - minn)

if __name__ == '__main__':


    # path = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/PolySphere_86_0.95_800_proj.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K.tiff'
    path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Data/fine-tune_dataset/aligned_pha_crop2_bkgcorr_sub_part/aligned_pha_crop2_bkgcorr_sub_0045.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_median.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_gray25.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_aligned.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_crop.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Data/fine-tune_dataset/aligned_pha_crop2_bkgcorr_sub_x4/aligned_pha_crop2_bkgcorr_sub_0047.tiff'
    # path = r'R:/Downloads/maps_XRF_Co_K_lr_v1.tiff'
    # case1 = False # case1: single image
    img = io.imread(path)
    if len(img.shape) == 2:
        case1 = True
    else:
        case1 = False
    

    
    model_path = 'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train2/result/x4/best.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train3/train3/result/x4/x4/checkpoint_epoch_196_psnr29.77.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train2/result/x4/best.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train3/fine-tune3/result/x4/x4/x4/best.pth'
    # model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train3/fine-tune3_2/result/x4/best.pth'
    
    prbs_int = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Autoencoder/aligned_probes_crop_left90.tiff')
    prb_int = prbs_int[35]
    # prb_int = np.rot90(prb_int, 0)
    # prb_int = io.imread(r'D:/Research_data/RCAN_parallel_addition/30nm_7dot5nm_step4/natural_image/recon_202978_t1_mode_probe_ave_int_16x16.tiff')
    # scale_factor = 4
    # resized_data = resize(prb_int, 
    #                       (prb_int.shape[0] * scale_factor, prb_int.shape[1] * scale_factor), 
    #                       mode='reflect',  # Handles edge effects
    #                       anti_aliasing=True)

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    model = RCAN(args).to(device)
    
    # load model
    if 'checkpoint' not in model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        # checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        checkpoint = torch.load(model_path, map_location=device)
        weights = checkpoint['model_state_dict']
        model.load_state_dict(weights)

    # read image
    # case 1 for single image
    if case1:
        hr = io.imread(path)
        hr = hr[:, ::-1]
        # hr = hr[45]
        hr = pad_to_nearest_multiple_of_4(hr, sx=0, sy=16)
        lr_2, lr_8 = fly_scan_new(hr, prb_int, args.scale)
        # lr_2, lr_8 = fly_scan_new(preds, prb_int, args.scale)

        lr_2 = NormalizeData(lr_2)
        lr_8_ = NormalizeData(lr_8)
        
        # lr_8_ = hybrid_noise(lr_8_)
        # image = lr_8_.copy()
        Xp = add_poisson_noise_random_intensity(lr_8_, lb=1000, hb=1500)
        n_gaussian = add_Gaussian_random_intensity(lr_8_, lb=0.03, hb=0.04)
        Y = Xp + n_gaussian
        Y1 = np.clip(Y, 0, 1) # works --> histogram remains
        # Y1 = NormalizeData(Y) # didn't work --> histogram is compressed in this case
        # Y1 = NormalizeData_para2_percen(Y, lb=0, hb=92, return_para=False)
        # Y1 = np.clip(Y1, 0, 1)
        lr_8_ = Y1.copy()
        # io.imsave(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\Autoencoder\simu_lr.tiff', np.float32(lr_8_))
        # end
    else:
        # case 2
        hr = io.imread(path)
        # hr = np.rot90(hr)
        hr = hr[35, 4:, 2:]
        hr = hr[:, ::-1]
        # hr = hr[5:, ::-1]
        # hr = np.rot90(hr)
        # hr = pad_to_nearest_multiple_of_4(hr, sx=0, sy=64)
        # lr_2, lr_8 = fly_scan_new(hr, prb_int, args.scale)
        # lr_2 = NormalizeData(lr_2)
        lr_8_ = hr.copy()
        lr_8_ = NormalizeData(lr_8_)
        # lr_8_ = NormalizeData_v(lr_8_, v_min=-0.09, v_max=1.09)
        vmax = 1.09
        lr_8_ = NormalizeData_v(lr_8_, v_min=-0.09, v_max=vmax)
        
        # lr_8_ = NormalizeData_para2_percen(lr_8_, lb=2, hb=93.87, return_para=False)
        lr_8_ = np.clip(lr_8_, 0, 1)
        # lr_8_ = NormalizeData(lr_8_)
        # io.imsave(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\Autoencoder\lr.tiff', np.float32(lr_8_))
        # lr_8_ = add_poisson_noise_random_intensity(lr_8_, lb=1000, hb=1500)
        # end
    
    # enhance
    preds, _ = predict_single_img(lr_8_, model, device)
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
    if case1:
        
        plt.figure()
        # plt.imshow(preds, cmap='inferno')
        plt.imshow(preds, cmap='gray')
        plt.axis('off')
        
        plt.figure()
        # plt.imshow(lr_2, cmap='inferno')
        plt.imshow(lr_2, cmap='gray')
        plt.axis('off')
    
        plt.figure()
        # plt.imshow(lr_2, cmap='inferno')
        plt.imshow(lr_8_, cmap='gray')
        plt.axis('off')
    
    else:
        plt.figure()
        # plt.imshow(preds, cmap='inferno')
        plt.imshow(preds, cmap='gray')
        plt.title(rf'{vmax}')
        plt.axis('off')
        
        # plt.figure()
        # # plt.imshow(lr_2, cmap='gray')
        # plt.imshow(hr, cmap='gray')
        # plt.axis('off')
    
    # plt.figure()
    # # plt.imshow(lr_2, cmap='inferno')
    # plt.imshow(lr_8, cmap='gray')
    # plt.axis('off')
    

    
    # q = preds.flatten()
    # hist, bins = np.histogram(q, bins=256, range=[0.00001, 1])
    # plt.figure()
    # plt.plot(bins[1:], hist)
    
    # plt.figure()
    # # plt.imshow(preds, cmap='inferno')
    # plt.imshow(img, cmap='gray')
    # plt.axis('off')
    # # plt.show()
    # plt.figure()
    # # plt.imshow(preds, cmap='inferno')
    # plt.imshow(lr_8, cmap='gray')
    # plt.axis('off')
    # plt.figure()
    # # plt.imshow(preds, cmap='inferno')
    # plt.imshow(lr_8_, cmap='gray')
    # plt.axis('off')
    # ref = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K.tiff')
    # # ref = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/hr_Co_XANES.tiff')
    # plt.figure()
    # plt.imshow(ref[30])
    
    
# In[2]
'''
Some post process
'''
# q = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2.tiff')
# plt.figure()
# plt.imshow(q[35])
# pty = io.imread(r'E:/Research_Data/XANES_ptycho/data/obj_pha_crop_aligned_rot.tiff')
# pty[pty<0] = 0
# pty = pty[71]
# # prb_int
# prb_int = io.imread(r'E:/Research_Data/XANES_ptycho/recon_prb_2x_crop_norm_left90.tif')
# x = 16
# prb_int = prb_int[71]
# prb_int = prb_int[x: -x, x: -x]
# prb_int = prb_int / np.sum(prb_int)

# _, pty_dsp = fly_scan_new(pty, prb_int, 4)

# plt.figure()
# plt.imshow(pty)
# plt.figure()
# plt.imshow(pty_dsp)

# # plt.figure()
# # plt.imshow(NormalizeData(pty_dsp))

# pty_enhanced = io.imread(r'E:/Research_Data/XANES_ptycho_hybridnoise/Fe_2DXANES_Model_66_median_enhanced_hybrid_noise.tiff')
# plt.figure()
# plt.imshow(pty_enhanced[71])

# pty_enhanced2 = io.imread(r'E:/Research_Data/XANES_ptycho2/Fe_2DXANES_Model_66_median_enhanced.tiff')
# plt.figure()
# plt.imshow(pty_enhanced2[71])

# q = io.imread(r'E:/Research_Data/XANES_ptycho2/Fe_2DXANES_Model_66_median.tiff')
# plt.figure()
# plt.imshow(q[71])

# _, pty_enhanced_dg = fly_scan_new(pty_enhanced[71], prb_int, 4)
# plt.figure()
# plt.imshow(pty_enhanced_dg)

# plt.figure()
# plt.imshow(preds)

# plt.figure()
# plt.imshow(lr_2)

# In[3]
# raw = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model.tiff')
# enhanced = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model_enhanced_hybrid_noise_reNorm.tiff')
# pty = io.imread(r'E:/Research_Data/XANES_XRFdataset/finetune/data/obj_pha_crop_aligned_rot_crop.tiff')

# i = 65
# plt.figure()
# plt.imshow(raw[i])
# plt.axis('off')

# plt.figure()
# plt.imshow(enhanced[i])
# plt.axis('off')

# plt.figure()
# plt.imshow(pty[i])
# plt.axis('off')

# q = io.imread(r'E:/Research_Data/XANES_XRFdataset/finetune/data/S9_Mn_60nm_pad/S9_Mn_60nm_pad_0027.tiff')
# plt.figure()
# plt.imshow(q)
# plt.axis('off')

# In[6]

# img = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model_despeckle_median_enhance_enhanced_hybrid_noise_reNorm_t8_49_norenorm.tiff')
# x = 153
# y = 148
# plt.plot(img[:, y, x])

# img1 = img[50]
# img2 = img[52]
# plt.imshow(img1-img2)
