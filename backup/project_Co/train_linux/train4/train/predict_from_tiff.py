import argparse
import os
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/')
os.chdir(r'R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co\train\train2')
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

if __name__ == '__main__':


    # path = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/PolySphere_86_0.95_800_proj.tiff'
    path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K.tiff'
    # path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train2/PolySphere_86_0.95_800_proj.tiff'

    # model_path = '/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/result/x4/best.pth'
    model_path = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/train/train2/result/x4/best.pth'

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    model = RCAN(args).to(device)
    
    # load model
    if 'checkpoint' not in model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        weights = checkpoint['model_state_dict']
        model.load_state_dict(weights)

    # read image
    img_stack = io.imread(path)
    hr = io.imread(path)    
    hr = hr[32]
    hr = hr[5:, ...]
    # enhance
    if len(img_stack.shape==2):
        # preds, lr_2 = predict_single_img(img_stack, model, device)
        preds, lr_2 = predict_single_img(hr, model, device)
    else:
        
        prediction_stack = np.zeros((img_stack.shape[0], img_stack.shape[1]*args.scale, img_stack.shape[2]*args.scale))
        for i in tqdm(range(img_stack.shape[0])):
        # for i in range(145, 147):
    
            img = img_stack[i]
            preds, lr_2 = predict_single_img(img, model, device)
            prediction_stack[i] = preds

    
    '''
    save results
    '''
    io.imsave(rf'{path[:-5]}_enhanced_reNorm.tiff', np.float32(prediction_stack))
    plt.figure()
    # plt.imshow(lr_2, cmap='inferno')
    plt.imshow(lr_2, cmap='gray')
    plt.axis('off')
    
    plt.figure()
    # plt.imshow(preds, cmap='inferno')
    plt.imshow(preds, cmap='gray')
    plt.axis('off')
    
    plt.figure()
    # plt.imshow(preds, cmap='inferno')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    # plt.show()

    
    # _, preds_dg = fly_scan_new(preds, prb_int, 4)
    
    # plt.figure()
    # plt.imshow(preds_dg)
    # plt.axis('off')
    
    
    # save files
    # weights = np.load(r'E:/Research_Data/XANES_ptycho2/weights.npy')
    # index = weights[:, 0] < -2
    # img_stack0 = []
    # img_stack1 = []
    
    # for i in range(prediction_stack.shape[0]):
    #     if index[i] == True:
    #         img_stack1.append(prediction_stack[i])
    #     else:
    #         img_stack0.append(prediction_stack[i])
            
    # io.imsave(rf'{path[:-5]}_stack0_reNorm.tiff', np.float32(img_stack0))
    # io.imsave(rf'{path[:-5]}_stack1_reNorm.tiff', np.float32(img_stack1))
    
    
# In[2]
'''
Some post process
'''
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
