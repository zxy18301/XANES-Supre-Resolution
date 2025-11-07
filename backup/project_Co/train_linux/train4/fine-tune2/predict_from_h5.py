import argparse
import os
os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/')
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
import h5py
import random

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

# def get_mean(img):
def load_image_from_eval_h5(path_eval):
    f = h5py.File(path_eval, 'r')
    idx = random.randint(0, len(f['lr'])-1)
    lr = f['lr'][str(idx)]
    hr = f['hr'][str(idx)]
    lr, hr = np.array(lr), np.array(hr)
    lr, hr = lr.squeeze(), hr.squeeze()
    return lr, hr

def preprocess_img(img, device, data_from_eval=False):
    if data_from_eval==False:
        img, para = NormalizeData_para(img)
    img = np.expand_dims(img, 2)
    img = np.expand_dims(np.array(img).astype(np.float32).transpose([2, 0, 1]), 0)
    img = torch.from_numpy(img).to(device)

    if data_from_eval==False:
        return img, para
    else:
        return img
if __name__ == '__main__':


    path_eval = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/eval_consis_2.h5'
    data_from_eval = True
    model_path = '/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/result/x4/best.pth'

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    model = RCAN(args).to(device)
    
    if 'checkpoint' not in model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        weights = checkpoint['model_state_dict']
        model.load_state_dict(weights)

    # for i in tqdm(range(img_stack.shape[0])):
    lr_2, hr = load_image_from_eval_h5(path_eval)
    lr_2 = preprocess_img(lr_2, device, data_from_eval=data_from_eval)    
    with torch.no_grad():
        preds = model(lr_2)
            
    # preds += lr_mean
    preds = tensor2numpy(preds)
    lr_2 = tensor2numpy(lr_2)
    
    # if data_from_eval==False:
    #     lr_2 = reNorm(lr_2, para)
    #     preds = reNorm(preds, para)
    
    plt.subplot(1, 3, 1)
    plt.imshow(lr_2, cmap='gray')
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.imshow(hr, cmap='gray')
    plt.axis('off')
    plt.subplot(1, 3, 3)
    plt.imshow(preds, cmap='gray')
    plt.axis('off')
    plt.show()

    # io.imsave(rf'{path_eval[:-3]}_enhanced.tiff', np.float32(preds))


    # plt.figure()
    # # plt.imshow(lr_2, cmap='inferno')
    # plt.imshow(lr_2, cmap='gray')
    # plt.axis('off')
    
    # plt.figure()
    # # plt.imshow(preds, cmap='inferno')
    # plt.imshow(preds, cmap='gray')
    # plt.axis('off')
    # # plt.show()


